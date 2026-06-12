#!/usr/bin/env python3
"""
latency_bench.py - single-stream latency benchmark that mirrors the AdaptFM scoring
methodology (Short / Medium / Long) so our local numbers track the leaderboard.

Scoring categories (input_tokens -> output_tokens):
    short  :   64 in ->  128 out
    medium : 2048 in ->  256 out
    long   : 8192 in ->  256 out

For each category we send `warmup` throwaway requests, then `runs` measured requests
to /v1/completions (temperature=0, ignore_eos so exactly N tokens are generated), and
record wall-clock latency per request. We report mean / median / p90 latency and, if a
baseline file is supplied, the per-category and average speedup:

    speedup_cat = baseline_mean_ms[cat] / ours_mean_ms[cat]
    avg_speedup = mean(speedup_cat over the three categories)

Typical flow
------------
    # 1) measure the *baseline* (unoptimised) server once, save the numbers:
    python eval/latency_bench.py --base-url http://localhost:8080 \
        --tokenizer ./qwen-base --output baseline.json

    # 2) measure our optimised server and compute speedup vs the saved baseline:
    python eval/latency_bench.py --base-url http://localhost:8080 \
        --tokenizer ./qwen-awq --baseline baseline.json --output run.json

Notes
-----
* We hit /v1/completions (not chat) so there is zero template/thinking overhead - this
  matches how the latency track is scored (raw decode throughput + TTFT).
* Prompts are built to *exact* token lengths using the model tokenizer, so "2048 in"
  really means 2048 prompt tokens.
* `ignore_eos=True` + `min_tokens=max_tokens` force a fixed output length, removing
  early-EOS variance from the measurement.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import requests

# (input_tokens, output_tokens) per scoring category.
CATEGORIES: dict[str, tuple[int, int]] = {
    "short": (64, 128),
    "medium": (2048, 256),
    "long": (8192, 256),
}

# Official leaderboard baseline (unoptimised Qwen3.5-4B on A10G), used to compute
# speedup when no locally-measured baseline.json is supplied.
OFFICIAL_BASELINE_MS = {"short": 2582.0, "medium": 5441.0, "long": 6576.0}


def build_prompt(tokenizer, n_tokens: int) -> str:
    """Build a prompt that encodes to exactly `n_tokens` tokens."""
    seed = (
        "The following is a detailed technical discussion about large language model "
        "inference, memory bandwidth, attention, quantization and speculative decoding. "
    )
    ids = tokenizer(seed, add_special_tokens=False)["input_ids"]
    if not ids:
        ids = [tokenizer.eos_token_id or 0]
    # Repeat then truncate to the exact length.
    rep = (ids * (n_tokens // len(ids) + 1))[:n_tokens]
    text = tokenizer.decode(rep)
    # Re-encode + fix up rounding so we land on exactly n_tokens.
    got = len(tokenizer(text, add_special_tokens=False)["input_ids"])
    while got < n_tokens:
        text += " and"
        got = len(tokenizer(text, add_special_tokens=False)["input_ids"])
    return text


def one_request(base_url: str, model: str, prompt: str, max_tokens: int, timeout: float) -> float:
    """Send one /v1/completions request, return wall-clock latency in milliseconds."""
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "min_tokens": max_tokens,   # vLLM extension: force exactly max_tokens
        "ignore_eos": True,         # vLLM extension: don't stop early
        "temperature": 0.0,
        "stream": False,
    }
    t0 = time.perf_counter()
    r = requests.post(f"{base_url}/v1/completions", json=payload, timeout=timeout)
    r.raise_for_status()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    # Sanity: confirm we actually got tokens back.
    data = r.json()
    if not data.get("choices"):
        raise RuntimeError(f"No choices in response: {data}")
    return dt_ms


def bench_category(base_url, model, tokenizer, name, in_tok, out_tok, warmup, runs, timeout):
    prompt = build_prompt(tokenizer, in_tok)
    print(f"\n[{name}] {in_tok} in -> {out_tok} out  (warmup={warmup}, runs={runs})")
    for _ in range(warmup):
        one_request(base_url, model, prompt, out_tok, timeout)
    samples = []
    for i in range(runs):
        ms = one_request(base_url, model, prompt, out_tok, timeout)
        samples.append(ms)
        if (i + 1) % 10 == 0:
            print(f"    {i + 1}/{runs} runs, last={ms:.1f}ms, running mean={statistics.mean(samples):.1f}ms")
    samples.sort()
    return {
        "in_tokens": in_tok,
        "out_tokens": out_tok,
        "mean_ms": statistics.mean(samples),
        "median_ms": statistics.median(samples),
        "p90_ms": samples[int(0.9 * (len(samples) - 1))],
        "min_ms": samples[0],
        "max_ms": samples[-1],
        "tok_per_s": out_tok / (statistics.mean(samples) / 1000.0),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="AdaptFM-style single-stream latency benchmark.")
    ap.add_argument("--base-url", default="http://localhost:8080", help="Server base URL")
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B", help="served-model-name to request")
    ap.add_argument("--tokenizer", required=True, help="Path/name of tokenizer for exact prompt lengths")
    ap.add_argument("--categories", default="short,medium,long", help="Comma list: short,medium,long")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--baseline", type=Path, default=None, help="Baseline results.json to compute speedup")
    ap.add_argument("--output", type=Path, default=Path("latency_results.json"))
    args = ap.parse_args()

    try:
        from transformers import AutoTokenizer
    except ImportError:
        sys.exit("[latency_bench] transformers not installed: pip install transformers")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)

    cats = [c.strip() for c in args.categories.split(",") if c.strip()]
    results = {}
    for name in cats:
        if name not in CATEGORIES:
            sys.exit(f"[latency_bench] unknown category {name!r}; pick from {list(CATEGORIES)}")
        in_tok, out_tok = CATEGORIES[name]
        results[name] = bench_category(
            args.base_url, args.model, tokenizer, name, in_tok, out_tok,
            args.warmup, args.runs, args.timeout,
        )

    # Resolve a per-category baseline mean: prefer a measured baseline file, else the
    # official leaderboard baseline numbers.
    file_baseline = json.loads(args.baseline.read_text()) if args.baseline and args.baseline.exists() else None

    def baseline_ms(name: str) -> float:
        if file_baseline:
            cats_map = file_baseline.get("categories", file_baseline)
            if name in cats_map:
                return cats_map[name]["mean_ms"]
        return OFFICIAL_BASELINE_MS[name]

    src = "measured baseline.json" if file_baseline else "official leaderboard baseline"

    # ---- report -------------------------------------------------------------
    print("\n" + "=" * 80)
    print(f"{'category':<8} {'mean ms':>10} {'median ms':>10} {'p90 ms':>10} "
          f"{'tok/s':>9} {'speedup':>9}")
    print("-" * 80)
    speedups = []
    for name in cats:
        r = results[name]
        sp = baseline_ms(name) / r["mean_ms"]
        speedups.append(sp)
        print(f"{name:<8} {r['mean_ms']:>10.1f} {r['median_ms']:>10.1f} "
              f"{r['p90_ms']:>10.1f} {r['tok_per_s']:>9.1f} {sp:>8.2f}x")
    print("=" * 80)
    avg = statistics.mean(speedups)
    print(f"AVERAGE SPEEDUP (vs {src}): {avg:.3f}x   [leaderboard #1 = 15.049x]")

    payload = {"base_url": args.base_url, "model": args.model, "categories": results}
    if speedups:
        payload["avg_speedup"] = statistics.mean(speedups)
    args.output.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
