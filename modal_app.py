#!/usr/bin/env python3
r"""
modal_app.py - Modal A10G orchestration + full sprint runbook for the AdaptFM
Efficient-Qwen3.5-4B competition.

This single file drives the whole dev loop on the *exact* competition GPU (A10G):
download weights -> inspect MTP head -> quantize -> serve on vLLM -> measure latency ->
run the quality gates. The submission artifact itself is built from serve/Dockerfile
(see submit/build_and_submit.sh); this file is the iteration harness.

=============================================================================
 ONE-TIME SETUP  (you run these locally; they need YOUR Modal account + credits)
=============================================================================
    pip install modal
    modal token new                      # browser auth to your $250-credit account
    # (optional, if the model is gated) add a HF token as a Modal secret:
    modal secret create huggingface HF_TOKEN=hf_xxx

=============================================================================
 PHASE 0  (setup): weights + MTP confirmation + baseline latency
=============================================================================
    modal run modal_app.py::download                 # Qwen3.5-4B -> volume /models/qwen-base
    modal run modal_app.py::inspect --which base      # confirm mtp.* tensors exist (strict)
    modal run modal_app.py::bench --phase baseline --save-baseline
        # ^ boots the UNoptimised bf16 model and saves baseline.json to the volume.
        #   This is our reference for every speedup number afterwards.

=============================================================================
 PHASE 1  (Jun 12): AWQ INT4 body, MTP/lm_head kept BF16 -> first valid submission
=============================================================================
    modal run modal_app.py::quantize                  # -> /models/qwen-awq
    modal run modal_app.py::inspect --which awq        # STRICT: MTP + lm_head must stay BF16
    modal run modal_app.py::bench --phase phase1        # speedup vs baseline.json
    modal run modal_app.py::quality --phase phase1 --limit 0.1   # 10% gate check
    # then build + submit the REAL image (see submit/build_and_submit.sh).

=============================================================================
 PHASE 2  (Jun 13): + native MTP speculative decoding
=============================================================================
    modal run modal_app.py::bench --phase phase2        # check draft acceptance + speedup
    modal run modal_app.py::quality --phase phase2 --limit 0.1
    # interactive serving for manual poking:
    modal serve modal_app.py                            # exposes /ping,/invocations,/v1/*

=============================================================================
 PHASE 3  (Jun 14): + fp8 KV cache + single-stream latency tuning
=============================================================================
    modal run modal_app.py::bench --phase phase3
    modal run modal_app.py::quality --phase phase3 --limit 0.1

=============================================================================
 PHASE 4  (Jun 15): full eval, lock best valid image, submit final
=============================================================================
    modal run modal_app.py::quality --phase phase3 --limit 1.0   # full gates
    # build/submit best image; keep the previous valid image as a fallback.

NOTE ON vLLM VERSION: Qwen3.5 + native MTP is bleeding-edge. If `inspect` shows an MTP
head but vLLM fails to load it (or acceptance is ~0), bump VLLM_VERSION below to a build
that lists Qwen3.5/Qwen3_5MTP support (possibly a nightly) and re-run.
"""
from __future__ import annotations

import os
import subprocess
import time

import modal

# --- Bleeding-edge: verify this vLLM build loads Qwen3.5 + MTP; bump/nightly if not. ---
VLLM_VERSION = os.environ.get("ADAPTFM_VLLM_VERSION", "0.11.0")
MODEL_REPO = "Qwen/Qwen3.5-4B"
# Phase used by `modal serve modal_app.py`. Override per session (cmd):
#   set ADAPTFM_PHASE=baseline   (serve the base model before you've quantized)
DEFAULT_PHASE = os.environ.get("ADAPTFM_PHASE", "phase2")

# Optional HF token. The Qwen weights are PUBLIC (your download worked without one), so a
# token is only needed for higher Hub rate limits / pulling gated eval datasets. Store it
# SAFELY as a Modal Secret - it lives in Modal's encrypted store, never on disk or in git:
#   modal secret create huggingface HF_TOKEN=hf_xxxxx
# then enable it for the session (cmd):  set ADAPTFM_USE_HF_SECRET=1
HF_SECRETS = (
    [modal.Secret.from_name("huggingface")]
    if os.environ.get("ADAPTFM_USE_HF_SECRET") == "1"
    else []
)

# Per-phase serving env. serve.py reads all of these. Adding a phase = adding a dict.
PHASE_CONFIGS: dict[str, dict[str, str]] = {
    # Unoptimised reference - bf16, no quant, no spec-decode. For baseline.json.
    "baseline": {
        "MODEL_PATH": "/models/qwen-base",
        "ENABLE_CHUNKED_PREFILL": "1",
    },
    # INT4 body (Marlin); MTP/lm_head stay BF16. CUDA graphs on (no enforce-eager).
    # QUANTIZATION left unset: vLLM auto-detects compressed-tensors W4A16 from the
    # checkpoint's quantization_config and selects the Marlin INT4 kernel automatically.
    "phase1": {
        "MODEL_PATH": "/models/qwen-awq",
        "ENABLE_CHUNKED_PREFILL": "1",
    },
    # + native MTP speculative decoding.
    "phase2": {
        "MODEL_PATH": "/models/qwen-awq",
        "SPECULATIVE_CONFIG": '{"method":"mtp","num_speculative_tokens":2}',
        "ENABLE_CHUNKED_PREFILL": "1",
    },
    # + fp8 KV cache + single-stream latency tuning (max_num_seqs=1).
    "phase3": {
        "MODEL_PATH": "/models/qwen-awq",
        "SPECULATIVE_CONFIG": '{"method":"mtp","num_speculative_tokens":3}',
        "KV_CACHE_DTYPE": "fp8",
        "MAX_NUM_SEQS": "1",
        "ENABLE_CHUNKED_PREFILL": "1",
    },
}

app = modal.App("adaptfm-qwen")

# Mount our local scripts into every image.
def with_code(img: "modal.Image") -> "modal.Image":
    return (
        img.add_local_dir("serve", remote_path="/root/serve")
        .add_local_dir("eval", remote_path="/root/eval")
        .add_local_dir("quantize", remote_path="/root/quantize")
    )


# Three purpose-built images so the cheap must-do-first steps (download + MTP check) and
# quantization do NOT depend on the bleeding-edge vLLM build. Only serve_image is gated
# on VLLM_VERSION, so you can retire the "does Qwen3.5 ship MTP?" risk and produce the
# 4-bit model before ever touching vLLM.
#   io_image    : weights download + MTP inspection (stdlib + hf_hub; no torch, no vLLM)
#   quant_image : 4-bit quantization (torch + llm-compressor; no vLLM)
#   serve_image : vLLM serving / latency / quality  <-- the only vLLM-version-sensitive one
io_image = with_code(
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub[hf_transfer]>=0.24")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

quant_image = with_code(
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.3",
        "transformers>=4.44",
        "llmcompressor>=0.3.0",
        "datasets>=2.20",
        "accelerate>=0.30",
        "safetensors>=0.4",
        "huggingface_hub[hf_transfer]>=0.24",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

serve_image = with_code(
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        f"vllm=={VLLM_VERSION}",
        "transformers>=4.44",
        "fastapi>=0.110",
        "uvicorn[standard]>=0.29",
        "httpx>=0.27",
        "requests>=2.31",
        "datasets>=2.20",
        # Match the competition's local-eval prerequisites exactly.
        "lm-eval==0.4.11",
        "langdetect",
        "immutabledict",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

models = modal.Volume.from_name("adaptfm-models", create_if_missing=True)
hf_cache = modal.Volume.from_name("adaptfm-hf-cache", create_if_missing=True)
VOLUMES = {"/models": models, "/root/.cache/huggingface": hf_cache}
GPU = "A10G"
HOUR = 60 * 60


# --------------------------------------------------------------------------- #
#  Phase 0: download + inspect                                                 #
# --------------------------------------------------------------------------- #
@app.function(image=io_image, volumes=VOLUMES, timeout=2 * HOUR, secrets=HF_SECRETS)
def download_base():
    from huggingface_hub import snapshot_download

    dest = "/models/qwen-base"
    print(f"[download] {MODEL_REPO} -> {dest}")
    snapshot_download(MODEL_REPO, local_dir=dest, ignore_patterns=["*.gguf", "*.pth"])
    models.commit()
    print("[download] done; verifying MTP head...")
    subprocess.run(["python", "/root/eval/check_mtp.py", dest], check=False)


@app.function(image=io_image, volumes=VOLUMES, timeout=HOUR)
def inspect_model(which: str = "base"):
    path = {"base": "/models/qwen-base", "awq": "/models/qwen-awq"}.get(which, which)
    # STRICT for the quantized model: MTP head + lm_head MUST stay high-precision.
    strict = ["--strict"] if which != "base" else []
    rc = subprocess.run(["python", "/root/eval/check_mtp.py", path, *strict]).returncode
    if rc != 0:
        raise SystemExit(f"[inspect] check_mtp failed for {path} (rc={rc})")


# --------------------------------------------------------------------------- #
#  Phase 1: quantize                                                           #
# --------------------------------------------------------------------------- #
@app.function(image=quant_image, gpu=GPU, volumes=VOLUMES, timeout=2 * HOUR, secrets=HF_SECRETS)
def quantize_model():
    cmd = [
        "python", "/root/quantize/awq_quantize.py",
        "--src", "/models/qwen-base",
        "--dst", "/models/qwen-awq",
    ]
    print(f"[quantize] {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    models.commit()
    subprocess.run(["python", "/root/eval/check_mtp.py", "/models/qwen-awq", "--strict"], check=True)


# --------------------------------------------------------------------------- #
#  Shared helper: boot serve.py for a given phase, wait until /ping is 200     #
# --------------------------------------------------------------------------- #
def _boot_serve(phase: str) -> subprocess.Popen:
    import httpx

    cfg = PHASE_CONFIGS[phase]
    if not os.path.isdir(cfg["MODEL_PATH"]):
        raise SystemExit(
            f"[serve] MODEL_PATH {cfg['MODEL_PATH']} does not exist. For phase1/2/3, run "
            f"`modal run modal_app.py::quantize` first. To serve/measure the BASE model, "
            f"use `--phase baseline`."
        )
    env = os.environ.copy()
    env.update(cfg)
    env.setdefault("SERVED_MODEL_NAME", MODEL_REPO)
    print(f"[serve] phase={phase} env={cfg}")
    proc = subprocess.Popen(["python", "/root/serve/serve.py"], env=env)
    deadline = time.time() + 900
    with httpx.Client(timeout=5.0) as c:
        while time.time() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"serve.py exited early (rc={proc.returncode})")
            try:
                if c.get("http://localhost:8080/ping").status_code == 200:
                    print("[serve] ready.")
                    return proc
            except Exception:
                pass
            time.sleep(2.0)
    proc.kill()
    raise TimeoutError("serve.py did not become ready in 900s")


# --------------------------------------------------------------------------- #
#  Latency benchmark (self-contained: boots serve, measures, tears down)       #
# --------------------------------------------------------------------------- #
@app.function(image=serve_image, gpu=GPU, volumes=VOLUMES, timeout=2 * HOUR, secrets=HF_SECRETS)
def bench_fn(phase: str = "phase1", save_baseline: bool = False, runs: int = 50):
    cfg = PHASE_CONFIGS[phase]
    proc = _boot_serve(phase)
    try:
        out = "/models/baseline.json" if save_baseline else f"/models/latency_{phase}.json"
        cmd = [
            "python", "/root/eval/latency_bench.py",
            "--base-url", "http://localhost:8080",
            "--model", MODEL_REPO,
            "--tokenizer", cfg["MODEL_PATH"],
            "--runs", str(runs),
            "--output", out,
        ]
        baseline = "/models/baseline.json"
        if not save_baseline and os.path.exists(baseline):
            cmd += ["--baseline", baseline]
        subprocess.run(cmd, check=True)
        models.commit()
    finally:
        proc.terminate()


# --------------------------------------------------------------------------- #
#  Quality gates (boots serve, runs lm-eval at a sample fraction)              #
# --------------------------------------------------------------------------- #
@app.function(image=serve_image, gpu=GPU, volumes=VOLUMES, timeout=4 * HOUR, secrets=HF_SECRETS)
def quality_fn(phase: str = "phase1", limit: float = 0.1):
    """Run the three quality gates against the live server.

    Prefer the competition's official harness if you have dropped it in eval/
    (eval/run_quality_local.py). Otherwise we fall back to lm-eval with the standard
    task names below - VERIFY these match the official tasks/few-shot settings before
    trusting the numbers, since gate thresholds are tight.
    """
    proc = _boot_serve(phase)
    try:
        official = "/root/eval/run_quality_local.py"
        if os.path.exists(official):
            subprocess.run(["python", official, "--base-url", "http://localhost:8080",
                            "--limit", str(limit)], check=True)
            return
        # Fallback: lm-eval via the OpenAI-compatible chat endpoint.
        # MMLU-Pro + IFEval => thinking OFF; GPQA-Diamond => thinking ON.
        common = [
            "lm_eval", "--model", "local-chat-completions",
            "--model_args",
            "base_url=http://localhost:8080/v1/chat/completions,"
            f"model={MODEL_REPO},num_concurrent=1,max_retries=2",
            "--limit", str(limit), "--apply_chat_template",
        ]
        print("[quality] MMLU-Pro + IFEval (thinking OFF)")
        subprocess.run(common + ["--tasks", "mmlu_pro,ifeval",
                                  "--gen_kwargs", "enable_thinking=false"], check=False)
        print("[quality] GPQA-Diamond (thinking ON)")
        subprocess.run(common + ["--tasks", "gpqa_diamond_zeroshot",
                                  "--gen_kwargs", "enable_thinking=true"], check=False)
        print("\n[quality] Gates: MMLU-Pro>=0.621  IFEval>=0.814  GPQA-Diamond>=0.630")
    finally:
        proc.terminate()


# --------------------------------------------------------------------------- #
#  Interactive serving: `modal serve modal_app.py`                             #
# --------------------------------------------------------------------------- #
@app.function(image=serve_image, gpu=GPU, volumes=VOLUMES, timeout=4 * HOUR,
              max_containers=1, secrets=HF_SECRETS)
@modal.web_server(8080, startup_timeout=900)
def serve_web():
    cfg = PHASE_CONFIGS[DEFAULT_PHASE]
    if not os.path.isdir(cfg["MODEL_PATH"]):
        raise SystemExit(
            f"[serve_web] {cfg['MODEL_PATH']} not found for phase '{DEFAULT_PHASE}'. "
            f"Quantize first, or `set ADAPTFM_PHASE=baseline` to serve the base model."
        )
    env_updates = {**cfg, "SERVED_MODEL_NAME": MODEL_REPO}
    for k, v in env_updates.items():
        os.environ[k] = v
    print(f"[serve_web] phase={DEFAULT_PHASE} env={cfg}")
    subprocess.Popen(["python", "/root/serve/serve.py"])


# --------------------------------------------------------------------------- #
#  Local entrypoints (what you type)                                           #
# --------------------------------------------------------------------------- #
@app.local_entrypoint()
def download():
    download_base.remote()


@app.local_entrypoint()
def inspect(which: str = "base"):
    inspect_model.remote(which)


@app.local_entrypoint()
def quantize():
    quantize_model.remote()


@app.local_entrypoint()
def bench(phase: str = "phase1", save_baseline: bool = False, runs: int = 50):
    bench_fn.remote(phase, save_baseline, runs)


@app.local_entrypoint()
def quality(phase: str = "phase1", limit: float = 0.1):
    quality_fn.remote(phase, limit)
