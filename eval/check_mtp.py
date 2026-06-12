#!/usr/bin/env python3
"""
check_mtp.py - CPU-only inspector that confirms a Qwen3.5-4B checkpoint carries a
native MTP (multi-token-prediction) head, and reports the dtype of the
speculative-decoding-critical tensors.

Why this exists
---------------
The single highest-leverage optimisation in this sprint is native MTP speculative
decoding. If quantization silently strips or quantizes the MTP head / lm_head, vLLM
will load the model fine but spec-decode acceptance collapses to ~0 and we get *zero*
speedup from it. This script lets us assert, before we ever boot a GPU, that:

  1. The base model actually ships an MTP head (mtp.* / nextn.* tensors).
  2. After quantization, those tensors are still present and still in a high-precision
     dtype (BF16/FP16), i.e. they were correctly excluded from the 4-bit pass.

It reads only the safetensors *headers* (8-byte length prefix + JSON), so it never
loads weights into memory and runs in <1s on any machine.

Usage
-----
    python eval/check_mtp.py /path/to/qwen-base          # inspect base model
    python eval/check_mtp.py /path/to/qwen-awq --strict  # assert MTP present + BF16

Exit code is non-zero when --strict is set and the MTP head is missing or quantized,
so it can be used as a gate in CI / the build pipeline.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

# Substrings that identify the speculative-decoding head across Qwen MTP variants.
MTP_MARKERS = ("mtp", "nextn", "next_n", "eh_proj", "eagle")
# Markers that indicate a tensor has been 4-bit quantized (AWQ / GPTQ / compressed-tensors).
QUANT_MARKERS = ("qweight", "qzeros", "g_idx", "weight_scale", "weight_packed", "scales")
# High-precision dtypes we *want* the MTP head and lm_head to keep.
HIGH_PRECISION = {"BF16", "F16", "F32"}


def read_safetensors_header(path: Path) -> dict:
    """Parse a .safetensors header without loading any tensor data."""
    with path.open("rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_len))
    header.pop("__metadata__", None)
    return header


def collect_tensors(model_dir: Path) -> dict[str, dict]:
    """Return {tensor_name: {"dtype": str, "shape": list}} across all shards."""
    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        sys.exit(f"[check_mtp] No .safetensors files found in {model_dir}")
    tensors: dict[str, dict] = {}
    for shard in files:
        for name, meta in read_safetensors_header(shard).items():
            tensors[name] = {"dtype": meta.get("dtype", "?"), "shape": meta.get("shape", [])}
    return tensors


def load_config(model_dir: Path) -> dict:
    cfg = model_dir / "config.json"
    return json.loads(cfg.read_text()) if cfg.exists() else {}


def main() -> int:
    ap = argparse.ArgumentParser(description="Confirm native MTP head + report critical dtypes.")
    ap.add_argument("model_dir", type=Path, help="Path to the (possibly quantized) model directory")
    ap.add_argument("--strict", action="store_true",
                    help="Exit non-zero if MTP head is missing or not high-precision.")
    args = ap.parse_args()

    model_dir: Path = args.model_dir
    if not model_dir.is_dir():
        sys.exit(f"[check_mtp] {model_dir} is not a directory")

    cfg = load_config(model_dir)
    tensors = collect_tensors(model_dir)

    # --- config-level signals -------------------------------------------------
    print(f"== config.json ({model_dir}) ==")
    print(f"  architectures        : {cfg.get('architectures')}")
    print(f"  model_type           : {cfg.get('model_type')}")
    for key in cfg:
        kl = key.lower()
        if any(m in kl for m in ("nextn", "mtp", "speculat", "draft", "num_hidden")):
            print(f"  {key:21}: {cfg[key]}")
    quant_cfg = cfg.get("quantization_config")
    if quant_cfg:
        print(f"  quantization_config  : method={quant_cfg.get('quant_method')} "
              f"bits={quant_cfg.get('bits')} group_size={quant_cfg.get('group_size')}")
        ignored = quant_cfg.get("modules_to_not_convert") or quant_cfg.get("ignore")
        if ignored:
            print(f"  not-converted/ignore : {ignored}")

    # --- tensor-level signals -------------------------------------------------
    mtp_tensors = {n: m for n, m in tensors.items()
                   if any(mk in n.lower() for mk in MTP_MARKERS)}
    lm_head = {n: m for n, m in tensors.items() if "lm_head" in n.lower()}
    quantized = [n for n in tensors if any(mk in n.lower() for mk in QUANT_MARKERS)]

    print(f"\n== tensors ==")
    print(f"  total tensors        : {len(tensors)}")
    print(f"  quantized tensors    : {len(quantized)} "
          f"({'4-bit body present' if quantized else 'no quantized weights -> BF16 model'})")

    print(f"\n== MTP head ({len(mtp_tensors)} tensors) ==")
    if not mtp_tensors:
        print("  !! NO MTP / nextn tensors found. Native MTP spec-decode will NOT work.")
    else:
        for name in sorted(mtp_tensors)[:24]:
            print(f"  {mtp_tensors[name]['dtype']:5} {name}  {mtp_tensors[name]['shape']}")
        if len(mtp_tensors) > 24:
            print(f"  ... (+{len(mtp_tensors) - 24} more)")

    print(f"\n== lm_head ==")
    for name, m in lm_head.items():
        print(f"  {m['dtype']:5} {name}  {m['shape']}")

    # --- strict gate ----------------------------------------------------------
    mtp_dtypes = {m["dtype"] for m in mtp_tensors.values()}
    lm_dtypes = {m["dtype"] for m in lm_head.values()}
    mtp_high_precision = bool(mtp_tensors) and mtp_dtypes.issubset(HIGH_PRECISION)
    lm_high_precision = (not lm_head) or lm_dtypes.issubset(HIGH_PRECISION)

    print(f"\n== verdict ==")
    print(f"  MTP head present     : {bool(mtp_tensors)}")
    print(f"  MTP head high-prec   : {mtp_high_precision} (dtypes={sorted(mtp_dtypes) or 'n/a'})")
    print(f"  lm_head high-prec    : {lm_high_precision} (dtypes={sorted(lm_dtypes) or 'n/a'})")

    if args.strict:
        problems = []
        if not mtp_tensors:
            problems.append("MTP head missing")
        elif not mtp_high_precision:
            problems.append(f"MTP head quantized (dtypes={sorted(mtp_dtypes)})")
        if not lm_high_precision:
            problems.append(f"lm_head quantized (dtypes={sorted(lm_dtypes)})")
        if problems:
            print(f"\n[check_mtp] STRICT FAIL: {'; '.join(problems)}")
            return 1
        print("\n[check_mtp] STRICT PASS: MTP head present and high-precision.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
