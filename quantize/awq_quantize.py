#!/usr/bin/env python3
"""
awq_quantize.py - 4-bit (W4A16) quantization of Qwen3.5-4B that PRESERVES the native
MTP head and lm_head in BF16.

Why the care around MTP
-----------------------
Native MTP speculative decoding is our biggest speedup lever. If the quantizer either
(a) quantizes the MTP head / lm_head, or (b) silently drops the MTP tensors when the
model is loaded through `transformers`, then vLLM still loads but spec-decode acceptance
collapses to ~0. So we:
  1. Quantize with an explicit `ignore` list covering lm_head + every MTP-ish module.
  2. Run a repair pass that copies any MTP/nextn tensors missing from the output back in
     from the source checkpoint (and patches the safetensors index + config).
  3. Leave the final strict verification to eval/check_mtp.py.

Quantizer: llm-compressor (vLLM's recommended path; robust arch coverage + explicit
ignore list). Produces a compressed-tensors W4A16 checkpoint that vLLM auto-detects and
runs on Marlin INT4 kernels on the A10G. We try AWQModifier first and fall back to
GPTQModifier (both are weight-only 4-bit; functionally equivalent for our purposes).

Usage
-----
    python quantize/awq_quantize.py --src /models/qwen-base --dst /models/qwen-awq
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

# Modules we must NEVER quantize (kept BF16). Regexes match llm-compressor's `ignore`.
IGNORE = ["lm_head", "re:.*mtp.*", "re:.*nextn.*", "re:.*next_n.*", "re:.*eagle.*", "re:.*eh_proj.*"]
MTP_MARKERS = ("mtp", "nextn", "next_n", "eh_proj", "eagle")
# safetensors dtype -> bytes per element (for index total_size bookkeeping).
DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4,
               "I16": 2, "I8": 1, "U8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1}


# --------------------------------------------------------------------------- #
#  Quantization                                                                #
# --------------------------------------------------------------------------- #
def _load_model(src: str):
    """Load the model robustly. Qwen3.5's arch is `Qwen3_5ForConditionalGeneration`, so we
    resolve the exact class from config.architectures first (works if the installed
    transformers ships it natively), then fall back to the auto classes."""
    import transformers
    from transformers import AutoConfig, AutoTokenizer

    kw = dict(torch_dtype="auto", device_map="auto", trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(src, trust_remote_code=True)
    arch = (getattr(cfg, "architectures", None) or [None])[0]
    cls = getattr(transformers, arch, None) if arch else None

    if cls is not None:
        print(f"[awq] loading via {arch}")
        model = cls.from_pretrained(src, **kw)
    else:
        print(f"[awq] '{arch}' is not a top-level transformers class; trying AutoModelForCausalLM")
        try:
            model = transformers.AutoModelForCausalLM.from_pretrained(src, **kw)
        except Exception as e:  # noqa: BLE001
            print(f"[awq] AutoModelForCausalLM failed ({e}); falling back to AutoModel")
            model = transformers.AutoModel.from_pretrained(src, **kw)
    tokenizer = AutoTokenizer.from_pretrained(src, trust_remote_code=True)
    return model, tokenizer


def quantize(src: str, dst: str, bits: int, group_size: int, n_calib: int, seqlen: int):
    from llmcompressor import oneshot

    print(f"[awq] loading {src}")
    model, tokenizer = _load_model(src)

    scheme = f"W{bits}A16"
    try:
        from llmcompressor.modifiers.awq import AWQModifier
        recipe = AWQModifier(ignore=IGNORE, scheme=scheme, targets=["Linear"])
        print(f"[awq] using AWQModifier scheme={scheme} group_size={group_size}")
    except Exception as e:  # noqa: BLE001 - fall back to GPTQ if AWQ unavailable
        from llmcompressor.modifiers.quantization import GPTQModifier
        recipe = GPTQModifier(ignore=IGNORE, scheme=scheme, targets=["Linear"], group_size=group_size)
        print(f"[awq] AWQModifier unavailable ({e}); using GPTQModifier scheme={scheme}")

    oneshot(
        model=model,
        tokenizer=tokenizer,
        dataset="open_platypus",
        recipe=recipe,
        output_dir=dst,
        max_seq_length=seqlen,
        num_calibration_samples=n_calib,
    )
    tokenizer.save_pretrained(dst)
    print(f"[awq] quantized checkpoint saved -> {dst}")


# --------------------------------------------------------------------------- #
#  safetensors helpers (header-only, no full load)                             #
# --------------------------------------------------------------------------- #
def read_header(path: Path) -> dict:
    with path.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return header


def list_tensors(model_dir: Path) -> dict[str, str]:
    """Return {tensor_name: shard_filename} for a model dir (index or single file)."""
    index = model_dir / "model.safetensors.index.json"
    if index.exists():
        return json.loads(index.read_text())["weight_map"]
    single = model_dir / "model.safetensors"
    if single.exists():
        return {name: "model.safetensors" for name in read_header(single)}
    # Sharded without index (unusual): scan every shard.
    out = {}
    for shard in sorted(model_dir.glob("*.safetensors")):
        for name in read_header(shard):
            out[name] = shard.name
    return out


def nbytes(meta: dict) -> int:
    n = 1
    for d in meta.get("shape", []):
        n *= d
    return n * DTYPE_BYTES.get(meta.get("dtype", "F16"), 2)


# --------------------------------------------------------------------------- #
#  Repair pass: re-attach any MTP tensors the quantizer dropped                #
# --------------------------------------------------------------------------- #
def repair_mtp(src: str, dst: str):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    src_dir, dst_dir = Path(src), Path(dst)
    src_map = list_tensors(src_dir)
    dst_map = list_tensors(dst_dir)

    src_mtp = {n for n in src_map if any(m in n.lower() for m in MTP_MARKERS)}
    missing = sorted(n for n in src_mtp if n not in dst_map)

    print(f"[repair] MTP tensors in src={len(src_mtp)}, in dst={len(src_mtp) - len(missing)}, "
          f"missing={len(missing)}")
    _merge_mtp_config(src_dir, dst_dir)
    if not missing:
        print("[repair] nothing to copy; MTP head already present in dst.")
        return

    # Group missing tensors by their source shard, load them, write one extra shard.
    by_shard: dict[str, list[str]] = {}
    for name in missing:
        by_shard.setdefault(src_map[name], []).append(name)
    tensors = {}
    for shard, names in by_shard.items():
        with safe_open(str(src_dir / shard), framework="pt") as f:
            for name in names:
                tensors[name] = f.get_tensor(name)
    extra = "model-mtp-extra.safetensors"
    save_file(tensors, str(dst_dir / extra), metadata={"format": "pt"})
    print(f"[repair] wrote {len(tensors)} MTP tensors -> {extra}")

    _patch_index(src_dir, dst_dir, {name: extra for name in missing})
    del tensors
    torch.cuda.empty_cache() if torch.cuda.is_available() else None


def _patch_index(src_dir: Path, dst_dir: Path, new_entries: dict[str, str]):
    """Ensure dst has a model.safetensors.index.json that includes the new MTP shard."""
    index_path = dst_dir / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())
    else:
        # Build an index from the existing single file so multi-shard loading works.
        weight_map = list_tensors(dst_dir)
        index = {"metadata": {"total_size": 0}, "weight_map": weight_map}

    index["weight_map"].update(new_entries)

    # Recompute total_size across all shards referenced by the (now-merged) weight_map.
    total = 0
    for shard in {*index["weight_map"].values()}:
        for meta in read_header(dst_dir / shard).values():
            total += nbytes(meta)
    index.setdefault("metadata", {})["total_size"] = total
    index_path.write_text(json.dumps(index, indent=2))
    print(f"[repair] patched {index_path.name} ({len(index['weight_map'])} tensors, "
          f"total_size={total})")


def _merge_mtp_config(src_dir: Path, dst_dir: Path):
    """Copy MTP/nextn-related config keys from src into dst config if missing."""
    src_cfg = json.loads((src_dir / "config.json").read_text())
    dst_cfg_path = dst_dir / "config.json"
    dst_cfg = json.loads(dst_cfg_path.read_text())
    copied = []
    for key, val in src_cfg.items():
        kl = key.lower()
        if any(m in kl for m in ("nextn", "mtp", "speculat", "draft")) and key not in dst_cfg:
            dst_cfg[key] = val
            copied.append(key)
    if copied:
        dst_cfg_path.write_text(json.dumps(dst_cfg, indent=2))
        print(f"[repair] copied MTP config keys: {copied}")


def main():
    ap = argparse.ArgumentParser(description="W4A16 quantize Qwen3.5-4B, preserving MTP/lm_head.")
    ap.add_argument("--src", required=True, help="Source (bf16) model dir")
    ap.add_argument("--dst", required=True, help="Output (quantized) model dir")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--num-calibration-samples", type=int, default=256)
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--skip-quantize", action="store_true", help="Only run the MTP repair pass")
    args = ap.parse_args()

    if not args.skip_quantize:
        quantize(args.src, args.dst, args.bits, args.group_size,
                 args.num_calibration_samples, args.seqlen)
    repair_mtp(args.src, args.dst)
    print("\n[awq] done. Verify with: python eval/check_mtp.py", args.dst, "--strict")


if __name__ == "__main__":
    main()
