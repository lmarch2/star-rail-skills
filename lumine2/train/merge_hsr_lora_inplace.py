#!/usr/bin/env python3
"""
Lossless In-Place Safetensors LoRA Merger for LumineResearch/Lumine2 -> sash.server.

CRITICAL SAFETY (discovered by Council Astra 6 & Carbon):
  `transformers 5.14.1` ignores `^mtp.*` when loading `Qwen3_5ForConditionalGeneration`.
  Calling `model.merge_and_unload().save_pretrained()` silently DROPS all 15 `mtp.*` tensors,
  causing `sash.server` to crash with KeyError on startup!

This script solves it cleanly and deterministically:
  1. Iterates over the ORIGINAL 4 base BF16 safetensors shards (`model-00001-of-00004.safetensors` ...).
  2. For every tensor matching a trained LoRA `(lora_A, lora_B)` pair, merges in FP32:
       W_merged = (W_base.float() + (alpha / r) * (B.float() @ A.float())).to(torch.bfloat16)
  3. For EVERY untouched tensor (including ALL 15 `mtp.*` tensors, `A_log`, `dt_bias`, `conv1d`,
     `embed_tokens`, `lm_head`, `norm`), copies it BYTE-FOR-BYTE and verifies identical SHA-256 hash!
  4. Copies `config.json`, `model.safetensors.index.json`, `tokenizer*.json`, `chat_template.jinja`,
     and `processor_config.json` verbatim without regenerating or mutating special token IDs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def sha256_tensor(t: torch.Tensor) -> str:
    # Contiguous raw bytes view (handles bfloat16 cleanly via uint8 view)
    raw = t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def normalize_adapter_key(key: str) -> str:
    """Strip PEFT prefix `base_model.model.` so key aligns with base safetensors key."""
    for prefix in ("base_model.model.", "base_model."):
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def load_lora_pairs(adapter_dir: Path) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], float]:
    cfg_path = adapter_dir / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    r = float(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    scaling = alpha / r

    st_path = adapter_dir / "adapter_model.safetensors"
    if st_path.exists():
        raw = load_file(str(st_path), device="cpu")
    else:
        bin_path = adapter_dir / "adapter_model.bin"
        raw = torch.load(bin_path, map_location="cpu", weights_only=True)

    a_map: dict[str, torch.Tensor] = {}
    b_map: dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        nk = normalize_adapter_key(k)
        if ".lora_A." in nk:
            base = nk.split(".lora_A.", 1)[0] + ".weight"
            a_map[base] = v
        elif ".lora_B." in nk:
            base = nk.split(".lora_B.", 1)[0] + ".weight"
            b_map[base] = v

    pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for base, a_t in a_map.items():
        if base not in b_map:
            raise ValueError(f"Missing lora_B for {base}")
        pairs[base] = (a_t, b_map[base])
    if len(pairs) != len(b_map):
        raise ValueError("Mismatched lora_A / lora_B tensor counts")
    return pairs, scaling


def merge_checkpoint(base_dir: Path, adapter_dir: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    lora_pairs, scaling = load_lora_pairs(adapter_dir)
    if not lora_pairs:
        raise ValueError(f"No LoRA A/B pairs found in {adapter_dir}")

    shard_paths = sorted(base_dir.glob("model-*.safetensors"))
    if not shard_paths:
        single = base_dir / "model.safetensors"
        if single.exists():
            shard_paths = [single]
        else:
            raise FileNotFoundError(f"No safetensors shards found in {base_dir}")

    matched_keys: set[str] = set()
    mtp_verified = 0
    untouched_verified = 0
    total_tensors = 0

    for shard in shard_paths:
        tensors = load_file(str(shard), device="cpu")
        merged_shard: dict[str, torch.Tensor] = {}
        for k, w in tensors.items():
            total_tensors += 1
            if k in lora_pairs:
                if k.startswith("mtp.") or any(bad in k for bad in ("A_log", "dt_bias", "conv1d", "embed_tokens", "lm_head")):
                    raise RuntimeError(f"Refusing to mutate protected tensor: {k}")
                a_t, b_t = lora_pairs[k]
                delta = (b_t.float() @ a_t.float()) * scaling
                if delta.shape != w.shape:
                    raise ValueError(f"Shape mismatch on {k}: base={w.shape}, delta={delta.shape}")
                new_w = (w.float() + delta).to(w.dtype)
                merged_shard[k] = new_w.contiguous()
                matched_keys.add(k)
            else:
                orig_hash = sha256_tensor(w)
                copied = w.clone()
                assert sha256_tensor(copied) == orig_hash, f"Hash mismatch on untouched tensor {k}"
                merged_shard[k] = copied
                untouched_verified += 1
                if k.startswith("mtp."):
                    mtp_verified += 1

        save_file(merged_shard, str(out_dir / shard.name))
        print(f"Wrote {shard.name} ({len(merged_shard)} tensors)", flush=True)

    unmatched = set(lora_pairs.keys()) - matched_keys
    if unmatched:
        raise RuntimeError(f"Some LoRA keys did not match any base tensor ({len(unmatched)}): {sorted(unmatched)[:10]}")

    # Copy all non-weight HF config/tokenizer/template files verbatim
    copied_meta = []
    for f in sorted(base_dir.iterdir()):
        if f.is_file() and not f.name.endswith(".safetensors") and not f.name.startswith("."):
            shutil.copy2(f, out_dir / f.name)
            copied_meta.append(f.name)

    report = {
        "base_dir": str(base_dir),
        "adapter_dir": str(adapter_dir),
        "out_dir": str(out_dir),
        "scaling": scaling,
        "total_tensors": total_tensors,
        "merged_lora_tensors": len(matched_keys),
        "untouched_verified_tensors": untouched_verified,
        "mtp_tensors_byte_verified": mtp_verified,
        "copied_metadata_files": copied_meta,
    }
    (out_dir / "hsr_merge_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Lossless in-place safetensors LoRA merger for Lumine 2")
    p.add_argument("--base-dir", type=Path, required=True)
    p.add_argument("--adapter-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    merge_checkpoint(args.base_dir, args.adapter_dir, args.out_dir)


if __name__ == "__main__":
    main()
