#!/usr/bin/env python3
"""Apply a PEFT LoRA adapter that targets only lm_head to a QEngine checkpoint.

Why this exists: `qengine_convert.py --lora` refuses when the BF16 source revision
differs from the one the base checkpoint manifest was built from (Qwen4-35B-A3B:
the MTP layer changed between revisions). When the adapter touches only lm_head,
no conversion is needed: QwenEngine stores lm_head.weight as pass-through BF16 in
base.safetensors, so the merge is exactly W' = W + (alpha/r) * B @ A in fp32 with
one bf16 rounding. Every other tensor stays byte-identical.

Usage:
  apply_lmhead_lora.py <checkpoint_dir> <lora_dir> [--dry-run]

The checkpoint directory must contain base.safetensors with lm_head.weight (bf16).
The script writes base.safetensors.new next to the original and renames it over
base.safetensors atomically; all other files are untouched.
"""
import argparse, json, os, sys
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("lora")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--key", default="lm_head.weight")
    a = ap.parse_args()

    cfg = json.load(open(os.path.join(a.lora, "adapter_config.json")))
    targets = cfg.get("target_modules") or []
    if targets not in (["lm_head"], "lm_head"):
        sys.exit(f"adapter targets {targets}, expected only lm_head")
    r = float(cfg.get("r", 1)); alpha = float(cfg.get("lora_alpha", 1.0))
    scale = alpha / r
    shard = os.path.join(a.lora, "adapter_model.safetensors")
    with safe_open(shard, "pt") as f:
        keys = list(f.keys())
        A = f.get_tensor([k for k in keys if "lora_A" in k][0]).float()
        B = f.get_tensor([k for k in keys if "lora_B" in k][0]).float()
    delta = (B @ A) * scale

    base = os.path.join(a.ckpt, "base.safetensors")
    with safe_open(base, "pt") as f:
        info = f.get_slice(a.key) if False else None
        old_shape = None
        old = f.get_tensor(a.key)
    if old.shape != delta.shape:
        sys.exit(f"shape mismatch: lm_head {tuple(old.shape)} vs delta {tuple(delta.shape)}")
    new = (old.float() + delta).to(torch.bfloat16)
    d = (new.float() - old.float())
    print(f"r={r} alpha={alpha} key={a.key} shape={tuple(old.shape)}")
    print(f"delta absmax={delta.abs().max().item():.5f} rel_norm={delta.norm().item()/old.float().norm().item():.4f}")
    print(f"old absmax={old.float().abs().max().item():.5f} new absmax={new.float().abs().max().item():.5f}")
    if a.dry_run:
        print("dry-run: nothing written")
        return
    w = load_file(base)
    if a.key not in w:
        sys.exit(f"{a.key} not found in {base}")
    w[a.key] = new
    tmp = base + ".new"
    save_file(w, tmp, metadata={"format": "pt"})
    n0 = os.path.getsize(base); n1 = os.path.getsize(tmp)
    os.replace(tmp, base)
    print(f"written {base} ({n0} -> {n1} bytes, {len(w)} tensors)")

if __name__ == "__main__":
    main()
