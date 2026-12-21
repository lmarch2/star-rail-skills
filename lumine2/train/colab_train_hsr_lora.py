#!/usr/bin/env python3
"""
Colab BF16 LoRA Fine-Tuning Script for LumineResearch/Lumine2 (Qwen3.5-9B) on Honkai: Star Rail.

Architecture & Engineering Highlights (Council Consensus: Carbon + Opus 4.8 + Astra 6 + GLM-5.3):
  1. Preserves Lumine 2's native Qwen3.5-9B chat template (add_non_thinking_prefix=False) and special tokens.
  2. Protects Gated DeltaNet (24 linear_attention layers) recurrence stability by NEVER touching
     A_log, dt_bias, conv1d, norm, in_proj_a, or in_proj_b — only applying LoRA to content projections
     (in_proj_qkv, in_proj_z, out_proj), 8 full_attention layers (q/k/v/o_proj), 32 MLPs, and visual.merger.
  3. Freezes embed_tokens, lm_head, final norm, and Vision backbone (blocks 0..26 by default; optional
     --unfreeze-top-vit enables LoRA on blocks.23..26).
  4. Sparse lm_head Cross-Entropy Loss: computes lm_head ONLY on supervised action/thought positions
     (labels != -100), avoiding full-sequence logits.
  5. Anti-Inertia (Zero-Action Collapse) Defenses:
     - Zero-Action History Injection (default 35%): randomly replaces prior turns' action strings in
       the window with empty `0 0 0` actions so the model cannot copy `a_{t-1}=0 -> a_t=0`.
     - Weighted token loss: non-empty movement/key targets weighted 2.0x; true empty `0 0 0` targets 0.2x.
  6. Sliding windows default to 16 frames. Only the adapter is checkpointed.
     See TODO.md for validation, resume and longer-context experiments.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

ACTION_START = "<|action_start|>"
ACTION_END = "<|action_end|>"
ACTION_SEP = "<|action_sep|>"
THOUGHT_START = "<|thought_start|>"
THOUGHT_END = "<|thought_end|>"
EMPTY_ACTION = (
    f"{ACTION_START}0 0 0"
    f"{ACTION_SEP}{ACTION_SEP}{ACTION_SEP}{ACTION_SEP}{ACTION_SEP}{ACTION_SEP}"
    f"{ACTION_END}"
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="BF16 LoRA fine-tuning for Lumine 2 (HSR)")
    p.add_argument("--model-dir", type=Path, required=True, help="Path to LumineResearch/Lumine2 HF dir")
    p.add_argument("--dataset-dir", type=Path, required=True, help="Dir containing train.jsonl, val.jsonl, frames/")
    p.add_argument("--prompt-file", type=Path, required=True, help="System prompt template (star_rail_events_cn.txt)")
    p.add_argument("--output-dir", type=Path, required=True, help="Output directory for LoRA adapters & logs")
    p.add_argument("--replay-jsonl", type=Path, default=None, help="Optional replay JSONL (e.g. Genshin shard)")
    p.add_argument("--replay-ratio", type=float, default=0.10, help="Fraction of replay windows if provided")

    # Window & sequence settings
    p.add_argument("--window-frames", type=int, default=16, help="Frames K per training window (8/16/32)")
    p.add_argument("--window-stride", type=int, default=8, help="Stride between windows in an episode")
    p.add_argument("--supervise-tail-frames", type=int, default=6, help="Compute loss on last M frames of window")
    p.add_argument("--zero-history-prob", type=float, default=0.35, help="Prob to inject empty action in prior turns")
    p.add_argument("--nonzero-loss-weight", type=float, default=2.0, help="Loss weight for non-empty action turns")
    p.add_argument("--empty-loss-weight", type=float, default=0.2, help="Loss weight for empty (0 0 0) turns")

    # LoRA architecture
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--unfreeze-top-vit", action="store_true", help="Also apply LoRA to visual.blocks.23..26")
    p.add_argument("--qlora-4bit", action="store_true", help="Use NF4 4-bit quantization (for 24GB L4 fallback)")

    # Optimization
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--save-every-steps", type=int, default=50)
    p.add_argument("--eval-every-steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run", action="store_true", help="Validate dataset & LoRA targets without GPU training")
    return p.parse_args()


def build_lora_target_regex(unfreeze_top_vit: bool = False) -> str:
    """Build exact regex targeting safe modules while protecting GDN recurrence & MTP/head."""
    patterns = [
        # 24 linear_attention layers: content projections ONLY (NO A_log, dt_bias, conv1d, in_proj_a/b!)
        r".*language_model\.layers\.\d+\.linear_attn\.(in_proj_qkv|in_proj_z|out_proj)$",
        # 8 full_attention layers
        r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$",
        # 32 language MLPs
        r".*language_model\.layers\.\d+\.mlp\.(gate_proj|up_proj|down_proj)$",
        # Vision-to-LLM spatial merger bottleneck
        r".*visual\.merger\.(linear_fc1|linear_fc2)$",
    ]
    if unfreeze_top_vit:
        patterns.append(r".*visual\.blocks\.(23|24|25|26)\.(attn\.qkv|attn\.proj|mlp\.linear_fc1|mlp\.linear_fc2)$")
    return "|".join(f"({p})" for p in patterns)


def format_action_text(row: dict[str, Any]) -> str:
    if isinstance(row.get("action_text"), str) and row["action_text"].startswith(ACTION_START):
        action_str = row["action_text"]
    else:
        act = row["action"]
        dx = int(round(act.get("dx", 0)))
        dy = int(round(act.get("dy", 0)))
        wheel = int(round(act.get("wheel", 0)))
        slices = act.get("slices", [""] * 6)
        if len(slices) != 6:
            raise ValueError(f"Expected 6 key slices, got {len(slices)}")
        action_str = (
            f"{ACTION_START}{dx} {dy} {wheel}"
            + "".join(f"{ACTION_SEP}{s.strip()}" for s in slices)
            + ACTION_END
        )
    thought = row.get("thought")
    if isinstance(thought, str) and thought.strip():
        return f"{THOUGHT_START}{thought.strip()}{THOUGHT_END}{action_str}"
    return action_str


def is_empty_action_text(text: str) -> bool:
    idx = text.find(ACTION_START)
    if idx < 0:
        return True
    return text[idx:].strip() == EMPTY_ACTION


@dataclass
class EpisodeWindow:
    rows: list[dict[str, Any]]
    base_dir: Path
    source: str


class HsrWindowDataset(Dataset):
    def __init__(
        self,
        jsonl_path: Path,
        base_dir: Path,
        window_frames: int,
        stride: int,
        replay_jsonl: Path | None = None,
        replay_ratio: float = 0.10,
        seed: int = 42,
    ):
        self.windows: list[EpisodeWindow] = []
        primary = self._load_windows(jsonl_path, base_dir, window_frames, stride, source="hsr")
        self.windows.extend(primary)

        if replay_jsonl and replay_jsonl.exists() and replay_ratio > 0 and primary:
            replay = self._load_windows(replay_jsonl, replay_jsonl.parent, window_frames, stride, source="replay")
            if replay:
                target_replay = max(1, int(len(primary) * replay_ratio / max(1e-6, 1.0 - replay_ratio)))
                rng = random.Random(seed)
                if len(replay) > target_replay:
                    replay = rng.sample(replay, target_replay)
                self.windows.extend(replay)

    @staticmethod
    def _load_windows(
        jsonl_path: Path, base_dir: Path, window_frames: int, stride: int, source: str
    ) -> list[EpisodeWindow]:
        episodes: dict[str, list[dict[str, Any]]] = defaultdict(list)
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                # hsr_dataset_builder writes paths relative to the recording root,
                # one level above built_dataset/. Within an episode file order is time order.
                if "image" in row and "episode" in row and "frame" not in row:
                    row["frame"] = str((jsonl_path.parent.parent / row["image"]).resolve())
                    row["episode_id"] = row["episode"]
                    row["action_text"] = row["action"]
                episodes[str(row.get("episode_id", "ep0"))].append(row)

        out: list[EpisodeWindow] = []
        for ep_id, rows in episodes.items():
            rows.sort(key=lambda r: r.get("ts_ms", 0))
            n = len(rows)
            if n == 0:
                continue
            if n <= window_frames:
                out.append(EpisodeWindow(rows=rows, base_dir=base_dir, source=source))
            else:
                for start in range(0, n - window_frames + 1, max(1, stride)):
                    out.append(EpisodeWindow(rows=rows[start : start + window_frames], base_dir=base_dir, source=source))
                if (n - window_frames) % max(1, stride) != 0:
                    out.append(EpisodeWindow(rows=rows[n - window_frames :], base_dir=base_dir, source=source))
        return out

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> EpisodeWindow:
        return self.windows[idx]


def build_messages_and_labels(
    win: EpisodeWindow,
    prompt_template: str,
    processor: Any,
    supervise_tail_frames: int,
    zero_history_prob: float,
    nonzero_loss_weight: float,
    empty_loss_weight: float,
    training: bool,
    rng: random.Random,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Encode a K-frame window with Lumine 2's exact chat_template and build per-token weights."""
    instruction = win.rows[-1].get("instruction") or "在崩坏：星穹铁道中向前探索并前往目标交互"
    system_text = (
        prompt_template
        .replace("<thinking_mode>", "Instant")
        .replace("<instruction>", instruction)
    )
    if "**当前目标**" not in system_text:
        system_text = f"{system_text.rstrip()}\n\n**运行模式**\nInstant\n\n**当前目标**\n{instruction}\n"

    n_frames = len(win.rows)
    sup_start = max(0, n_frames - supervise_tail_frames)

    messages: list[dict[str, Any]] = [{"role": "system", "content": system_text}]
    images: list[Image.Image] = []
    turn_targets: list[tuple[bool, float, str]] = []

    for i, row in enumerate(win.rows):
        frame_path = Path(row["frame"])
        if not frame_path.is_absolute():
            frame_path = win.base_dir / frame_path
        img = Image.open(frame_path).convert("RGB")
        if img.size != (1280, 720):
            img = img.resize((1280, 720), Image.BILINEAR)
        images.append(img)

        reply = format_action_text(row)
        is_supervised = i >= sup_start
        # Anti-inertia: inject empty action into non-supervised prior history turns
        if training and not is_supervised and zero_history_prob > 0 and rng.random() < zero_history_prob:
            reply_for_ctx = EMPTY_ACTION
        else:
            reply_for_ctx = reply

        base_w = float(row.get("sample_weight", row.get("weight", 1.0)))
        if is_empty_action_text(reply):
            turn_w = base_w * empty_loss_weight
        else:
            turn_w = base_w * nonzero_loss_weight

        messages.append({"role": "user", "content": [{"type": "image"}]})
        messages.append({"role": "assistant", "content": reply_for_ctx})
        turn_targets.append((is_supervised, turn_w, reply_for_ctx))

    full_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    batch = processor(text=[full_text], images=images, return_tensors="pt")
    input_ids = batch["input_ids"][0]
    seq_len = input_ids.shape[0]

    labels = torch.full((seq_len,), -100, dtype=torch.long)
    token_weights = torch.zeros((seq_len,), dtype=torch.float32)

    # Locate each assistant reply span precisely using atomic Lumine 2 special tokens
    tok = processor.tokenizer
    as_id = tok.convert_tokens_to_ids(ACTION_START)
    ae_id = tok.convert_tokens_to_ids(ACTION_END)
    ts_id = tok.convert_tokens_to_ids(THOUGHT_START)
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")

    ids_list = input_ids.tolist()
    spans: list[tuple[int, int]] = []
    cursor = 0
    while cursor < seq_len:
        if ids_list[cursor] in (as_id, ts_id):
            start = cursor
            end = start + 1
            while end < seq_len and ids_list[end] != ae_id:
                end += 1
            if end < seq_len and ids_list[end] == ae_id:
                # Include <|action_end|> and trailing <|im_end|> if immediately following
                stop = end + 1
                if stop < seq_len and ids_list[stop] == im_end_id:
                    stop += 1
                spans.append((start, stop))
                cursor = stop
                continue
        cursor += 1

    # Align found spans from the tail (ignore any marker mention inside system prompt if any)
    if len(spans) >= len(turn_targets):
        spans = spans[-len(turn_targets) :]

    if len(spans) != len(turn_targets):
        raise ValueError("Missing action spans. Check the tokenizer and chat template.")

    for (start, stop), (is_sup, w, _) in zip(spans, turn_targets):
        if not is_sup:
            continue
        labels[start:stop] = input_ids[start:stop]
        token_weights[start:stop] = w

    return batch, labels.unsqueeze(0), token_weights.unsqueeze(0)


def sparse_lm_head_loss(
    hidden_states: torch.Tensor,
    lm_head: torch.nn.Module,
    labels: torch.Tensor,
    token_weights: torch.Tensor,
) -> torch.Tensor:
    """Compute lm_head logits ONLY on supervised positions (labels != -100)."""
    shift_labels = labels[:, 1:]
    shift_weights = token_weights[:, 1:]
    valid_mask = shift_labels[0] != -100
    valid_idx = valid_mask.nonzero(as_tuple=False).flatten()
    if valid_idx.numel() == 0:
        return hidden_states.sum() * 0.0

    sel_hidden = hidden_states[:, valid_idx, :]  # [1, N_sup, H]
    sel_logits = lm_head(sel_hidden).float().squeeze(0)  # [N_sup, V]
    sel_targets = shift_labels[0, valid_idx]  # [N_sup]
    sel_weights = shift_weights[0, valid_idx].to(sel_logits.device)  # [N_sup]

    per_tok = F.cross_entropy(sel_logits, sel_targets, reduction="none")
    denom = sel_weights.sum().clamp_min(1e-6)
    return (per_tok * sel_weights).sum() / denom


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    train_jsonl = args.dataset_dir / "train.jsonl"
    val_jsonl = args.dataset_dir / "val.jsonl"
    if not train_jsonl.exists():
        raise FileNotFoundError(f"Missing {train_jsonl}")

    train_ds = HsrWindowDataset(
        train_jsonl,
        args.dataset_dir,
        window_frames=args.window_frames,
        stride=args.window_stride,
        replay_jsonl=args.replay_jsonl,
        replay_ratio=args.replay_ratio,
        seed=args.seed,
    )
    val_ds = (
        HsrWindowDataset(val_jsonl, args.dataset_dir, window_frames=args.window_frames, stride=args.window_frames)
        if val_jsonl.exists()
        else None
    )
    target_regex = build_lora_target_regex(args.unfreeze_top_vit)
    print(
        json.dumps(
            {
                "train_windows": len(train_ds),
                "val_windows": len(val_ds) if val_ds else 0,
                "window_frames": args.window_frames,
                "lora_r": args.lora_r,
                "lora_alpha": args.lora_alpha,
                "qlora_4bit": args.qlora_4bit,
                "target_regex": target_regex,
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    if args.dry_run:
        print("DRY_RUN OK")
        return

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    prompt_template = args.prompt_file.read_text(encoding="utf-8")
    processor = AutoProcessor.from_pretrained(args.model_dir, local_files_only=True)

    load_kwargs: dict[str, Any] = {
        "torch_dtype": torch.bfloat16,
        "device_map": "auto",
        "local_files_only": True,
    }
    if args.qlora_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    print(f"Loading Lumine 2 from {args.model_dir} ...", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(args.model_dir, **load_kwargs)
    model.config.use_cache = False
    if args.qlora_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Verify exact modules matched by regex (audit safety: zero A_log/dt_bias/conv1d/lm_head/mtp matches!)
    compiled = re.compile(target_regex)
    matched = [name for name, _ in model.named_modules() if compiled.search(name)]
    forbidden = [n for n in matched if any(bad in n for bad in ("A_log", "dt_bias", "conv1d", "in_proj_a", "in_proj_b", "lm_head", "embed_tokens", "mtp"))]
    if forbidden:
        raise RuntimeError(f"Safety check failed! Forbidden modules matched LoRA regex: {forbidden[:10]}")
    print(f"LoRA matched {len(matched)} modules (0 forbidden GDN/MTP/head modules).", flush=True)

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_regex,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    try:
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        print("Using AdamW8bit optimizer.", flush=True)
    except ImportError:
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        print("Using torch AdamW optimizer.", flush=True)

    total_micro_steps = len(train_ds) * args.epochs
    total_opt_steps = max(1, math.ceil(total_micro_steps / args.grad_accum))
    warmup_steps = max(1, int(total_opt_steps * args.warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    # Locate backbone (without lm_head) and lm_head for sparse CE loss
    base_model = model.get_base_model()
    lm_head = base_model.get_output_embeddings()
    backbone = base_model.model

    global_step = 0
    micro_step = 0
    running_loss = 0.0
    optimizer.zero_grad(set_to_none=True)
    t_start = time.time()

    for epoch in range(args.epochs):
        indices = list(range(len(train_ds)))
        rng.shuffle(indices)
        model.train()
        for idx in indices:
            win = train_ds[idx]
            batch, labels, weights = build_messages_and_labels(
                win,
                prompt_template,
                processor,
                supervise_tail_frames=args.supervise_tail_frames,
                zero_history_prob=args.zero_history_prob,
                nonzero_loss_weight=args.nonzero_loss_weight,
                empty_loss_weight=args.empty_loss_weight,
                training=True,
                rng=rng,
            )
            device = next(model.parameters()).device
            model_inputs = {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}
            labels = labels.to(device)
            weights = weights.to(device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outputs = backbone(**model_inputs, use_cache=False, return_dict=True)
                loss = sparse_lm_head_loss(outputs.last_hidden_state, lm_head, labels, weights)
                group_start = micro_step - micro_step % args.grad_accum
                group_size = min(args.grad_accum, total_micro_steps - group_start)
                scaled_loss = loss / group_size

            scaled_loss.backward()
            running_loss += float(loss.detach().cpu())
            micro_step += 1

            if micro_step % args.grad_accum == 0 or micro_step == total_micro_steps:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], args.max_grad_norm
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                avg_loss = running_loss / group_size
                running_loss = 0.0
                elapsed = time.time() - t_start
                vram_gb = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
                print(
                    f"[ep {epoch+1}/{args.epochs} | step {global_step}/{total_opt_steps}] "
                    f"loss={avg_loss:.4f} lr={scheduler.get_last_lr()[0]:.2e} vram={vram_gb:.1f}GB t={elapsed:.0f}s",
                    flush=True,
                )

                if global_step % args.save_every_steps == 0:
                    ckpt = args.output_dir / f"checkpoint-{global_step}"
                    model.save_pretrained(ckpt)
                    print(f"Saved adapter checkpoint -> {ckpt}", flush=True)

    final_dir = args.output_dir / "final_adapter"
    model.save_pretrained(final_dir)
    print(f"Training complete! Final LoRA adapter saved to {final_dir}", flush=True)


if __name__ == "__main__":
    main()
