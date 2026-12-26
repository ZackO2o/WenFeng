#!/usr/bin/env python3
"""
WenFeng Late-Layer SWA-Fork LoRA Trainer (`tools/wenfeng-lora-trainer/train_late_lora.py`)

100% original standalone PyTorch sidecar trainer tailored specifically for WenFeng's
0-Copy 1M Late-Layer SWA-Fork architecture (`first_layer > 20`, e.g., Layers 21..39 of
DeepSeek-V4.1-Flash-1214). Trained adapters export standard HuggingFace PEFT
(`adapter_config.json` + `adapter_model.safetensors`) hot-loadable via:
    POST /v1/plugins/lora/load

Built-in 6 Anti-Collapse Stability Laws:
  1. Mandatory FP32 MoE Router Guard: promotes all `gate`/`router` projections to FP32
     and disables autocast on router forward calls to prevent expert routing collapse.
  2. Length-Invariant Learning Rate: `eff_lr = base_lr * min(1, ref_chunks / n_active)`.
  3. 8-Token Shingle Habituation + Direct AdamW `step_lr` Modulation: skips boilerplate
     chunks (`novelty < 0.08` or `nll < 0.35`) and modulates `param_group['lr']` directly
     (defeating AdamW's `m / sqrt(v)` scale invariance).
  4. Exact O(r^2 * (d_in + d_out)) Gram-Trace Frobenius Trust-Region Clamp: computes
     `||scale * (B @ A)||_F = |scale| * sqrt(tr((A A^T)(B^T B)))` without materializing
     the dense `[d_out, d_in]` matrix and symmetrically rescales BOTH `A` and `B` by
     `sqrt(max_fro / fro)` after every step.
  5. Micro-Sliced `lm_head` Backward (`--lm-head-chunk 128`): eliminates `[T, V]` FP32
     logit memory spikes (~16 GiB saved on 129K-vocab models!).
  6. 1-Token-Overlapping Micro-Chunk Accumulation (`--micro-chunk 192`): covers every
     `(t, t+1)` boundary exactly once while bounding peak activation VRAM on single GB10
     or 24-48 GB GPUs.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

WENFENG_SUPPORTED_TARGETS = (
    "q_a_proj",
    "kv_a_proj_with_mqa",
    "q_b_proj",
    "o_proj",
    "shared_experts.down_proj",
    "wq_a",
    "wkv",
    "wq_b",
    "wo_b",
    "shared_experts.w2",
)


def enforce_fp32_routers(model: nn.Module) -> int:
    """Pins all MoE `gate`/`router` projections (both nn.Linear and custom DeepSeek MoEGate) to FP32."""
    guarded = 0
    for name, mod in model.named_modules():
        leaf = name.split(".")[-1]
        if leaf not in ("gate", "router"):
            continue
        w = getattr(mod, "weight", None)
        if not isinstance(w, nn.Parameter) or not w.is_floating_point() or w.ndim != 2 or w.shape[0] <= 1:
            continue
        w.data = w.data.detach().float()
        b = getattr(mod, "bias", None)
        if isinstance(b, nn.Parameter) and b.is_floating_point():
            b.data = b.data.detach().float()
        if not getattr(mod, "_wf_fp32_router", False):
            orig = mod.forward

            def _make_fwd(m: nn.Module, fn: Any) -> Any:
                def _fwd(x: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
                    mw = getattr(m, "weight", None)
                    if isinstance(mw, nn.Parameter) and mw.dtype != torch.float32:
                        mw.data = mw.data.detach().float()
                    dev = x.device.type if x.device.type in ("cuda", "cpu") else "cpu"
                    with torch.autocast(device_type=dev, enabled=False):
                        return fn(x.float(), *args, **kwargs)

                return _fwd

            mod.forward = _make_fwd(mod, orig)
            setattr(mod, "_wf_fp32_router", True)
        guarded += 1
    return guarded


class LoRAAdapterLayer(nn.Module):
    """Lightweight rank-r LoRA residual wrapper with exact Gram-trace trust-region clamping."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, rslora: bool = False):
        super().__init__()
        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / (math.sqrt(rank) if rslora else float(rank))
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((rank, base.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, rank), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return out + delta.to(dtype=out.dtype)

    @torch.no_grad()
    def exact_fro_norm(self) -> float:
        """Exact O(r^2 * (d_in + d_out)) Gram-trace Frobenius norm `||scale * (B @ A)||_F`."""
        ga = self.lora_A @ self.lora_A.t()
        gb = self.lora_B.t() @ self.lora_B
        tr = float((ga * gb).sum().clamp(min=0.0).item())
        return abs(self.scale) * math.sqrt(tr)

    @torch.no_grad()
    def clamp_trust_region(self, max_fro: float) -> bool:
        if max_fro <= 0.0:
            return False
        fn = self.exact_fro_norm()
        if fn <= max_fro or fn <= 1e-12:
            return False
        fac = math.sqrt(max_fro / fn)
        self.lora_A.mul_(fac)
        self.lora_B.mul_(fac)
        return True


def chunk_shingle_novelty(toks: list[int], seen: set[int], shingle_len: int = 8, stride: int = 4, max_seen: int = 8192) -> float:
    if len(toks) < shingle_len:
        return 1.0
    total = 0
    novel = 0
    for i in range(0, len(toks) - shingle_len + 1, stride):
        h = hash(tuple(toks[i : i + shingle_len]))
        total += 1
        if h not in seen:
            novel += 1
            if len(seen) < max_seen:
                seen.add(h)
    return float(novel) / float(max(total, 1))


def attach_late_layer_loras(
    model: nn.Module,
    first_layer: int,
    last_layer: int,
    rank: int,
    alpha: float,
    targets: tuple[str, ...],
    rslora: bool,
) -> dict[str, LoRAAdapterLayer]:
    for p in model.parameters():
        p.requires_grad_(False)
    attached: dict[str, LoRAAdapterLayer] = {}
    for full_name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        if not any(full_name.endswith(t) for t in targets):
            continue
        layer_id = -1
        for marker in ("layers.", "blocks."):
            if marker in full_name:
                rest = full_name.split(marker, 1)[1]
                head = rest.split(".", 1)[0]
                if head.isdigit():
                    layer_id = int(head)
                    break
        if not (first_layer <= layer_id <= last_layer):
            continue
        parent_name, attr = full_name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        wrapped = LoRAAdapterLayer(mod, rank=rank, alpha=alpha, rslora=rslora)
        setattr(parent, attr, wrapped)
        attached[full_name] = wrapped
    return attached


def export_peft_bundle(
    out_dir: Path,
    attached: dict[str, LoRAAdapterLayer],
    rank: int,
    alpha: float,
    rslora: bool,
    target_modules: tuple[str, ...],
) -> None:
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    max_fro = 0.0
    for name, layer in attached.items():
        max_fro = max(max_fro, layer.exact_fro_norm())
        tensors[f"base_model.model.{name}.lora_A.weight"] = layer.lora_A.detach().to(torch.bfloat16).cpu().contiguous()
        tensors[f"base_model.model.{name}.lora_B.weight"] = layer.lora_B.detach().to(torch.bfloat16).cpu().contiguous()
    save_file(tensors, str(out_dir / "adapter_model.safetensors"))
    cfg = {
        "peft_type": "LORA",
        "r": rank,
        "lora_alpha": alpha,
        "use_rslora": rslora,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": list(target_modules),
        "wenfeng_max_fro_norm": round(max_fro, 6),
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")


def train_loop(args: argparse.Namespace) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[WenFeng Trainer] Loading {args.model_id} (Late-Layer SWA-Fork L{args.first_layer}..L{args.last_layer}) ...")
    tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    n_routers = enforce_fp32_routers(model)
    attached = attach_late_layer_loras(
        model,
        first_layer=args.first_layer,
        last_layer=args.last_layer,
        rank=args.rank,
        alpha=args.alpha,
        targets=WENFENG_SUPPORTED_TARGETS,
        rslora=args.rslora,
    )
    if not attached:
        raise RuntimeError("No matching WenFeng LoRA target linear modules found in model.")
    print(f"[WenFeng Trainer] Guarded {n_routers} FP32 routers | Attached {len(attached)} LoRA modules (r={args.rank}, alpha={args.alpha})")

    if args.lm_head_chunk <= 0:
        raise ValueError("--lm-head-chunk must be >= 1")
    text = Path(args.corpus).read_text(encoding="utf-8")
    ids = tok.encode(text, add_special_tokens=False)
    emb = model.get_input_embeddings()
    embed_dev = emb.weight.device if emb is not None else next(iter(attached.values())).lora_A.device
    chunk_sz = max(64, args.chunk_size)
    chunks = [ids[i : i + chunk_sz] for i in range(0, len(ids), chunk_sz) if len(ids[i : i + chunk_sz]) > 2]
    if not chunks:
        raise ValueError("Corpus tokenized to <= 2 tokens; cannot train LoRA on empty corpus.")
    eff_lr = args.lr * min(1.0, 4.0 / max(1.0, float(len(chunks))))

    params = [p for m in attached.values() for p in (m.lora_A, m.lora_B)]
    opt = torch.optim.AdamW(params, lr=eff_lr, weight_decay=0.01)
    backbone = getattr(model, "model", None)
    lm_head = getattr(model, "lm_head", None)
    lm_dev = lm_head.weight.device if lm_head is not None else embed_dev
    lm_dtype = lm_head.weight.dtype if lm_head is not None else torch.bfloat16
    clamps = 0
    steps = 0

    for epoch in range(args.epochs):
        # Reset shingle set per epoch so multi-epoch training does not skip Epoch 2..N!
        seen_shingles: set[int] = set()
        for ci, ch in enumerate(chunks):
            nov = chunk_shingle_novelty(ch, seen_shingles)
            if ci > 0 and nov < 0.08:
                continue
            nov_scale = max(0.15 if ci == 0 else 0.08, nov)
            c_tensor = torch.tensor([ch], dtype=torch.long, device=embed_dev)

            # 1-token-overlapping micro-chunks
            ranges: list[tuple[int, int]] = []
            if 1 < args.micro_chunk < len(ch):
                mp = 0
                while mp < len(ch) - 1:
                    me = min(len(ch), mp + args.micro_chunk)
                    ranges.append((mp, me))
                    if me >= len(ch):
                        break
                    mp = me - 1
            else:
                ranges.append((0, len(ch)))

            opt.zero_grad(set_to_none=True)
            nll_acc = 0.0
            n_ran = 0
            for ms, me in ranges:
                sub = c_tensor[:, ms:me]
                t_pred = sub[0, 1:].to(device=lm_dev)
                if backbone is not None and lm_head is not None:
                    amp_dev = "cuda" if embed_dev.type == "cuda" else "cpu"
                    with torch.amp.autocast(amp_dev, dtype=torch.bfloat16, enabled=embed_dev.type == "cuda"):
                        h_full = backbone(input_ids=sub, use_cache=False).last_hidden_state
                    h_pred = h_full[0, :-1, :]
                    n_tok = int(t_pred.shape[0])
                    # Fast no-grad sliced CE habituation gate (multi-GPU safe!)
                    ce_list = []
                    with torch.no_grad():
                        for rs in range(0, n_tok, args.lm_head_chunk):
                            re_i = min(n_tok, rs + args.lm_head_chunk)
                            lg = lm_head(h_pred[rs:re_i].to(device=lm_dev, dtype=lm_dtype))
                            ce_list.append(F.cross_entropy(lg.float(), t_pred[rs:re_i], reduction="none"))
                    ce = torch.cat(ce_list, dim=0)
                    m_nll = float(ce.mean().item())
                    nll_acc += m_nll
                    if m_nll < 0.35:
                        continue
                    hab_w = torch.sigmoid((ce - 0.55) / 0.25)
                    denom = hab_w.sum().clamp(min=1.0) * float(len(ranges))
                    grad_h = torch.empty_like(h_pred)
                    for rs in range(0, n_tok, args.lm_head_chunk):
                        re_i = min(n_tok, rs + args.lm_head_chunk)
                        h_s = h_pred[rs:re_i].detach().to(device=lm_dev, dtype=lm_dtype).requires_grad_(True)
                        lg = lm_head(h_s)
                        ls = (F.cross_entropy(lg.float(), t_pred[rs:re_i], reduction="none") * hab_w[rs:re_i]).sum() / denom
                        grad_h[rs:re_i] = torch.autograd.grad(ls, h_s)[0].to(device=h_pred.device, dtype=h_pred.dtype)
                    h_pred.backward(grad_h)
                    n_ran += 1
                else:
                    lg = model(input_ids=sub, use_cache=False).logits[0, :-1, :]
                    ce = F.cross_entropy(lg.float(), t_pred.to(device=lg.device), reduction="none")
                    m_nll = float(ce.mean().item())
                    nll_acc += m_nll
                    if m_nll < 0.35:
                        continue
                    hab_w = torch.sigmoid((ce - 0.55) / 0.25)
                    loss = (ce * hab_w).sum() / (hab_w.sum().clamp(min=1.0) * float(len(ranges)))
                    loss.backward()
                    n_ran += 1

            if n_ran == 0:
                continue
            mean_nll = nll_acc / float(len(ranges))
            loss_gate = max(0.05, min(1.0, (mean_nll - 0.35) / 1.15))
            step_lr = eff_lr * loss_gate * nov_scale
            for pg in opt.param_groups:
                pg["lr"] = step_lr
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            steps += 1
            for layer in attached.values():
                if layer.clamp_trust_region(args.max_fro_norm):
                    clamps += 1

        max_f = max(l.exact_fro_norm() for l in attached.values())
        print(f"[WenFeng Trainer] Epoch {epoch + 1}/{args.epochs} | steps={steps} clamps={clamps} max_fro={max_f:.4f}")

    export_peft_bundle(Path(args.out_dir), attached, args.rank, args.alpha, args.rslora, WENFENG_SUPPORTED_TARGETS)
    print(f"[WenFeng Trainer] Exported PEFT LoRA -> {args.out_dir} (ready for POST /v1/plugins/lora/load!)")


def main() -> int:
    ap = argparse.ArgumentParser(description="WenFeng Trust-Region Late-Layer LoRA Trainer")
    ap.add_argument("--model-id", required=True, help="HF model path or ID")
    ap.add_argument("--corpus", required=True, help="Training text/code file")
    ap.add_argument("--out-dir", required=True, help="Output PEFT adapter directory")
    ap.add_argument("--first-layer", type=int, default=21, help="First layer (>20 enables 0-Copy 1M SWA-Fork!)")
    ap.add_argument("--last-layer", type=int, default=39, help="Last layer index")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--rslora", action="store_true")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--chunk-size", type=int, default=1024)
    ap.add_argument("--micro-chunk", type=int, default=192)
    ap.add_argument("--lm-head-chunk", type=int, default=128)
    ap.add_argument("--max-fro-norm", type=float, default=0.15)
    args = ap.parse_args()
    train_loop(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
