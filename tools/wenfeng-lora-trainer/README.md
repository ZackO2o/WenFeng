# WenFeng Late-Layer SWA-Fork LoRA Trainer

Standalone, decoupled PyTorch training script (`train_late_lora.py`) for training **zero-degradation Late-Layer PEFT LoRAs (`L21–L39`)** compatible with WenFeng's **1M 0-Copy Late-Layer SWA-Fork** hot-plug API (`POST /v1/plugins/lora/load`).

## Built-In Anti-Collapse Safeguards
1. **Mandatory FP32 MoE Router Guard**: pins all `gate`/`router` projections to FP32 and disables mixed-precision autocast on router forward calls.
2. **Exact `O(r^2 (d_in + d_out))` Gram-Trace Trust-Region Clamp**: keeps `||scale * (B @ A)||_F <= 0.15` symmetrically on both `A` and `B` without materializing dense `[d_out, d_in]` matrices.
3. **8-Token Shingle Habituation + Direct AdamW `step_lr` Modulation**: skips repetitive/low-NLL chunks and directly scales `param_group["lr"]` to prevent boilerplate parroting.
4. **Micro-Sliced `lm_head` Backward (`--lm-head-chunk 128`) + 1-Token Overlapping Micro-Chunks (`--micro-chunk 192`)**: prevents `[T, 129280]` FP32 logit VRAM spikes so training fits comfortably inside a single GB10 (128 GiB UMA) or 24–48 GB GPU.

## Quickstart

```bash
python3 tools/wenfeng-lora-trainer/train_late_lora.py \
  --model-id /path/to/DeepSeek-V4.1-Flash-1214 \
  --corpus ./my_domain_corpus.txt \
  --out-dir ./my_late_lora \
  --first-layer 21 --last-layer 39 --rank 16 --alpha 32 --max-fro-norm 0.15

# Hot-load into live WenFeng cluster with exact Gram-trace audit (zero restart!):
curl -s http://127.0.0.1:8199/v1/plugins/lora/load \
  -H 'Content-Type: application/json' \
  -d '{"name":"my-domain","path":"/path/to/my_late_lora"}'
```
