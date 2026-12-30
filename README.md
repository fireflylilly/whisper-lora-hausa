# Whisper small LoRA on Hausa (FLEURS ha_ng)

## Zero-shot baseline
- Model: openai/whisper-small, fp16, greedy, language="hausa"
- Data: FLEURS ha_ng test split, 621 utterances
- WER: 99.5% raw, 96.9% normalized
- CER: 38.9% normalized
- Hardware: 1x A40 on RunPod, about 35 min, under $1
- Notes: output is phonetically close but mis-segments words; datasets 4 needs refs/convert/parquet; torchcodec 0.7 pairs with torch 2.8

## Fine-tuning with LoRA

LoRA on q_proj and v_proj (r=32, alpha=64), 3 epochs, batch 16, lr 1e-3, on FLEURS Hausa (ha_ng). Validation loss fell from 0.87 to 0.74.

| Model | WER (raw) | WER (normalized) | CER |
|---|---|---|---|
| Whisper baseline | 99.5% | 96.9% | 38.9% |
| Whisper + LoRA | 38.6% | 37.9% | 13.4% |

Test set: 621 utterances. Per-utterance results are in lora_ha_ng.csv.

## Multi-GPU training

The same run with torchrun and DDP on 2x H100 SXM (train.py, run-2gpu.log):

| Setup | Time | Eval loss |
|---|---|---|
| 1 GPU | 375 s | 0.746 |
| 2 GPUs | 250 s | 0.746 |

That's about 1.5x end to end and about 1.7x on the training steps alone. Evaluation didn't speed up.