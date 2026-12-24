# Whisper small LoRA on Hausa (FLEURS ha_ng)

## Session 1: zero-shot baseline (Dec 23, 2026)
- Model: openai/whisper-small, fp16, greedy, language="hausa"
- Data: FLEURS ha_ng test split, 621 utterances
- WER: 99.5% raw, 96.9% normalized
- CER: 38.9% normalized
- Hardware: 1x A40 on RunPod, about 35 min, under $1
- Notes: output is phonetically close but mis-segments words; datasets 4 needs refs/convert/parquet; torchcodec 0.7 pairs with torch 2.8

## Session 2: adaption with LoRA
 - LoRA r=32 on q and v, 3 epochs, about 10 minutes on an A40, 37.9% WER and 13.4% CER normalized.
