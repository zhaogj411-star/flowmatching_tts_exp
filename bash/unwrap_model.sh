#!/usr/bin/env bash
python -m scripts.unwrap experiment=moss_audio_tokenizer_flow \
 experiment_ckpt_path=/inspire/qb-ilm2/project/embodied-multimodality/public/zhaoguojie/Mossland/logs/moss_audio_tokenizer_flow/runs/2026-05-13_09-34-01/checkpoints/last.ckpt/checkpoint/mp_rank_00_model_states.pt \
 output_path=./ckpt/moss_audio_tokenizer_flow_0513 \
 deepspeed=true \
 export_ema=true
# resume_from_ckpt=/home/gjzhao/workspace2024/heartstrings-version4/logs/vae_113/runs/2024-09-24_13-16-53/checkpoints/last.ckpt
