#!/usr/bin/env bash
set -e

PROJECT_DIR="/inspire/qb-ilm2/project/embodied-multimodality/public/zhaoguojie/flowmatching_tts_exp/F5-TTS-main"


cd "$PROJECT_DIR"
accelerate launch src/f5_tts/train/train.py --config-name F5TTS_v1_Base.yaml
