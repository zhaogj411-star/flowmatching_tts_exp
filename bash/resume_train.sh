EXPERIMENT=f5_tts_umt5_base_dac_cachedata NUM_PROCESSES=8 bash/bash/start_train.sh \
  resume_from_ckpt=/inspire/qb-ilm2/project/embodied-multimodality/public/zhaoguojie/flowmatching_tts_exp/logs/f5_tts_umt5_base_dac_cachedata/accelerate_runs/2026-05-18_10-29-40/checkpoints/update_1000.pt \
  hydra.run.dir=/inspire/qb-ilm2/project/embodied-multimodality/public/zhaoguojie/flowmatching_tts_exp/logs/f5_tts_umt5_base_dac_cachedata/accelerate_runs/2026-05-18_10-29-40
