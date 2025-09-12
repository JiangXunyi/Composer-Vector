#!/bin/bash

# exp4
CUDA_VISIBLE_DEVICES=3 python -m composerito.steer.steer_combo \
--prompts-path /home/xunyijiang/projects/music/Continues/composerito/utils/prompts/prompts_empty.txt \
--steering-combos Bach:0.5+Mozart:0.5 \
--strengths 0.0 \
--use-text-embedding \
--embedding-path /deepfreeze/xunyijiang/projects/composerito/embedding_composer/text_embeddings/text_notagen_exp1.pth \
--abc-protected \
--output-root /deepfreeze/xunyijiang/projects/composerito/results/steering_experiment/2025-09-04/exp4/empty

CUDA_VISIBLE_DEVICES=3 python -m composerito.steer.steer_combo \
--prompts-path /home/xunyijiang/projects/music/Continues/composerito/utils/prompts/prompts_exp2_bach.txt \
--steering-combos Mozart \
--strengths 0.5 \
--use-text-embedding \
--embedding-path /deepfreeze/xunyijiang/projects/composerito/embedding_composer/text_embeddings/text_notagen_exp1.pth \
--abc-protected \
--output-root /deepfreeze/xunyijiang/projects/composerito/results/steering_experiment/2025-09-04/exp4/empty

