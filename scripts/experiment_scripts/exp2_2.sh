#!/bin/bash

# exp2: prompt Bach, Chopin, Beethoven, steer by Mozart
CUDA_VISIBLE_DEVICES=3 python -m composerito.steer.steer_combo \
--prompts-path /home/xunyijiang/projects/music/Continues/composerito/utils/prompts/prompts_exp2_beethoven.txt \
--steering-combos Beethoven:-0.2+Mozart:0.2 \
--strengths 0.0 0.2 0.5 0.8 \
--use-text-embedding \
--embedding-path /deepfreeze/xunyijiang/projects/composerito/embedding_composer/text_embeddings/text_notagen_exp1.pth \
--abc-protected \
--output-root /deepfreeze/xunyijiang/projects/composerito/results/steering_experiment/2025-09-04/exp2/beethoven

CUDA_VISIBLE_DEVICES=3 python -m composerito.steer.steer_combo \
--prompts-path /home/xunyijiang/projects/music/Continues/composerito/utils/prompts/prompts_exp2_beethoven.txt \
--steering-combos Beethoven:-0.2+Mozart:1.0 \
--strengths 0.0 0.2 0.5 0.8 \
--use-text-embedding \
--embedding-path /deepfreeze/xunyijiang/projects/composerito/embedding_composer/text_embeddings/text_notagen_exp1.pth \
--abc-protected \
--output-root /deepfreeze/xunyijiang/projects/composerito/results/steering_experiment/2025-09-04/exp2/beethoven

CUDA_VISIBLE_DEVICES=3 python -m composerito.steer.steer_combo \
--prompts-path /home/xunyijiang/projects/music/Continues/composerito/utils/prompts/prompts_exp2_beethoven.txt \
--steering-combos Beethoven:-0.5+Mozart:0.5 \
--strengths 0.0 0.2 0.5 0.8 \
--use-text-embedding \
--embedding-path /deepfreeze/xunyijiang/projects/composerito/embedding_composer/text_embeddings/text_notagen_exp1.pth \
--abc-protected \
--output-root /deepfreeze/xunyijiang/projects/composerito/results/steering_experiment/2025-09-04/exp2/beethoven

CUDA_VISIBLE_DEVICES=3 python -m composerito.steer.steer_combo \
--prompts-path /home/xunyijiang/projects/music/Continues/composerito/utils/prompts/prompts_exp2_beethoven.txt \
--steering-combos Beethoven:-0.5+Mozart:1.0 \
--strengths 0.0 0.2 0.5 0.8 \
--use-text-embedding \
--embedding-path /deepfreeze/xunyijiang/projects/composerito/embedding_composer/text_embeddings/text_notagen_exp1.pth \
--abc-protected \
--output-root /deepfreeze/xunyijiang/projects/composerito/results/steering_experiment/2025-09-04/exp2/beethoven


CUDA_VISIBLE_DEVICES=3 python -m composerito.steer.steer_combo \
--prompts-path /home/xunyijiang/projects/music/Continues/composerito/utils/prompts/prompts_exp2_beethoven.txt \
--steering-combos Beethoven:-0.8+Mozart:0.8 \
--strengths 0.0 0.2 0.5 0.8 \
--use-text-embedding \
--embedding-path /deepfreeze/xunyijiang/projects/composerito/embedding_composer/text_embeddings/text_notagen_exp1.pth \
--abc-protected \
--output-root /deepfreeze/xunyijiang/projects/composerito/results/steering_experiment/2025-09-04/exp2/beethoven

CUDA_VISIBLE_DEVICES=3 python -m composerito.steer.steer_combo \
--prompts-path /home/xunyijiang/projects/music/Continues/composerito/utils/prompts/prompts_exp2_beethoven.txt \
--steering-combos Beethoven:-0.8+Mozart:1.0 \
--strengths 0.0 0.2 0.5 0.8 \
--use-text-embedding \
--embedding-path /deepfreeze/xunyijiang/projects/composerito/embedding_composer/text_embeddings/text_notagen_exp1.pth \
--abc-protected \
--output-root /deepfreeze/xunyijiang/projects/composerito/results/steering_experiment/2025-09-04/exp2/beethoven