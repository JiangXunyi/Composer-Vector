#!/bin/bash

# exp1: prompt Bach, Chopin, Beethoven, steer by Mozart
CUDA_VISIBLE_DEVICES=3 python -m composerito.steer.steering_notagen_text \
--strengths 0.0 0.2 0.5 0.8 \
--prompts-path /home/xunyijiang/projects/music/Continues/composerito/utils/prompts/prompts_exp1.txt \
--steering-composer Mozart \
--use-text-embedding \
--use-mean \
--embedding-path /deepfreeze/xunyijiang/projects/composerito/embedding_composer/text_embeddings/text_notagen_exp1.pth \
--abc-protected \
--layer 16

CUDA_VISIBLE_DEVICES=3 python -m composerito.steer.steering_notagen_text \
--strengths 0.0 0.2 0.5 0.8 \
--prompts-path /home/xunyijiang/projects/music/Continues/composerito/utils/prompts/prompts_exp1.txt \
--steering-composer Mozart \
--use-text-embedding \
--use-mean \
--embedding-path /deepfreeze/xunyijiang/projects/composerito/embedding_composer/text_embeddings/text_de_mean_embeddings_exp1.pth \
--abc-protected \
--layer 16