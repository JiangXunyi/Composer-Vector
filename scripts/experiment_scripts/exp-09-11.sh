#!/bin/bash

CUDA_VISIBLE_DEVICES=3 python -m composerito.steer.steering_notagen_text \
--strengths 0.2 \
--prompts-path /home/xunyijiang/projects/music/Continues/composerito/utils/prompts/prompts_chopin.txt \
--steering-composer Mozart \
--use-mean \
--embedding-path /deepfreeze/xunyijiang/projects/composerito/embedding_composer/text_embeddings/text_notagen_12_composer.pth \
--abc-protected \
--layer 0

CUDA_VISIBLE_DEVICES=3 python -m composerito.steer.steering_notagen_text \
--strengths 0.2 \
--prompts-path /home/xunyijiang/projects/music/Continues/composerito/utils/prompts/prompts_chopin.txt \
--steering-composer Mozart \
--use-mean \
--embedding-path /deepfreeze/xunyijiang/projects/composerito/embedding_composer/text_embeddings/text_notagen_12_composer.pth \
--abc-protected \
--layer 4

CUDA_VISIBLE_DEVICES=3 python -m composerito.steer.steering_notagen_text \
--strengths 0.2 \
--prompts-path /home/xunyijiang/projects/music/Continues/composerito/utils/prompts/prompts_chopin.txt \
--steering-composer Mozart \
--use-mean \
--embedding-path /deepfreeze/xunyijiang/projects/composerito/embedding_composer/text_embeddings/text_notagen_12_composer.pth \
--abc-protected \
--layer 9

CUDA_VISIBLE_DEVICES=3 python -m composerito.steer.steering_notagen_text \
--strengths 0.2 \
--prompts-path /home/xunyijiang/projects/music/Continues/composerito/utils/prompts/prompts_chopin.txt \
--steering-composer Mozart \
--use-mean \
--embedding-path /deepfreeze/xunyijiang/projects/composerito/embedding_composer/text_embeddings/text_notagen_12_composer.pth \
--abc-protected \
--layer 14

CUDA_VISIBLE_DEVICES=3 python -m composerito.steer.steering_notagen_text \
--strengths 0.2 \
--prompts-path /home/xunyijiang/projects/music/Continues/composerito/utils/prompts/prompts_chopin.txt \
--steering-composer Mozart \
--use-mean \
--embedding-path /deepfreeze/xunyijiang/projects/composerito/embedding_composer/text_embeddings/text_notagen_12_composer.pth \
--abc-protected \
--layer 19