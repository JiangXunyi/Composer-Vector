# !/bin/bash

set -e

# For steering
# get M3 embeddings
# CUDA_VISIBLE_DEVICES=0 python -m composerito.utils.get_m3_embeddings_chatmusician \
#   --run_dir /deepfreeze/xunyijiang/projects/composerito/results1019/all_runs_chatmusician/2025-10-25_14-31-08 \
#   --device cuda
  
# # convert abc2midi
# python -m composerito.utils.abc2midi   \
#     --run_dir /deepfreeze/xunyijiang/projects/composerito/results1019/all_runs_chatmusician/2025-10-25_14-31-08   \
#     --sample_rate 22050 \
#     --bitrate 128k   \
#     --soundfont ~/soundfonts/FluidR3_GM.sf2   \
#     --export_xml > logs/abc2midi_one_chat.log 2>&1

# # get clap embedding
# CUDA_VISIBLE_DEVICES=0 python -m composerito.utils.get_clap_embeddings  \
#  --root_dir /deepfreeze/xunyijiang/projects/composerito/results1019/all_runs_chatmusician/2025-10-25_14-31-08 \
#  --device auto \
#  --batch_size 32 \
#  --clap_ckpt /deepfreeze/xunyijiang/models/laion_clap/630k-audioset-fusion-best.pt \
#  --fusion

 # For ChatMusician M3 embeddings
python -m composerito.utils.one_vs_all_eval_chatmusician \
  --run_dir /deepfreeze/xunyijiang/projects/composerito/results1019/all_runs_chatmusician/2025-10-25_14-31-08 \
  --target_composers Bach Beethoven Chopin Debussy Haydn Liszt Mozart Rachmaninoff Ravel Schubert Schumann \
  --target_alphas 0.100 0.300 0.500 0.800 \
  --baseline_dict /deepfreeze/xunyijiang/projects/composerito/results/baseline_embeddings/chatmusician_baselines_m3.pth \
  --out /deepfreeze/xunyijiang/projects/composerito/results1019/all_runs_chatmusician/analysis_sim/clamp

# For ChatMusician CLAP embeddings
python -m composerito.utils.one_vs_all_eval_chatmusician \
  --run_dir /deepfreeze/xunyijiang/projects/composerito/results1019/all_runs_chatmusician/2025-10-25_14-31-08 \
  --target_composers Bach Beethoven Chopin Debussy Haydn Liszt Mozart Rachmaninoff Ravel Schubert Schumann \
  --target_alphas 0.100 0.300 0.500 0.800 \
  --clap \
  --baseline_dict /deepfreeze/xunyijiang/projects/composerito/results/baseline_embeddings/chatmusician_baselines_clap.pth \
  --out /deepfreeze/xunyijiang/projects/composerito/results1019/all_runs_chatmusician/analysis_sim/clap
