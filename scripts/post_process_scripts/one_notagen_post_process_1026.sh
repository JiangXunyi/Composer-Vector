# !/bin/bash

set -e

# For Baselines
# get M3 embeddings
# CUDA_VISIBLE_DEVICES=0 python -m composerito.utils.get_m3_embeddings \
#   --run_dir /deepfreeze/xunyijiang/projects/composerito/results1019/notagen_baseline \
#   --device cuda

# # convert abc2midi
# python -m composerito.utils.abc2midi   \
# --run_dir /deepfreeze/xunyijiang/projects/composerito/results1019/notagen_baseline   \
# --sample_rate 22050 \
# --bitrate 128k   \
# --soundfont ~/soundfonts/FluidR3_GM.sf2   \
# --export_xml > logs/abc2midi.log 2>&1

# # get clap embedding
# CUDA_VISIBLE_DEVICES=0 python -m composerito.utils.get_clap_embeddings  \
#  --root_dir /deepfreeze/xunyijiang/projects/composerito/results1019/notagen_baseline \
#  --device auto \
#  --batch_size 32 \
#  --clap_ckpt /deepfreeze/xunyijiang/models/laion_clap/630k-audioset-fusion-best.pt \
#  --fusion

# # Extract M3 baselines for specific instruments
# CUDA_VISIBLE_DEVICES=0 python -m composerito.utils.extract_baselines_notagen \
#   --run_dir /deepfreeze/xunyijiang/projects/composerito/results1019/notagen_baseline \
#   --output /deepfreeze/xunyijiang/projects/composerito/results1019/baseline_embeddings/notagen_baselines_m3_1028.pth \
#   --instruments Keyboard \
#   --strategy any

# # Extract CLAP baselines for all instruments
# CUDA_VISIBLE_DEVICES=0 python -m composerito.utils.extract_baselines_notagen \
#   --run_dir /deepfreeze/xunyijiang/projects/composerito/results1019/notagen_baseline \
#   --output /deepfreeze/xunyijiang/projects/composerito/results1019/baseline_embeddings/notagen_baselines_clap_1028.pth \
#   --clap \
#   --strategy any
  

# For steering
# get M3 embeddings
CUDA_VISIBLE_DEVICES=0 python -m composerito.utils.get_m3_embeddings \
  --run_dir /deepfreeze/xunyijiang/projects/composerito/results1019/all_runs_notagen/notagen_one \
  --device cuda
  
# convert abc2midi
python -m composerito.utils.abc2midi   \
    --run_dir /deepfreeze/xunyijiang/projects/composerito/results1019/all_runs_notagen/notagen_one   \
    --sample_rate 22050 \
    --bitrate 128k   \
    --soundfont ~/soundfonts/FluidR3_GM.sf2   \
    --export_xml > logs/abc2midi.log 2>&1

# get clap embedding
CUDA_VISIBLE_DEVICES=0 python -m composerito.utils.get_clap_embeddings  \
 --root_dir /deepfreeze/xunyijiang/projects/composerito/results1019/all_runs_notagen/notagen_one \
 --device auto \
 --batch_size 32 \
 --clap_ckpt /deepfreeze/xunyijiang/models/laion_clap/630k-audioset-fusion-best.pt \
 --fusion
 
 # m3 
python -m composerito.utils.one_vs_all_eval_notagen \
  --run_dir /deepfreeze/xunyijiang/projects/composerito/results1019/all_runs_notagen/notagen_one \
  --target_instrument Keyboard \
  --target_coefficients 0.100 0.300 0.500 0.800 \
  --baseline_dict /deepfreeze/xunyijiang/projects/composerito/results1019/baseline_embeddings/notagen_baselines_m3_1028.pth \
  --auto-discover-steers \
  --out /deepfreeze/xunyijiang/projects/composerito/results1019/all_runs_notagen/analysis_sim/clamp
 
# CLAP
python -m composerito.utils.one_vs_all_eval_notagen \
    --run_dir /deepfreeze/xunyijiang/projects/composerito/results1019/all_runs_notagen/notagen_one \
    --target_instrument Keyboard \
    --target_coefficients 0.100 0.300 0.500 0.800 \
    --baseline_dict /deepfreeze/xunyijiang/projects/composerito/results1019/baseline_embeddings/notagen_baselines_clap_1028.pth \
    --auto-discover-steers \
    --clap \
    --out /deepfreeze/xunyijiang/projects/composerito/results1019/all_runs_notagen/analysis_sim/clap
