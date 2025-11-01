# !/bin/bash

set -e

# For steering
# get M3 embeddings
# CUDA_VISIBLE_DEVICES=0 python -m composerito.utils.get_m3_embeddings \
#   --run_dir /deepfreeze/xunyijiang/projects/composerito/results1026/combo_steering_notagen/notagen_combo \
#   --device cuda
  
# # convert abc2midi
# python -m composerito.utils.abc2midi   \
#     --run_dir /deepfreeze/xunyijiang/projects/composerito/results1026/combo_steering_notagen/notagen_combo   \
#     --sample_rate 22050 \
#     --bitrate 128k   \
#     --soundfont ~/soundfonts/FluidR3_GM.sf2   \
#     --export_xml > logs/abc2midi.log 2>&1

# # get clap embedding
# CUDA_VISIBLE_DEVICES=0 python -m composerito.utils.get_clap_embeddings  \
#  --root_dir /deepfreeze/xunyijiang/projects/composerito/results1026/combo_steering_notagen/notagen_combo \
#  --device auto \
#  --batch_size 32 \
#  --clap_ckpt /deepfreeze/xunyijiang/models/laion_clap/630k-audioset-fusion-best.pt \
#  --fusion
 
 # m3 
python -m composerito.utils.one_vs_all_eval_notagen \
  --run_dir /deepfreeze/xunyijiang/projects/composerito/results1026/combo_steering_notagen/notagen_combo \
  --target_instrument Keyboard \
  --target_coefficients 0.100 0.300 0.500 0.800 \
  --baseline_dict /deepfreeze/xunyijiang/projects/composerito/results1019/baseline_embeddings/notagen_baselines_m3_1028.pth \
  --auto-discover-steers \
  --out /deepfreeze/xunyijiang/projects/composerito/results1026/combo_steering_notagen/notagen_combo/analysis_sim/clamp
 
# CLAP
python -m composerito.utils.one_vs_all_eval_notagen \
    --run_dir /deepfreeze/xunyijiang/projects/composerito/results1026/combo_steering_notagen/notagen_combo \
    --target_instrument Keyboard \
    --target_coefficients 0.100 0.300 0.500 0.800 \
    --baseline_dict /deepfreeze/xunyijiang/projects/composerito/results1019/baseline_embeddings/notagen_baselines_clap_1028.pth \
    --auto-discover-steers \
    --clap \
    --out /deepfreeze/xunyijiang/projects/composerito/results1026/combo_steering_notagen/notagen_combo/analysis_sim/clap
