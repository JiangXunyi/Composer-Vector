# !/bin/bash

set -e

# For steering
# get M3 embeddings
CUDA_VISIBLE_DEVICES=0 python -m composervector.utils.get_m3_embeddings_chatmusician \
  --run_dir your_results_dir \
  --device cuda
  
# convert abc2midi
python -m composervector.utils.abc2midi   \
    --run_dir your_results_dir   \
    --sample_rate 22050 \
    --bitrate 128k   \
    --soundfont ~/soundfonts/FluidR3_GM.sf2   \
    --export_xml > logs/abc2midi_one_chat.log 2>&1

# get clap embedding
CUDA_VISIBLE_DEVICES=0 python -m composervector.utils.get_clap_embeddings  \
 --root_dir your_results_dir \
 --device auto \
 --batch_size 32 \
 --clap_ckpt laion_clap/630k-audioset-fusion-best.pt \
 --fusion

 # For ChatMusician M3 embeddings
python -m composervector.utils.one_vs_all_eval_chatmusician \
  --run_dir your_results_dir \
  --target_composers Bach Beethoven Chopin Debussy Haydn Liszt Mozart Rachmaninoff Ravel Schubert Schumann \
  --target_alphas 0.0 0.05 0.1 0.15 0.2 0.25 0.3 0.35 0.4 0.45 0.5 0.55 0.6 0.65 0.7 0.75 0.8 0.9 1.0 \
  --baseline_dict your_baseline_dict_path/chatmusician_baselines_m3.pth \
  --out your_output_path/analysis_sim/clamp

# For ChatMusician CLAP embeddings
python -m composervector.utils.one_vs_all_eval_chatmusician \
  --run_dir your_results_dir \
  --target_composers Bach Beethoven Chopin Debussy Haydn Liszt Mozart Rachmaninoff Ravel Schubert Schumann \
  --target_alphas 0.0 0.05 0.1 0.15 0.2 0.25 0.3 0.35 0.4 0.45 0.5 0.55 0.6 0.65 0.7 0.75 0.8 0.9 1.0 \
  --clap \
  --baseline_dict your_baseline_dict_path/chatmusician_baselines_clap.pth \
  --out your_output_path/analysis_sim/clap
