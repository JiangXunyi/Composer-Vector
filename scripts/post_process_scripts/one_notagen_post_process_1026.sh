# !/bin/bash

set -e

# For Baselines
# get M3 embeddings
CUDA_VISIBLE_DEVICES=0 python -m composervector.utils.get_m3_embeddings \
  --run_dir your_results_dir \
  --device cuda

# convert abc2midi
python -m composervector.utils.abc2midi   \
--run_dir your_results_dir   \
--sample_rate 22050 \
--bitrate 128k   \
--soundfont ~/soundfonts/FluidR3_GM.sf2   \
--export_xml > logs/abc2midi.log 2>&1

# get clap embedding
CUDA_VISIBLE_DEVICES=0 python -m composervector.utils.get_clap_embeddings  \
 --root_dir your_results_dir \
 --device auto \
 --batch_size 32 \
 --clap_ckpt your_clap_checkpoint_path \
 --fusion

# Extract M3 baselines for specific instruments
CUDA_VISIBLE_DEVICES=0 python -m composervector.utils.extract_baselines_notagen \
  --run_dir your_results_dir \
  --output your_output_path \
  --instruments Keyboard \
  --strategy any

# Extract CLAP baselines for all instruments
CUDA_VISIBLE_DEVICES=0 python -m composervector.utils.extract_baselines_notagen \
  --run_dir your_results_dir \
  --output your_output_path \
  --clap \
  --strategy any
  

# For steering
# get M3 embeddings
CUDA_VISIBLE_DEVICES=0 python -m composervector.utils.get_m3_embeddings \
  --run_dir your_results_dir \
  --device cuda
  
# convert abc2midi
python -m composervector.utils.abc2midi   \
    --run_dir your_results_dir   \
    --sample_rate 22050 \
    --bitrate 128k   \
    --soundfont ~/soundfonts/FluidR3_GM.sf2   \
    --export_xml > logs/abc2midi.log 2>&1

# get clap embedding
CUDA_VISIBLE_DEVICES=0 python -m composervector.utils.get_clap_embeddings  \
 --root_dir your_results_dir \
 --device auto \
 --batch_size 32 \
 --clap_ckpt your_clap_checkpoint_path \
 --fusion
 
 # m3 
python -m composervector.utils.one_vs_all_eval_notagen \
  --run_dir your_results_dir \
  --target_instrument Keyboard \
  --target_coefficients 0.100 0.300 0.500 0.800 \
  --baseline_dict your_output_path/notagen_baselines_m3.pth \
  --auto-discover-steers \
  --out your_output_path/analysis_sim/clamp
 
# CLAP
python -m composervector.utils.one_vs_all_eval_notagen \
    --run_dir your_results_dir \
    --target_instrument Keyboard \
    --target_coefficients 0.100 0.300 0.500 0.800 \
    --baseline_dict your_output_path/notagen_baselines_clap.pth \
    --auto-discover-steers \
    --clap \
    --out your_output_path/analysis_sim/clap