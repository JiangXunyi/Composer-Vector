#!/usr/bin/env python3
"""
Extract CLaMP3 embeddings from ABC files in a run directory.
Save embeddings as .pth files with structured naming.

Usage:
    python get_c2_embeddings_abc.py --run_dir /path/to/run_timestamp/

"""

import os
import glob
import argparse
import torch
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any, List
from tqdm import tqdm
import json

# M3 model imports
from composervector.models.M3Config import *
from composervector.models.M3 import *
from transformers import BertConfig, GPT2Config, AutoTokenizer


def load_model(device: Optional[torch.device] = None, model_path: str = M3_WEIGHTS_PATH):
    """Load CLaMP3 model and tokenizer/patchilizer"""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load tokenizer and patchilizer
    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL_NAME)
    patchilizer = M3Patchilizer()  # Adjust based on your actual patchilizer class
    
    audio_config = BertConfig(
        vocab_size=1,
        hidden_size=AUDIO_HIDDEN_SIZE,
        num_hidden_layers=AUDIO_NUM_LAYERS,
        num_attention_heads=AUDIO_HIDDEN_SIZE // 64,
        intermediate_size=AUDIO_HIDDEN_SIZE * 4,
        max_position_embeddings=MAX_AUDIO_LENGTH,
    )
    symbolic_config = BertConfig(
        vocab_size=1,
        hidden_size=M3_HIDDEN_SIZE,
        num_hidden_layers=PATCH_NUM_LAYERS,
        num_attention_heads=M3_HIDDEN_SIZE // 64,
        intermediate_size=M3_HIDDEN_SIZE * 4,
        max_position_embeddings=PATCH_LENGTH,
    )
    model = CLaMP3Model(
        audio_config=audio_config,
        symbolic_config=symbolic_config,
        text_model_name=TEXT_MODEL_NAME,
        hidden_size=CLAMP3_HIDDEN_SIZE,
        load_m3=True,
    ).to(device).eval()
    
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Load weights
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model weights not found at {model_path}")

    checkpoint = torch.load(model_path, map_location='cpu')
    print(f"Loaded weights from {model_path}")
    if isinstance(checkpoint, dict) and 'model' in checkpoint:
        state_dict = checkpoint['model']
        print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', '?')}")
    else:
        state_dict = checkpoint
    
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    return model, tokenizer, patchilizer, device


@torch.no_grad()
def extract_feature(model, tokenizer, patchilizer, filename, device, get_global=True):
    """Extract features from ABC files using the CLaMP3 approach"""
    
    # Read file content
    if not filename.endswith(".npy"):
        with open(filename, "r", encoding="utf-8") as f:
            item = f.read()

    # Process based on file type
    if filename.endswith(".txt"):
        item = list(set(item.split("\n")))
        item = "\n".join(item)
        item = item.split("\n")
        item = [c for c in item if len(c) > 0]
        item = tokenizer.sep_token.join(item)
        input_data = tokenizer(item, return_tensors="pt")
        input_data = input_data['input_ids'].squeeze(0)
        max_input_length = MAX_TEXT_LENGTH
    elif filename.endswith(".abc") or filename.endswith(".mtf"):
        input_data = patchilizer.encode(item, add_special_patches=True)
        input_data = torch.tensor(input_data)
        max_input_length = PATCH_LENGTH
    elif filename.endswith(".npy"):
        input_data = np.load(filename)
        input_data = torch.tensor(input_data)
        input_data = input_data.reshape(-1, input_data.size(-1))
        zero_vec = torch.zeros((1, input_data.size(-1)))
        input_data = torch.cat((zero_vec, input_data, zero_vec), 0)
        max_input_length = MAX_AUDIO_LENGTH
    else:
        raise ValueError(f"Unsupported file type: {filename}, only support .txt, .abc, .mtf, .npy files")

    # Segment the input data
    segment_list = []
    for i in range(0, len(input_data), max_input_length):
        segment_list.append(input_data[i:i+max_input_length])
    
    # Handle the last segment
    if len(input_data) > max_input_length:
        segment_list[-1] = input_data[-max_input_length:]

    last_hidden_states_list = []

    for input_segment in segment_list:
        input_masks = torch.tensor([1]*input_segment.size(0))
        
        # Add padding based on file type
        if filename.endswith(".txt"):
            pad_indices = torch.ones(MAX_TEXT_LENGTH - input_segment.size(0)).long() * tokenizer.pad_token_id
        elif filename.endswith(".abc") or filename.endswith(".mtf"):
            pad_indices = torch.ones((PATCH_LENGTH - input_segment.size(0), PATCH_SIZE)).long() * patchilizer.pad_token_id
        else:  # .npy files
            pad_indices = torch.ones((MAX_AUDIO_LENGTH - input_segment.size(0), AUDIO_HIDDEN_SIZE)).float() * 0.
        
        input_masks = torch.cat((input_masks, torch.zeros(max_input_length - input_segment.size(0))), 0)
        input_segment = torch.cat((input_segment, pad_indices), 0)

        # Get features based on file type
        if filename.endswith(".txt"):
            last_hidden_states = model.get_text_features(
                text_inputs=input_segment.unsqueeze(0).to(device),
                text_masks=input_masks.unsqueeze(0).to(device),
                get_global=get_global
            )
        elif filename.endswith(".abc") or filename.endswith(".mtf"):
            last_hidden_states = model.get_symbolic_features(
                symbolic_inputs=input_segment.unsqueeze(0).to(device),
                symbolic_masks=input_masks.unsqueeze(0).to(device),
                get_global=get_global
            )
        else:  # .npy files
            last_hidden_states = model.get_audio_features(
                audio_inputs=input_segment.unsqueeze(0).to(device),
                audio_masks=input_masks.unsqueeze(0).to(device),
                get_global=get_global
            )
        
        if not get_global:
            last_hidden_states = last_hidden_states[:, :input_masks.sum().long().item(), :]
        last_hidden_states_list.append(last_hidden_states)

    # Aggregate features
    if not get_global:
        last_hidden_states_list = [last_hidden_states[0] for last_hidden_states in last_hidden_states_list]
        if len(segment_list) > 1:
            last_hidden_states_list[-1] = last_hidden_states_list[-1][-(len(input_data) % max_input_length):]
        last_hidden_states_list = torch.concat(last_hidden_states_list, 0)
    else:
        full_chunk_cnt = len(input_data) // max_input_length
        remain_chunk_len = len(input_data) % max_input_length
        if remain_chunk_len == 0:
            feature_weights = torch.tensor([max_input_length] * full_chunk_cnt, device=device).view(-1, 1)
        else:
            feature_weights = torch.tensor([max_input_length] * full_chunk_cnt + [remain_chunk_len], device=device).view(-1, 1)
        
        last_hidden_states_list = torch.concat(last_hidden_states_list, 0)
        last_hidden_states_list = last_hidden_states_list * feature_weights
        last_hidden_states_list = last_hidden_states_list.sum(dim=0) / feature_weights.sum()

    return last_hidden_states_list

def find_abc_files(run_dir: str, use_c2=True) -> list:
    """Find all ABC files in the run directory with structured paths"""
    # Try multiple patterns to find ABC files
    patterns = [
        os.path.join(run_dir, "composer=*/instrumental_*/steer_by_*/*/*/*.abc"),
        os.path.join(run_dir, "composer=*/instrumental_*/*/*/*.abc"),
        os.path.join(run_dir, "composer=*/instrumental_*/steer_by_*/*/*.abc"),
        os.path.join(run_dir, "composer=*/instrumental_*/*/*.abc")
    ]
    
    abc_files = []
    for pattern in patterns:
        files = glob.glob(pattern)
        abc_files.extend(files)
    
    # Remove duplicates
    abc_files = list(set(abc_files))
    print(f"Found {len(abc_files)} ABC files")
    
    # Group files by directory and prioritize processed files
    file_groups = {}
    for abc_file in abc_files:
        abc_dir = os.path.dirname(abc_file)
        filename = os.path.basename(abc_file)
        
        if abc_dir not in file_groups:
            file_groups[abc_dir] = []
        file_groups[abc_dir].append((abc_file, filename))
    
    # For each directory, choose the best file
    selected_files = []
    for abc_dir, files in file_groups.items():
        # Sort files to prioritize processed ones (without "raw")
        # Priority: 1) files without "raw", 2) files with "raw"
        processed_files = [(path, name) for path, name in files if "raw" not in name]
        raw_files = [(path, name) for path, name in files if "raw" in name]
        
        if processed_files:
            # Use the first processed file (alphabetically)
            selected_files.append(sorted(processed_files)[0][0])
            print(f"[INFO] Selected processed file: {sorted(processed_files)[0][1]}")
            if raw_files:
                print(f"[INFO] Skipped raw file(s): {[name for _, name in raw_files]}")
        elif raw_files:
            # Fallback to raw files if no processed files
            selected_files.append(sorted(raw_files)[0][0])
            print(f"[WARN] Using raw file (no processed file found): {sorted(raw_files)[0][1]}")
            
    print(f"Selected {len(selected_files)} files after prioritization")
    
    # Debug: print first few selected files
    if selected_files:
        print("Example selected paths:")
        for i, f in enumerate(selected_files[:3]):
            print(f"  {f}")
            
    file_info = []
    for abc_file in selected_files:
        # Parse path structure
        # Expected: .../composer=X/instrumental_Y/steer_by_Z/COEF/generated_*.abc
        parts = Path(abc_file).parts
        
        # Find relevant parts
        composer_part = None
        instrumental_part = None
        steer_part = None
        coef_part = None
        
        for i, part in enumerate(parts):
            if part.startswith("composer="):
                composer_part = part[9:]  # Remove "composer="
            elif part.startswith("instrumental_"):
                instrumental_part = part[13:]  # Remove "instrumental_"
            elif part.startswith("steer_by_"):
                steer_part = part[9:]  # Remove "steer_by_"
                # Next part should be coefficient
                if i + 1 < len(parts):
                    coef_part = parts[i + 1]
        
        if all([composer_part, instrumental_part, steer_part, coef_part]):
            # Output .pth file in the same directory as the .abc file
            abc_dir = os.path.dirname(abc_file)
            if use_c2:
                output_name = f"c2_composer={composer_part}_instrumental_{instrumental_part}_steer_by_{steer_part}_{coef_part}.pth"
            else:
                output_name = f"m3_composer={composer_part}_instrumental_{instrumental_part}_steer_by_{steer_part}_{coef_part}.pth"

            file_info.append({
                'path': abc_file,
                'composer': composer_part,
                'instrumental': instrumental_part,
                'steer_by': steer_part,
                'coefficient': coef_part,
                'output_dir': abc_dir,
                'output_name': output_name,
                'output_path': os.path.join(abc_dir, output_name)
            })
        else:
            print(f"[WARN] Could not parse path structure: {abc_file}")
    
    return file_info

def main():
    parser = argparse.ArgumentParser(description="Extract CLaMP3 embeddings from ABC files")
    parser.add_argument("--run_dir", required=True, help="Run directory containing ABC files")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--batch_size", type=int, default=1, help="Processing batch size")
    parser.add_argument("--c2", action='store_true', help="Use C2 model variant")
    parser.add_argument("--get_global", action='store_true', default=True, help="Extract global features")
    args = parser.parse_args()
    
    # Setup device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    
    print(f"Using device: {device}")
    
    # Load model
    if args.c2:
        print("Using C2 model variant")
        model, tokenizer, patchilizer, device = load_model(device, model_path=C2_WEIGHTS_PATH)
    else:
        model, tokenizer, patchilizer, device = load_model(device, model_path=M3_WEIGHTS_PATH)

    # Find ABC files
    file_info = find_abc_files(args.run_dir, args.c2)
    if not file_info:
        print("No ABC files found!")
        return
    
    print(f"Processing {len(file_info)} files...")
    print("Each .pth embedding will be saved in the same directory as its .abc file")
    
    # Process files
    success_count = 0
    for info in tqdm(file_info, desc="Extracting embeddings"):
        try:
            
            # Extract embedding
            embedding = extract_feature(
                model=model,
                tokenizer=tokenizer,
                patchilizer=patchilizer,
                filename=info['path'],
                device=device,
                get_global=args.get_global
            )

            if embedding is not None:
                # Save embedding in the same directory as the ABC file
                torch.save(embedding, info['output_path'])
                success_count += 1
            else:
                print(f"[WARN] Failed to extract embedding for {info['path']}")

        except Exception as e:
            print(f"Error processing {info['path']}: {e}")
            continue


if __name__ == "__main__":
    main()