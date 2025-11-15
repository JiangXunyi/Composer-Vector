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

    # Find .abc files
    pattern = os.path.join(args.run_dir, '**', '*')
    files = [p for p in glob.glob(pattern, recursive=True) if os.path.isfile(p)]
    # Process ABC files
    abc_composer_dict = {}

    for file in tqdm(files, desc="Processing files"):
        try:
            # Extract embedding for this file
            embedding = extract_feature(
                model=model,
                tokenizer=tokenizer,
                patchilizer=patchilizer,
                filename=file,
                device=device,
                get_global=args.get_global
            )
            
            # Convert to numpy if it's a tensor
            if isinstance(embedding, torch.Tensor):
                embedding = embedding.detach().cpu().numpy()

            print(f"Extracted embedding shape for {file}: {embedding.shape}")

            # Extract composer name from filename
            composer = Path(file).stem.split('_')[0]

            # Store embedding
            if composer in abc_composer_dict:
                # If composer already exists, stack embeddings
                if args.get_global:
                    # For global features, create a list or stack them
                    if isinstance(abc_composer_dict[composer], list):
                        abc_composer_dict[composer].append(embedding)
                    else:
                        abc_composer_dict[composer] = [abc_composer_dict[composer], embedding]
                else:
                    # For sequence features, concatenate them
                    abc_composer_dict[composer] = np.vstack([abc_composer_dict[composer], embedding])
            else:
                if args.get_global:
                    abc_composer_dict[composer] = embedding
                else:
                    abc_composer_dict[composer] = embedding
                    
        except Exception as e:
            print(f"Error processing {file}: {e}")
            continue

    # Convert lists to arrays for global features
    if args.get_global:
        for composer, embeddings in abc_composer_dict.items():
            if isinstance(embeddings, list):
                abc_composer_dict[composer] = np.stack(embeddings)

    # Print results statistics
    print("\n=== Extraction Results ===")
    for composer, embeddings in abc_composer_dict.items():
        print(f"{composer}: {embeddings.shape}")

    # Save embeddings
    output_path = os.path.join(args.run_dir, "composer_txt_embeddings.pth")
    torch.save(abc_composer_dict, output_path)
    print(f"\nSaved embeddings to {output_path}")


if __name__ == "__main__":
    main()