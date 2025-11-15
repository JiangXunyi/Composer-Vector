#!/usr/bin/env python3
"""
Extract M3 embeddings from ABC files in a run directory.
Save embeddings as .pth files with structured naming.

Usage:
    python get_clamp3_embeddings.py --run_dir /path/to/run_timestamp/

Output naming:
    composer=<composer>_instrumental_<instrument>_steer_by_<steer>_<coef>.pth
"""

import os
import glob
import argparse
import torch
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any
from tqdm import tqdm

# M3 model imports
from composervector.models.M3Config import *
from composervector.models.M3 import *
from transformers import BertConfig, GPT2Config


def load_model(device: Optional[torch.device] = None, model_path: str = M3_WEIGHTS_PATH):
    """Load M3 model and patchilizer"""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"Loading M3 model on {device}...")
    
    # Initialize patchilizer
    patchilizer = M3Patchilizer()
    
    # Model configuration
    encoder_config = BertConfig(
        vocab_size=1,
        hidden_size=M3_HIDDEN_SIZE,
        num_hidden_layers=PATCH_NUM_LAYERS,
        num_attention_heads=M3_HIDDEN_SIZE // 64,
        intermediate_size=M3_HIDDEN_SIZE * 4,
        max_position_embeddings=PATCH_LENGTH,
    )
    decoder_config = GPT2Config(
        vocab_size=128,
        n_positions=PATCH_SIZE,
        n_embd=M3_HIDDEN_SIZE,
        n_layer=TOKEN_NUM_LAYERS,
        n_head=M3_HIDDEN_SIZE // 64,
        n_inner=M3_HIDDEN_SIZE * 4,
    )
    
    # Create model
    model = M3Model(encoder_config, decoder_config).to(device)
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Load weights
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"M3 weights not found at {model_path}")

    checkpoint = torch.load(model_path, map_location='cpu')
    print(f"Loaded weights from {model_path}")
    if isinstance(checkpoint, dict) and 'model' in checkpoint:
        state_dict = checkpoint['model']
        print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', '?')}")
    else:
        state_dict = checkpoint
    
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    
    return model, patchilizer, device


@torch.no_grad()
def extract_m3_embedding(model, patchilizer, device, abc_text: str) -> Optional[np.ndarray]:
    """Extract M3 embedding from ABC text"""
    try:
        if not isinstance(abc_text, str) or not abc_text.strip():
            return None
        
        # Encode text to tokens
        tokens = None
        if hasattr(patchilizer, "encode_generate"):
            raw = patchilizer.encode_generate(abc_text)
            if isinstance(raw, (list, tuple)) and len(raw) > 0:
                if isinstance(raw[0], (list, tuple)):
                    tokens = [t for seg in raw for t in seg]
                else:
                    tokens = list(raw)
            else:
                return None
        else:
            raw_tokens = patchilizer.encode(abc_text, add_special_patches=True)
            
            # Handle nested list structure
            if isinstance(raw_tokens, (list, tuple)) and len(raw_tokens) > 0:
                if isinstance(raw_tokens[0], (list, tuple)):
                    # It's a nested list, flatten it
                    tokens = [t for seg in raw_tokens for t in seg]
                else:
                    # It's already flat
                    tokens = list(raw_tokens)
            else:
                return None
        
        if not tokens or len(tokens) == 0:
            return None
        
        # Pad to PATCH_SIZE multiple and reshape
        rem = len(tokens) % PATCH_SIZE
        if rem != 0:
            pad_id = getattr(patchilizer, "special_token_id", 0)
            tokens += [pad_id] * (PATCH_SIZE - rem)
        
        # Limit sequence length to avoid memory issues
        max_tokens = PATCH_LENGTH * PATCH_SIZE
        if len(tokens) > max_tokens:
            tokens = tokens[:max_tokens]
        
        # Create tensors
        patches = torch.tensor(tokens, dtype=torch.long, device=device).view(1, -1, PATCH_SIZE)
        masks = torch.ones(patches.shape[:2], dtype=torch.long, device=device)
        
        # Forward pass
        out = model.encoder(patches, masks)
        if isinstance(out, dict) and "last_hidden_state" in out:
            hidden_states = out["last_hidden_state"]  # (1, N, H)
        else:
            hidden_states = out
        
        # Pool over sequence dimension
        if hidden_states.dim() == 3:
            embedding = hidden_states.mean(dim=1)[0]  # (H,)
        else:
            embedding = hidden_states[0]
        
        return embedding.detach().cpu().numpy()
        
    except Exception as e:
        print(f"[ERROR] Failed to extract embedding: {e}")
        return None


def find_abc_files(run_dir: str, use_c2=False) -> list:
    """Find all ABC files in the run directory with structured paths"""
    # Try multiple patterns to find ABC files (including sample_* subdirectories)
    patterns = [
        # Original patterns
        os.path.join(run_dir, "composer=*/instrumental_*/steer_by_*/*/*/*.abc"),
        os.path.join(run_dir, "composer=*/instrumental_*/*/*/*.abc"),
        os.path.join(run_dir, "composer=*/instrumental_*/*/*/*/*.abc"),
        os.path.join(run_dir, "composer=*/instrumental_*/steer_by_*/*/*.abc"),
        os.path.join(run_dir, "composer=*/instrumental_*/*/*.abc"),
        # New patterns for sample_* subdirectories
        os.path.join(run_dir, "composer=*/instrumental_*/steer_by_*/*/sample_*/*.abc"),
        os.path.join(run_dir, "composer=*/instrumental_*/*/sample_*/*.abc"),
        os.path.join(run_dir, "composer=*/instrumental_*/*/*/sample_*/*.abc")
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
    parser = argparse.ArgumentParser(description="Extract M3 embeddings from ABC files")
    parser.add_argument("--run_dir", required=True, help="Run directory containing ABC files")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--batch_size", type=int, default=1, help="Processing batch size")
    parser.add_argument("--c2", default=False, action='store_true', help="Use C2 model variant")
    args = parser.parse_args()
    
    # Setup device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    
    # Load model
    if args.c2:
        print("Using C2 model variant")
        model, patchilizer, device = load_model(device, model_path=C2_WEIGHTS_PATH)
    else:
        model, patchilizer, device = load_model(device, model_path=M3_WEIGHTS_PATH)

    # Find ABC files
    file_info = find_abc_files(args.run_dir)
    if not file_info:
        print("No ABC files found!")
        return
    
    print(f"Processing {len(file_info)} files...")
    print("Each .pth embedding will be saved in the same directory as its .abc file")
    
    # Process files
    success_count = 0
    for info in tqdm(file_info, desc="Extracting embeddings"):
        try:
            # Read ABC file
            with open(info['path'], 'r', encoding='utf-8') as f:
                abc_text = f.read()
            
            # Extract embedding
            embedding = extract_m3_embedding(model, patchilizer, device, abc_text)
            
            if embedding is not None:
                # Save embedding in the same directory as the ABC file
                torch.save(embedding, info['output_path'])
                success_count += 1
            else:
                print(f"[WARN] Failed to extract embedding for {info['path']}")
                
        except Exception as e:
            print(f"[ERROR] Processing {info['path']}: {e}")
    
    print(f"\nCompleted! Successfully processed {success_count}/{len(file_info)} files")
    print(f"Each .pth file saved alongside its corresponding .abc file")


if __name__ == "__main__":
    main()