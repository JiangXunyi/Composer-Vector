#!/usr/bin/env python3
"""
Extract M3 embeddings from ABC files in a run directory.
Save embeddings as .pth files with structured naming.

Usage:
    python get_clamp3_embeddings.py --run_dir /path/to/run_timestamp/

"""

import os
import glob
import argparse
import torch
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any
from tqdm import tqdm
import json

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


def main():
    parser = argparse.ArgumentParser(description="Extract M3 embeddings from ABC files")
    parser.add_argument("--run_dir", required=True, help="Run directory containing ABC files")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--batch_size", type=int, default=1, help="Processing batch size")
    parser.add_argument("--c2", default=True, action='store_true', help="Use C2 model variant")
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

    # Find .abc files
    abc_files = glob.glob(os.path.join(args.run_dir, "*.abc"))

    # Load text data from ABC files
    abc_composer_dict= {}
    for abc_file in abc_files:
        with open(abc_file, 'r', encoding='utf-8') as f:
            abc_text = f.read()
            embedding = extract_m3_embedding(model, patchilizer, device, abc_text)
        composer = Path(abc_file).stem.split('_')[0] 
        abc_composer_dict[composer] = embedding

    # Save embeddings
    output_path = os.path.join(args.run_dir, "composer_abc_embeddings.pth")
    torch.save(abc_composer_dict, output_path)
    print(f"Saved embeddings to {output_path}")


if __name__ == "__main__":
    main()