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
from typing import Optional, Dict, Any, List
from tqdm import tqdm
import json

# M3 model imports
from composervector.models.M3Config import *
from composervector.models.M3 import *
from transformers import BertConfig, GPT2Config, AutoTokenizer


def load_model(device: Optional[torch.device] = None, model_path: str = M3_WEIGHTS_PATH):
    """Load M3 model and patchilizer"""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL_NAME)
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
        load_m3=True,  # keep consistent with project default
    ).to(device).eval()
    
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
    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL_NAME)

    return model, tokenizer, device

@torch.no_grad()
def embed_texts(
    model: CLaMP3Model,
    tokenizer: AutoTokenizer,
    texts: List[str],
    device: torch.device,
    batch_size: int = 16,
) -> np.ndarray:
    """Return (N, 768) embeddings with get_global=True."""
    all_vecs: List[np.ndarray] = []
    # clean empty lines
    texts = [t for t in texts if isinstance(t, str) and t.strip()]
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=128,  # MATCH repo default MAX_TEXT_LENGTH
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device)
        attn_mask = enc["attention_mask"].to(device)
        feats = model.get_text_features(
            text_inputs=input_ids,
            text_masks=attn_mask,
            get_global=True,       # <-- IMPORTANT for retrieval/similarity
        )  # [B, 768]
        print(f"Shape of extracted features: {feats.shape}")
        feats = torch.nn.functional.normalize(feats, dim=-1)  # cosine-ready
        all_vecs.append(feats.detach().cpu().numpy().astype(np.float32))
    print(f"Extracted {len(all_vecs)} batches of embeddings.")
    if not all_vecs:
        return np.zeros((0, 768), dtype=np.float32)
    return np.concatenate(all_vecs, axis=0)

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
        model, tokenizer, device = load_model(device, model_path=C2_WEIGHTS_PATH)
    else:
        model, tokenizer, device = load_model(device, model_path=M3_WEIGHTS_PATH)

    # Find .json files
    file_path = args.run_dir + "/composer_text.json"
    with open(file_path, 'r', encoding='utf-8') as f:
        text_data = json.load(f)
        
    print(text_data)

    
    # Process files
    embedding_dict = {}
    for composer, texts in tqdm(text_data.items(), desc="Extracting embeddings"):
        vecs = embed_texts(model, tokenizer, texts, device=device, batch_size=args.batch_size)  # (K, 768)
        embedding_dict[composer] = vecs  # list of np.array

    # Save embeddings
    output_path = os.path.join(args.run_dir, "composer_text_embeddings.pth")
    torch.save(embedding_dict, output_path)
    print(f"Saved embeddings to {output_path}")


if __name__ == "__main__":
    main()