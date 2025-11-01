#!/usr/bin/env python3
"""
Composer Classification Inference Script

This script loads a trained composer classification model and makes predictions
on music embeddings, saving results to a CSV file.

Usage:
    python composer_inference.py --emb_root /path/to/embeddings --output_dir /path/to/output
    python composer_inference.py --emb_root /path/to/embeddings --output_dir /path/to/output --is_chatmusician
"""

import os
import re
import math
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

class ComposerMLP(nn.Module):
    """Single-layer MLP for composer classification"""
    def __init__(self, input_dim, num_classes, hidden_dim=768, dropout=0.3):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
    
    def forward(self, x):
        if len(x.shape) > 2:
            x = x.mean(dim=1)
        return self.classifier(x)

class ComposerClassifier:
    def __init__(self, model_dir, model_weights="mtf_model.pth", input_dim=768, hidden_dim=512, is_chatmusician=False):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.classes = [
            "Bach", "Beethoven", "Chopin", "Debussy", "Haydn", "Liszt",
            "Mozart", "Rachmaninoff", "Ravel", "Schubert", "Schumann"
        ]
        self.prob_cols = [f"prob_{c}" for c in self.classes]
        self.emb_exts = {".npy"}
        self.alpha_pat = re.compile(r"^[-+]?\d*\.?\d+(?:e[-+]?\d+)?$", re.I)
        self.is_chatmusician = is_chatmusician
        
        # ChatMusician specific patterns
        if self.is_chatmusician:
            self.alpha_chat_pat = re.compile(r"_a(\d+\.?\d*)_", re.I)
        
        # Load model
        self.model = ComposerMLP(
            input_dim=input_dim, 
            num_classes=len(self.classes), 
            hidden_dim=hidden_dim
        ).to(self.device)
        
        model_path = Path(model_dir) / model_weights
        state = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(state)
        self.model.eval()
        print(f"Model loaded from {model_path}")
        print(f"ChatMusician format: {self.is_chatmusician}")
    
    def load_embedding(self, fp: Path) -> torch.Tensor:
        """Load embedding from .npy file. Returns (1, D) float32."""
        if fp.suffix.lower() == ".npy" and ("mtf" in fp.name.lower()):
            t = torch.from_numpy(np.load(fp, allow_pickle=True))
        else:
            raise ValueError(f"Unsupported file: {fp.name}")
        
        t = t.float()
        if t.ndim == 1:
            t = t.unsqueeze(0)
        elif t.ndim > 2:
            t = t.view(t.shape[0], -1)
        return t
    
    def normalize_composer(self, token: str):
        """Map tokens like 'Bach__Johann_Sebastian' or 'Bach' -> 'Bach' by substring match."""
        if not token:
            return None
        low = token.lower()
        for c in self.classes:
            if c.lower() in low:
                return c
        return None
    
    def parse_from_path_chatmusician(self, fp: Path):
        """
        Parse metadata from ChatMusician file path structure.
        Expected format: .../composer=Bach/steer_by_Bach/L29_a0.1_s1.0_maxnew1024/sample_000/...
        """
        prompt = steer = None
        alpha = 0.0  # Default to 0.0 for baseline
        sample = None
        
        path_str = str(fp)
        parts = [p.name for p in fp.parents] + [fp.name]
        
        # Extract prompt composer from composer=Bach pattern
        composer_match = re.search(r'composer=([^/]+)', path_str)
        if composer_match:
            prompt = self.normalize_composer(composer_match.group(1))
        
        # Extract steer composer from steer_by_Bach pattern
        steer_match = re.search(r'steer_by_([^/]+)', path_str)
        if steer_match:
            steer = self.normalize_composer(steer_match.group(1))
        
        # Extract alpha from L29_a0.1_s1.0_maxnew1024 pattern
        alpha_match = self.alpha_chat_pat.search(path_str)
        if alpha_match:
            try:
                alpha = float(alpha_match.group(1))
            except ValueError:
                alpha = 0.0
        
        # Extract sample name
        for part in parts:
            if part.startswith("sample_"):
                sample = part
                break
        
        # Fallback: try to extract from filename
        if prompt is None:
            prompt = self.normalize_composer(fp.stem)
        if steer is None:
            steer = self.normalize_composer(fp.stem)
        
        return {
            "prompt": prompt,
            "steer": steer,
            "alpha": alpha,
            "sample": sample,
            "file": fp.stem
        }
    
    def parse_from_path_notagen(self, fp: Path):
        """
        Parse metadata from NotaGen file path structure.
        Expected format: .../composer=Bach__Johann_Sebastian/steer_by_Bach/0.300/sample_000/...
        """
        prompt = steer = None
        alpha = None
        sample = None
        
        parts = [p.name for p in fp.parents]
        
        for name in parts:
            # Prompt composer
            if name.startswith("composer="):
                prompt = self.normalize_composer(name.split("=", 1)[1])
            
            # Steering composer
            m = re.match(r"steer_by_(.+)", name, re.I)
            if m:
                steer = self.normalize_composer(m.group(1))
            
            # Alpha value (numeric folder name)
            if self.alpha_pat.match(name):
                try:
                    alpha = float(name)
                except Exception:
                    pass
            
            # Sample name
            if name.startswith("sample_"):
                sample = name
        
        # Fallback: try to extract from filename
        if prompt is None:
            prompt = self.normalize_composer(fp.stem)
        if steer is None:
            steer = self.normalize_composer(fp.stem)
        
        return {
            "prompt": prompt,
            "steer": steer,
            "alpha": alpha,
            "sample": sample,
            "file": fp.stem
        }
    
    def parse_from_path(self, fp: Path):
        """
        Parse metadata from file path structure.
        Uses different parsing logic based on is_chatmusician flag.
        """
        if self.is_chatmusician:
            return self.parse_from_path_chatmusician(fp)
        else:
            return self.parse_from_path_notagen(fp)
    
    def predict_single(self, fp: Path):
        """Make prediction for a single embedding file."""
        try:
            # Load embedding and make prediction
            emb = self.load_embedding(fp).to(self.device)
            logits = self.model(emb)
            probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
            
            # Build probability columns
            prob_map = {f"prob_{cls}": float(probs[i]) for i, cls in enumerate(self.classes)}
            
            # Calculate rankings
            order = np.argsort(-probs)
            ranks = np.empty_like(order)
            ranks[order] = np.arange(1, len(order) + 1)
            
            # Parse metadata from path
            meta = self.parse_from_path(fp)
            
            # Calculate target and prompt probabilities
            prob_target = float(probs[self.classes.index(meta["steer"])]) if meta["steer"] in self.classes else np.nan
            prob_prompt = float(probs[self.classes.index(meta["prompt"])]) if meta["prompt"] in self.classes else np.nan
            
            # Margin calculation
            top1, top2 = probs[order[0]], (probs[order[1]] if len(order) > 1 else 0.0)
            margin_s_vs_next = (np.nan if math.isnan(prob_target)
                               else (top1 - top2) if prob_target == top1
                               else (prob_target - top1))
            
            # Rankings
            rank_s = int(ranks[self.classes.index(meta["steer"])]) if meta["steer"] in self.classes else np.nan
            rank_c = int(ranks[self.classes.index(meta["prompt"])]) if meta["prompt"] in self.classes else np.nan
            
            return {
                "prompt": meta["prompt"],
                "steer": meta["steer"],
                "alpha": meta["alpha"],
                "sample": meta["sample"],
                "file": meta["file"],
                **prob_map,
                "prob_target": prob_target,
                "prob_prompt": prob_prompt,
                "delta_sc": (prob_target - prob_prompt) if (not math.isnan(prob_target) and not math.isnan(prob_prompt)) else np.nan,
                "margin_s_vs_next": float(margin_s_vs_next),
                "rank_s": rank_s,
                "rank_c": rank_c,
                "is_top1_s": int(rank_s == 1) if not pd.isna(rank_s) else np.nan,
                "path": str(fp)
            }
        except Exception as e:
            print(f"[WARN] {fp}: {e}")
            return None
    
    def predict_directory(self, emb_root: str, output_dir: str, output_filename: str = "classifier_probabilities.csv"):
        """Make predictions for all embedding files in directory and save to CSV."""
        emb_root = Path(emb_root)
        output_dir = Path(output_dir)
        
        # Find all embedding files
        all_files = [p for p in emb_root.rglob("*") 
                    if p.is_file() and p.suffix.lower() in self.emb_exts]
        print(f"Found {len(all_files)} embedding files under {emb_root}")
        
        # Make predictions
        rows = []
        with torch.no_grad():
            for fp in tqdm(sorted(all_files), desc="Processing embeddings"):
                result = self.predict_single(fp)
                if result is not None:
                    rows.append(result)
        
        # Create DataFrame and save
        cols = ["prompt", "steer", "alpha", "sample", "file"] + self.prob_cols + [
            "prob_target", "prob_prompt", "delta_sc", "margin_s_vs_next", 
            "rank_s", "rank_c", "is_top1_s", "path"
        ]
        
        df = pd.DataFrame(rows, columns=cols)
        
        # Save to CSV
        output_dir.mkdir(parents=True, exist_ok=True)
        out_csv = output_dir / output_filename
        df.to_csv(out_csv, index=False)
        
        print(f"Saved CSV: {out_csv}")
        print(f"Processed {len(rows)} files successfully")
        
        # Show alpha distribution for ChatMusician
        if self.is_chatmusician and len(df) > 0:
            print(f"\nAlpha distribution:")
            alpha_counts = df['alpha'].value_counts().sort_index()
            for alpha, count in alpha_counts.items():
                print(f"  α={alpha}: {count} files")
        
        return df

def main():
    parser = argparse.ArgumentParser(description="Composer Classification Inference")
    parser.add_argument("--emb_root", required=True, help="Root directory containing embedding files")
    parser.add_argument("--output_dir", required=True, help="Directory to save output CSV")
    parser.add_argument("--model_dir", default="/home/xunyijiang/projects/music/Continues/classifier/saved_models",
                       help="Directory containing model weights")
    parser.add_argument("--model_weights", default="mtf_model.pth", help="Model weights filename")
    parser.add_argument("--input_dim", type=int, default=768, help="Embedding dimension")
    parser.add_argument("--hidden_dim", type=int, default=512, help="Hidden layer dimension")
    parser.add_argument("--output_filename", default="classifier_probabilities.csv", help="Output CSV filename")
    parser.add_argument("--is_chatmusician", action="store_true", 
                       help="Use ChatMusician format for alpha parsing (a0.1 -> alpha=0.1)")
    
    args = parser.parse_args()
    
    # Initialize classifier
    classifier = ComposerClassifier(
        model_dir=args.model_dir,
        model_weights=args.model_weights,
        input_dim=args.input_dim,
        hidden_dim=args.hidden_dim,
        is_chatmusician=args.is_chatmusician
    )
    
    # Run inference
    df = classifier.predict_directory(
        emb_root=args.emb_root,
        output_dir=args.output_dir,
        output_filename=args.output_filename
    )
    
    # Display summary
    print("\nPrediction Summary:")
    print(f"Total files processed: {len(df)}")
    if len(df) > 0:
        print(f"Sample of results:")
        print(df.head(3))

if __name__ == "__main__":
    main()