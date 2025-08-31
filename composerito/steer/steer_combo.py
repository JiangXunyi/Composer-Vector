#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import json
import glob
import torch
import argparse
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple

# ===== your project imports (unchanged) =====
from composerito.scripts.generation import (
    GenerationOrchestrator, TextPrinter, AudioWriter, ABCWriter, XMLConverter, create_producer
)
from composerito.utils.metadata import MetadataLogger
from composerito.models.notagen_config import *
from composerito.models.notagen import NotaGenLMHeadModel, Patchilizer
from transformers import GPT2Config

# ========= minimal cache globals =========
_model = None
_patchilizer = None
_device = None

def get_device():
    global _device
    if _device is None:
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return _device

def get_patchilizer():
    global _patchilizer
    if _patchilizer is None:
        _patchilizer = Patchilizer()
    return _patchilizer

def get_model():
    global _model
    if _model is None:
        print("Loading NotaGen model...")
        device = get_device()
        patch_config = GPT2Config(
            num_hidden_layers=PATCH_NUM_LAYERS,
            max_length=PATCH_LENGTH,
            max_position_embeddings=PATCH_LENGTH,
            n_embd=HIDDEN_SIZE,
            num_attention_heads=HIDDEN_SIZE // 64,
            vocab_size=1
        )
        byte_config = GPT2Config(
            num_hidden_layers=CHAR_NUM_LAYERS,
            max_length=PATCH_SIZE + 1,
            max_position_embeddings=PATCH_SIZE + 1,
            hidden_size=HIDDEN_SIZE,
            num_attention_heads=HIDDEN_SIZE // 64,
            vocab_size=128
        )
        model = NotaGenLMHeadModel(encoder_config=patch_config, decoder_config=byte_config)
        ckpt = torch.load(INFERENCE_WEIGHTS_PATH, map_location=device)
        state = ckpt.get("model", ckpt)
        model.load_state_dict(state, strict=False)
        _model = model.to(device).eval()
        print(f"Model ready on {device}")
    return _model

# ========= prompt helpers =========
def parse_prompts_file(prompts_path: str) -> List[Tuple[str, str, str]]:
    """
    Each line in prompts.txt like:  Baroque_Handel, George Frideric_Orchestral
    Returns list of (era, composer, genre)
    """
    out = []
    with open(prompts_path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("_")
            parts = [p.replace(",", "_").replace(" ", "_") for p in parts]
            era = parts[0] if len(parts) >= 1 else "Unknown"
            comp = parts[1] if len(parts) >= 2 else "Unknown"
            genre = parts[2] if len(parts) >= 3 else "General"
            out.append((era, comp, genre))
    return out

def prompt_lines_from_triplet(era: str, composer: str, genre: str) -> List[str]:
    return [f"%{composer}", f"%{era}", f"%{genre}", "%end"]

def _prompt_to_patches(lines: List[str]) -> torch.Tensor:
    """Make a (1, T) tensor input like inference.py."""
    patchilizer = get_patchilizer()
    device = get_device()
    bos_patch = [patchilizer.bos_token_id] * (PATCH_SIZE - 1) + [patchilizer.eos_token_id]
    prompt_patches = patchilizer.patchilize_metadata(lines)
    prompt_patches = [
        [ord(c) for c in patch] + [patchilizer.special_token_id] * (PATCH_SIZE - len(patch))
        for patch in prompt_patches
    ]
    prompt_patches.insert(0, bos_patch)
    return torch.tensor(prompt_patches, device=device).reshape(1, -1)

# ========= IO layout helper =========
def _make_dirs(output_root: str, run_ts: str, prompt_composer: str, steer_name: str, coeff: float, genre: str) -> str:
    cdir = f"composer={prompt_composer}"
    idir = f"instrumental_{genre}"
    sdir = f"steer_by_{steer_name.replace(' ', '_')}"
    kdir = f"{coeff:.3f}"
    out_dir = os.path.join(output_root, run_ts, cdir, idir, sdir, kdir)
    os.makedirs(out_dir, exist_ok=True)
    return out_dir

# ========= embeddings loading & vector building =========
def load_embeddings_blob(embedding_path: str) -> Dict[str, Any]:
    data = torch.load(embedding_path, map_location="cpu")
    if not isinstance(data, dict) or "layers" not in data:
        raise ValueError(f"Bad embedding file: {embedding_path}")
    return data

def _resolve_layer_key(layers: Dict[str, Any], layer: Optional[int]) -> str:
    if layer is None:
        # default to last available layer
        ids = sorted(int(k.replace("layer", "")) for k in layers.keys() if k.startswith("layer"))
        if not ids: raise ValueError("No layer* keys in embeddings blob.")
        return f"layer{ids[-1]}"
    return f"layer{layer}"

def _fuzzy_pick_composer(available: List[str], name: str) -> Optional[str]:
    """Match 'Bach' to 'Bach__Johann_Sebastian' if needed; case-insensitive."""
    low = name.lower()
    # exact
    for k in available:
        if k.lower() == low: return k
    # prefix
    for k in available:
        if k.lower().startswith(low): return k
    # contains
    for k in available:
        if low in k.lower(): return k
    return None

def _mean_piece_vector(piece_map: Dict[str, torch.Tensor]) -> torch.Tensor:
    vs = [t.detach().cpu().float().view(-1) for t in piece_map.values()]
    return torch.stack(vs, 0).mean(0)

def get_composer_vector(blob: Dict[str, Any], composer: str, layer_key: str, device: torch.device) -> torch.Tensor:
    comp_map = blob["layers"][layer_key]
    # fuzzy resolve
    key = _fuzzy_pick_composer(list(comp_map.keys()), composer)
    if key is None:
        raise KeyError(f"Composer '{composer}' not found in {layer_key}. Available: {list(comp_map.keys())[:5]}...")
    piece_map = comp_map[key]
    v = _mean_piece_vector(piece_map)
    return v.to(device)

def parse_combo_spec(spec: str) -> List[Tuple[str, float]]:
    """
    Parse 'Bach+Beethoven' or 'Bach:0.7+Beethoven:0.3'
    Returns list of (name, weight). If no weights, equal weights.
    """
    parts = [p.strip() for p in spec.split("+") if p.strip()]
    names, weights = [], []
    for p in parts:
        if ":" in p:
            name, w = p.split(":", 1)
            names.append(name.strip())
            weights.append(float(w.strip()))
        else:
            names.append(p)
            weights.append(1.0)
    w = np.array(weights, dtype=np.float32)
    if not np.isfinite(w).all() or w.sum() <= 0:
        w = np.ones_like(w, dtype=np.float32)
    w = w / w.sum()
    return list(zip(names, w.tolist()))

def build_combo_vector(blob: Dict[str, Any], layer_key: str, combo_spec: str, device: torch.device) -> Tuple[torch.Tensor, str]:
    """
    Returns (vector, normalized_combo_name).
    Vector = sum_i w_i * v_i, then L2-normalize.
    """
    pairs = parse_combo_spec(combo_spec)
    vec = None
    used_names = []
    for name, w in pairs:
        v_i = get_composer_vector(blob, name, layer_key, device)
        if vec is None:
            vec = w * v_i
        else:
            vec = vec + w * v_i
        used_names.append(name)
    # L2 normalize
    vec = torch.nn.functional.normalize(vec, dim=0)
    combo_name = "+".join(used_names)
    return vec, combo_name

# ========= config packer (kept minimal) =========
def create_generation_config(
    composer: str,
    seconds: int,
    steering_strength: float,
    steering_vector: Optional[torch.Tensor],
    seed: Optional[int],
    consumers: List[str],
    genre: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "composer": composer,
        "seconds": seconds,
        "top_k": TOP_K,
        "top_p": TOP_P,
        "temperature": TEMPERATURE,
        "steering_strength": steering_strength,
        "steering_vector": steering_vector,
        "seed": seed,
        "consumers": consumers,
        "patch_size": PATCH_SIZE,
        "max_length": PATCH_LENGTH * PATCH_SIZE,
        "max_time": 20 * 60,
        "genre": genre,
    }

# ========= custom writers that save into our out_dir =========
class CustomABCWriter:
    def __init__(self, output_path: str):
        self.output_path = output_path
        self.buf = []
    def on_start(self, metadata: Dict[str, Any]) -> None:
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        self.buf = []
    def on_chunk(self, chunk) -> None:
        if chunk.tokens_added:
            self.buf += [chr(t) for t in chunk.tokens_added if t < 128]
    def on_end(self) -> None:
        with open(self.output_path, "w", encoding="utf-8") as f:
            f.write("".join(self.buf))

class CustomXMLConverter:
    def __init__(self, output_path: str):
        self.output_path = output_path
        self.buf = []
    def on_start(self, metadata: Dict[str, Any]) -> None:
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        self.buf = []
    def on_chunk(self, chunk) -> None:
        if chunk.tokens_added:
            self.buf += [chr(t) for t in chunk.tokens_added if t < 128]
    def on_end(self) -> None:
        try:
            from composerito.utils.abc2xml import getXmlDocs, fixDoctype
            abc = "".join(self.buf)
            docs = getXmlDocs(abc, skip=0, num=1, rOpt=False, bOpt=False, fOpt=False)
            if docs:
                xml = fixDoctype(docs[0])
                with open(self.output_path, "w", encoding="utf-8") as f:
                    f.write(xml)
        except Exception as e:
            print(f"[warn] XML convert failed: {e}")

# ========= the only entrypoint you asked for =========
def run_cross_composer_steering(
    embedding_path: str,
    prompts_path: str,
    output_root: str,
    steering_combos: List[str],      # e.g., ["Bach+Beethoven", "Chopin", "Mozart:0.3+Ravel:0.7"]
    strengths: List[float],
    layer: Optional[int] = None,
    seconds: int = 30,
    consumers: Optional[List[str]] = None,
    seed: Optional[int] = None,
) -> None:
    """
    For each prompt (era, composer, genre) in prompts.txt, and each combo in steering_combos:
      - Build combo steering vector from embeddings (mean per composer, then weighted sum, then L2 norm)
      - Generate at each coefficient in strengths
      - Save ABC/XML into structured folders
    """
    run_ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    device = get_device()
    blob = load_embeddings_blob(embedding_path)
    layer_key = _resolve_layer_key(blob["layers"], layer)
    prompt_triplets = parse_prompts_file(prompts_path)

    for era, prompt_composer, genre in prompt_triplets:
        lines = prompt_lines_from_triplet(era, prompt_composer, genre)

        for combo in steering_combos:
            try:
                steer_vec, combo_name = build_combo_vector(blob, layer_key, combo, device)
                if steer_vec.dim() != 1 or steer_vec.numel() != HIDDEN_SIZE:
                    raise ValueError(f"Bad steering vector shape {tuple(steer_vec.shape)}; expected ({HIDDEN_SIZE},)")
            except Exception as e:
                print(f"[WARN] skip combo '{combo}': {e}")
                continue

            for coeff in strengths:
                out_dir = _make_dirs(output_root, run_ts, prompt_composer, combo_name, coeff, genre)
                abc_file = os.path.join(out_dir, f"generated_{prompt_composer}_{genre}.abc")
                xml_file = os.path.join(out_dir, f"generated_{prompt_composer}_{genre}.xml")

                gen_cfg = create_generation_config(
                    composer=prompt_composer,
                    seconds=seconds,
                    steering_strength=float(coeff),
                    steering_vector=steer_vec,
                    seed=seed,
                    consumers=["abc", "xml"] if consumers is None else consumers,
                    genre=genre,
                )

                consumer_objs = [CustomABCWriter(abc_file), CustomXMLConverter(xml_file)]
                orch = GenerationOrchestrator(consumer_objs)

                try:
                    input_patches = _prompt_to_patches(lines)
                    model = get_model()
                    patchilizer = get_patchilizer()
                    producer = create_producer(model, patchilizer, input_patches, gen_cfg)
                    orch.run_generation(producer, gen_cfg)
                except Exception as e:
                    print(f"[ERROR] Generation failed: prompt='{prompt_composer}', combo='{combo_name}', coef={coeff} | {e}")
                    continue

                # Save config + meta (without vector tensor)
                cfg_path = os.path.join(out_dir, "config.json")
                cfg_to_save = dict(gen_cfg)
                cfg_to_save.pop("steering_vector", None)
                with open(cfg_path, "w", encoding="utf-8") as jf:
                    json.dump(cfg_to_save, jf, ensure_ascii=False, indent=2)

                meta = {
                    "run_ts": run_ts,
                    "prompt": {"era": era, "composer": prompt_composer, "genre": genre},
                    "steering": {"combo": combo_name, "layer": layer_key, "coeff": float(coeff)},
                    "embedding_file": embedding_path,
                }
                with open(os.path.join(out_dir, "gen_meta.json"), "w", encoding="utf-8") as jf:
                    json.dump(meta, jf, ensure_ascii=False, indent=2)

# ========= CLI =========
def main():
    ap = argparse.ArgumentParser("Cross-composer steering with vector combinations (Bach+Beethoven).")
    ap.add_argument("--embedding_path", required=True, help="Path to ASAP embeddings (.pth from extract_activations_asap.py)")
    ap.add_argument("--prompts_path",   required=True, help="Path to prompts.txt")
    ap.add_argument("--output_root",    required=True, help="Root output folder")
    ap.add_argument("--steering_combos", nargs="+", required=True,
                    help="Composer combos like 'Bach+Beethoven' or weighted 'Bach:0.7+Beethoven:0.3'")
    ap.add_argument("--strengths", nargs="+", type=float, required=True, help="List of coefficients")
    ap.add_argument("--layer", type=int, default=None, help="Layer index in embeddings (default: last)")
    ap.add_argument("--seconds", type=int, default=30)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    run_cross_composer_steering(
        embedding_path=args.embedding_path,
        prompts_path=args.prompts_path,
        output_root=args.output_root,
        steering_combos=args.steering_combos,
        strengths=args.strengths,
        layer=args.layer,
        seconds=args.seconds,
        consumers=["abc","xml"],
        seed=args.seed,
    )

if __name__ == "__main__":
    main()