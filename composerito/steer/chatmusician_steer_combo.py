#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ChatMusician combo steering with weighted vector combinations.
Example: Bach:0.7+Beethoven:0.3 -> linear combination of steering vectors
"""

import os
import re
import json
import argparse
import torch
import shutil
import subprocess
import numpy as np
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple

from composerito.models.ChatMusician import ChatMusicianLM
from composerito.steer.ChatMusicianCAA import install_activation_addition
from composerito.steer.chatmusician_producer import create_producer_chatmusician
from composerito.steer.generation import GenerationOrchestrator

# ========= Global caches =========
_model = None
_COMPOSER_VEC_CACHE: Dict[Tuple[str, str], torch.Tensor] = {}
_COMBO_VEC_CACHE: Dict[Tuple[str, str], torch.Tensor] = {}

def get_model(model_path: str):
    """Load and cache ChatMusician model."""
    global _model
    if _model is None:
        print(f"Loading ChatMusician from {model_path}...")
        _model = ChatMusicianLM(model_path)
        device = next(_model.model.parameters()).device
        print(f"Model loaded on {device}")
    return _model

# ========= Prompt helpers =========
def parse_prompts_file(prompts_path: str) -> List[str]:
    """Read prompts from file, one per line."""
    out = []
    with open(prompts_path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            out.append(line)
    return out

_COMPOSERS = ['Bach', 'Beethoven', 'Chopin', 'Debussy', 'Haydn',
              'Liszt', 'Mozart', 'Rachmaninoff', 'Ravel', 'Schubert',
              'Schumann', 'Scriabin']

def extract_composer_from_prompt(prompt: str) -> str:
    """Extract composer name from prompt text."""
    for comp in _COMPOSERS:
        if re.search(rf"\b{re.escape(comp)}\b", prompt, re.IGNORECASE):
            return comp
    return "Unknown"

# ========= IO layout =========
def _make_dirs(output_root: str, run_ts: str, prompt_composer: str,
               steer_name: str, alpha: float, strength: float,
               max_new: int, layer: int, sample_idx: int = 0) -> str:
    """Create output directory structure."""
    cdir = f"composer={prompt_composer}"
    sdir = f"steer_by_{steer_name.replace(' ', '_')}"
    kdir = f"L{layer}_a{alpha}_s{strength}_maxnew{max_new}"
    sample_dir = f"sample_{sample_idx:03d}" if sample_idx > 0 else "sample_000"
    out_dir = os.path.join(output_root, run_ts, cdir, sdir, kdir, sample_dir)
    os.makedirs(out_dir, exist_ok=True)
    return out_dir

# ========= Vector loading & combination =========
def load_vectors_blob(vectors_path: str) -> Dict[str, Any]:
    """Load steering vectors file."""
    data = torch.load(vectors_path, map_location="cpu")
    if not isinstance(data, dict):
        raise ValueError(f"Bad vectors file: {vectors_path}")
    return data

def _fuzzy_pick_composer(available: List[str], name: str) -> Optional[str]:
    """Fuzzy match composer name."""
    low = name.lower()
    for k in available:
        if k.lower() == low: return k
    for k in available:
        if k.lower().startswith(low): return k
    for k in available:
        if low in k.lower(): return k
    return None

def _get_composer_vec_cached(blob: Dict[str, Any], layer_key: str, composer: str) -> torch.Tensor:
    """Get and cache single composer vector."""
    cache_key = (layer_key, composer)
    if cache_key in _COMPOSER_VEC_CACHE:
        return _COMPOSER_VEC_CACHE[cache_key]
    
    layers = blob.get("layers", {})
    if layer_key not in layers:
        raise KeyError(f"Layer '{layer_key}' not in vectors. Available: {list(layers.keys())}")
    
    layer_dict = layers[layer_key]
    cand = _fuzzy_pick_composer(list(layer_dict.keys()), composer)
    if cand is None:
        raise KeyError(f"Composer '{composer}' not found in {layer_key}. Available: {list(layer_dict.keys())[:8]}")
    
    v = layer_dict[cand]
    if not isinstance(v, torch.Tensor):
        v = torch.tensor(v, dtype=torch.float32)
    v = v.float().view(-1)
    v = torch.nn.functional.normalize(v, dim=0)
    
    _COMPOSER_VEC_CACHE[cache_key] = v
    return v

def parse_combo_spec(spec: str) -> List[Tuple[str, float]]:
    """
    Parse 'Bach+Beethoven' or 'Bach:0.7+Beethoven:0.3'
    Returns list of (name, weight).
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

def combo_tag_from_spec(spec: str) -> str:
    """
    'Bach:0.3+Mozart:0.7' -> 'Bach-0.30__Mozart-0.70'
    Safe for directory names.
    """
    pairs = parse_combo_spec(spec)
    parts = []
    for name, w in pairs:
        name_s = re.sub(r'[^A-Za-z0-9_.-]+', '_', name.strip().replace(' ', '_'))
        parts.append(f"{name_s}-{w:.2f}")
    tag = "__".join(parts)
    tag = re.sub(r'[^A-Za-z0-9_.-]+', '_', tag)
    return tag

def build_combo_vector_cached(blob: Dict[str, Any], layer_key: str, combo_spec: str) -> Tuple[torch.Tensor, str]:
    """Build and cache combo steering vector."""
    cache_key = (layer_key, combo_spec)
    if cache_key in _COMBO_VEC_CACHE:
        combo_tag = combo_tag_from_spec(combo_spec)
        return _COMBO_VEC_CACHE[cache_key], combo_tag
    
    pairs = parse_combo_spec(combo_spec)
    vec = None
    for name, w in pairs:
        v_i = _get_composer_vec_cached(blob, layer_key, name)
        vec = v_i * w if vec is None else (vec + v_i * w)
    
    vec = torch.nn.functional.normalize(vec, dim=0)
    _COMBO_VEC_CACHE[cache_key] = vec
    combo_tag = combo_tag_from_spec(combo_spec)
    return vec, combo_tag

# ========= Writers =========
def _strip_prompt_prefix(raw_text: str) -> str:
    """Strip ChatMusician prompt prefix."""
    raw = raw_text or ""
    idx = raw.find("Assistant:")
    if idx != -1:
        raw = raw[idx + len("Assistant:"):]
    raw = raw.lstrip()
    x_idx = raw.find("X:")
    if x_idx != -1:
        raw = raw[x_idx:]
    return raw.lstrip()

class CustomABCWriter:
    """ABC Writer that saves both raw and cleaned ABC."""
    def __init__(self, output_path: str):
        self.output_path = output_path
        self.full_content = []

    def on_start(self, metadata: Dict[str, Any]) -> None:
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        self.full_content = []

    def on_chunk(self, chunk) -> None:
        if chunk.tokens_added:
            chars = ''.join(chr(token) for token in chunk.tokens_added if token < 128)
            self.full_content.append(chars)

    def on_end(self) -> None:
        raw_text = _strip_prompt_prefix(''.join(self.full_content))
        raw_path = self.output_path + "_raw.abc"
        with open(raw_path, 'w', encoding='utf-8', newline='\n') as f:
            f.write(raw_text)

        try:
            from composerito.utils.clean_abc import normalize, ensure_min_header
            cleaned = ensure_min_header(normalize(raw_text), title="ChatMusician Generated")
        except Exception:
            x = raw_text.replace('\r\n', '\n').replace('\r', '\n')
            x = re.sub(r'[\x00-\x08\x0b-\x1f\x7f]+', '\n', x)
            x = re.sub(r'\n{2,}', '\n', x)
            cleaned = '\n'.join(ln.rstrip() for ln in x.split('\n') if ln.strip())

        clean_path = self.output_path + ".abc"
        with open(clean_path, 'w', encoding='utf-8', newline='\n') as f:
            f.write(cleaned)

class CustomXMLConverter:
    """XML Converter."""
    def __init__(self, output_path: str):
        self.output_path = output_path

    def on_start(self, metadata: Dict[str, Any]) -> None:
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)

    def on_chunk(self, chunk) -> None:
        pass

    def on_end(self) -> None:
        try:
            import sys
            out_dir = os.path.dirname(self.output_path)
            base = self.output_path[:-4] if self.output_path.endswith(".xml") else self.output_path
            abc_path = base + ".abc"
            if not os.path.exists(abc_path):
                raise FileNotFoundError(f"Cleaned ABC not found: {abc_path}")

            cmd = [sys.executable, "-m", "composerito.utils.abc2xml", "-o", out_dir, abc_path]
            subprocess.run(cmd, check=True, capture_output=True)

            produced_xml = os.path.join(out_dir, os.path.splitext(os.path.basename(abc_path))[0] + ".xml")
            if produced_xml != self.output_path and os.path.exists(produced_xml):
                try:
                    os.replace(produced_xml, self.output_path)
                except Exception:
                    shutil.copyfile(produced_xml, self.output_path)
                    os.remove(produced_xml)
        except Exception as e:
            print(f"[WARN] XML conversion failed: {e}")

# ========= Main logic =========
@torch.inference_mode()
def run_chatmusician_combo_steering(
    model_path: str,
    vectors_path: str,
    prompts_path: str,
    output_root: str,
    steering_combos: List[str],
    alphas: List[float],
    layer: int,
    strength: float = 1.0,
    max_new: int = 1024,
    seed: Optional[int] = None,
    samples_per_group: int = 1,
    use_cache: bool = True,
) -> None:
    """
    Run ChatMusician combo steering experiment.
    """
    run_ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    print(f"Run timestamp: {run_ts}")

    # Load model
    cm = get_model(model_path)
    device_str = str(next(cm.model.parameters()).device)

    # Load vectors
    blob = load_vectors_blob(vectors_path)
    layer_key = f"layer{layer}"

    # Build combo vectors
    combo_vecs: Dict[str, Tuple[torch.Tensor, str]] = {}
    for combo in steering_combos:
        try:
            v, combo_tag = build_combo_vector_cached(blob, layer_key, combo)
            combo_vecs[combo] = (v, combo_tag)
            print(f"✓ Built combo vector: {combo_tag}")
        except Exception as e:
            print(f"[WARN] Skip combo '{combo}': {e}")

    # Load prompts
    prompts = parse_prompts_file(prompts_path)
    print(f"Loaded {len(prompts)} prompts")

    # Generate
    for prompt_text in prompts:
        prompt_composer = extract_composer_from_prompt(prompt_text)
        print(f"\n=== Prompt composer: {prompt_composer} ===")

        for combo in steering_combos:
            if combo not in combo_vecs:
                continue
            steer_vec, combo_tag = combo_vecs[combo]

            for alpha in alphas:
                for sample_idx in range(samples_per_group):
                    print(f"  Generating sample {sample_idx + 1}/{samples_per_group} for combo: {combo_tag} (alpha={alpha})")
                    
                    out_dir = _make_dirs(
                        output_root, run_ts, prompt_composer, combo_tag,
                        alpha, strength, max_new, layer, sample_idx
                    )

                    # PID file
                    with open(os.path.join(out_dir, "pid.txt"), "w") as f:
                        f.write(str(os.getpid()))

                    # Install activation addition
                    ctrl = install_activation_addition(
                        cm.model,
                        layer_idx=layer,
                        steer_vec=steer_vec,
                        alpha=alpha,
                        normalize="match",
                        position="last"
                    )

                    # Use different seed for each sample to ensure variety
                    current_seed = seed + sample_idx if seed is not None else None

                    gen_cfg = {
                        "temperature": 0.2,
                        "top_k": 40,
                        "top_p": 0.9,
                        "repetition_penalty": 1.1,
                        "max_new_tokens": max_new,
                        "steering_strength": strength,
                        "eos_token_id": cm.tokenizer.eos_token_id,
                        "use_cache": use_cache,
                    }

                    # File naming with deduplication
                    base = f"generated_{prompt_composer}"
                    if current_seed is not None:
                        abc_file = os.path.join(out_dir, f"{base}_seed{current_seed}")
                    else:
                        abc_file = os.path.join(out_dir, base)
                        idx = 1
                        while os.path.exists(abc_file + ".abc"):
                            idx += 1
                            abc_file = os.path.join(out_dir, f"{base}_{idx:02d}")
                    xml_file = abc_file + ".xml"

                    consumers = [CustomABCWriter(abc_file), CustomXMLConverter(xml_file)]
                    orch = GenerationOrchestrator(consumers)
                    producer = create_producer_chatmusician(cm, prompt_text, ctrl, gen_cfg)

                    try:
                        meta = {
                            "composer": f"ChatMusician|{combo_tag}",
                            "prompt_composer": prompt_composer,
                            "combo": combo,
                            **gen_cfg,
                            "device": device_str
                        }
                        orch.run_generation(producer, meta)
                        print(f"    ✓ Sample {sample_idx + 1} generated successfully")
                    except Exception as e:
                        print(f"    ✗ Sample {sample_idx + 1} failed: {e}")
                    finally:
                        if hasattr(ctrl, "remove"):
                            try:
                                ctrl.remove()
                            except Exception:
                                pass

                    # Save metadata
                    try:
                        with open(os.path.join(out_dir, "gen_meta.json"), "w") as jf:
                            json.dump({
                                "run_ts": run_ts,
                                "prompt": {"composer": prompt_composer, "text": prompt_text},
                                "steering": {"combo": combo, "combo_tag": combo_tag, "layer": layer, "alpha": float(alpha)},
                                "vectors_file": vectors_path,
                                "sample_index": sample_idx,
                                "total_samples": samples_per_group,
                            }, jf, ensure_ascii=False, indent=2)
                    except Exception as e:
                        print(f"[WARN] Failed to write meta: {e}")

    print("\n✅ All done")

# ========= CLI =========
def main():
    ap = argparse.ArgumentParser("ChatMusician combo steering")
    ap.add_argument("--model", type=str, default="/deepfreeze/xunyijiang/models/ChatMusician")
    ap.add_argument("--vectors", type=str, required=True, help="Path to steering vectors .pt file")
    ap.add_argument("--layer", type=int, required=True, help="Injection layer index")
    ap.add_argument("--prompts-path", type=str, required=True, help="Path to prompts.txt")
    ap.add_argument("--output-root", type=str, required=True, help="Root output directory")
    ap.add_argument("--steering-combos", nargs="+", required=True,
                    help="Composer combos like 'Bach+Beethoven' or 'Bach:0.7+Beethoven:0.3'")
    ap.add_argument("--alphas", nargs="+", type=float, required=True, help="Alpha values")
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--samples-per-group", type=int, default=1, help="Number of samples to generate per configuration (default: 1)")
    ap.add_argument("--use-cache", action="store_true", default=True, help="Use KV cache for faster generation (default: True)")
    args = ap.parse_args()

    run_chatmusician_combo_steering(
        model_path=args.model,
        vectors_path=args.vectors,
        prompts_path=args.prompts_path,
        output_root=args.output_root,
        steering_combos=args.steering_combos,
        alphas=args.alphas,
        layer=args.layer,
        strength=args.strength,
        max_new=args.max_new,
        seed=args.seed,
        samples_per_group=args.samples_per_group,
        use_cache=args.use_cache,
    )

if __name__ == "__main__":
    main()
