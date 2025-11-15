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
from composervector.steer.generation import (
    GenerationOrchestrator, TextPrinter, AudioWriter, ABCWriter, XMLConverter, create_producer
)
from composervector.utils.metadata import MetadataLogger
from composervector.models.notagen_config import *
from composervector.models.notagen import NotaGenLMHeadModel, Patchilizer
from transformers import GPT2Config

# ========= minimal cache globals =========
_model = None
_patchilizer = None
_device = None

# NEW: caches to avoid recomputation
_COMPOSER_VEC_CACHE: Dict[Tuple[str, str, bool], torch.Tensor] = {}
_COMBO_VEC_CACHE: Dict[Tuple[str, str, bool], torch.Tensor] = {}
_PROMPT_PATCH_CACHE: Dict[Tuple[str, str, str], torch.Tensor] = {}

def get_device():
    global _device
    if _device is None:
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return _device

def combo_tag_from_spec(spec: str) -> str:
    """
    'Bach:0.3+Mozart:0.7' -> 'Bach-0.30__Mozart-0.70'
    只用安全字符 [A-Za-z0-9_.-]，其余替换为 '_'
    """
    pairs = parse_combo_spec(spec)  # -> List[(name, weight)]
    parts = []
    for name, w in pairs:
        name_s = re.sub(r'[^A-Za-z0-9_.-]+', '_', name.strip().replace(' ', '_'))
        parts.append(f"{name_s}-{w:.2f}")        # 固定两位小数以保证稳定
    tag = "__".join(parts)
    tag = re.sub(r'[^A-Za-z0-9_.-]+', '_', tag)
    return tag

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
    return [f"%{composer}\n", f"%{era}\n", f"%{genre}\n", "%end\n"]

def _prompt_to_patches(lines: List[str]) -> torch.Tensor:
    """Make a (1, T) tensor input like inference.py, with cache."""
    key = tuple([ln.strip() for ln in lines])  # (composer, era, genre, end)
    # map back to (era, composer, genre) cache key if needed
    cache_key = None
    if len(key) == 4:
        cache_key = (key[1].lstrip("%"), key[0].lstrip("%"), key[2].lstrip("%"))  # (era,composer,genre) but swapped
        # Actually we want (era, composer, genre)
        cache_key = (key[1].lstrip("%"), key[0].lstrip("%"), key[2].lstrip("%"))
    if cache_key and cache_key in _PROMPT_PATCH_CACHE:
        return _PROMPT_PATCH_CACHE[cache_key]

    patchilizer = get_patchilizer()
    device = get_device()
    bos_patch = [patchilizer.bos_token_id] * (PATCH_SIZE - 1) + [patchilizer.eos_token_id]
    prompt_patches = patchilizer.patchilize_metadata(lines)
    prompt_patches = [
        [ord(c) for c in patch] + [patchilizer.special_token_id] * (PATCH_SIZE - len(patch))
        for patch in prompt_patches
    ]
    prompt_patches.insert(0, bos_patch)
    t = torch.tensor(prompt_patches, device=device).reshape(1, -1)
    if cache_key:
        _PROMPT_PATCH_CACHE[cache_key] = t
    return t

# ========= IO layout helper =========
def _make_dirs(output_root: str, run_ts: str, prompt_composer: str, steer_name: str, coeff: float, genre: str, sample_idx: int = 0) -> str:
    cdir = f"composer={prompt_composer}"
    idir = f"instrumental_{genre}"
    sdir = f"steer_by_{steer_name.replace(' ', '_')}"
    kdir = f"{coeff:.3f}"
    sample_dir = f"sample_{sample_idx:03d}" if sample_idx > 0 else "sample_000"
    out_dir = os.path.join(output_root, run_ts, cdir, idir, sdir, kdir, sample_dir)
    os.makedirs(out_dir, exist_ok=True)
    return out_dir

# ========= embeddings loading & vector building =========
def load_embeddings_blob(embedding_path: str) -> Dict[str, Any]:
    data = torch.load(embedding_path, map_location="cpu")
    if not isinstance(data, dict):
        raise ValueError(f"Bad embedding file: {embedding_path}")
    return data

def _resolve_layer_key(layers: Dict[str, Any], layer: Optional[int]) -> str:
    if layer is None:
        ids = sorted(int(k.replace("layer", "")) for k in layers.keys() if k.startswith("layer"))
        if not ids: raise ValueError("No layer* keys in embeddings blob.")
        return f"layer{ids[-1]}"
    return f"layer{layer}"

def _fuzzy_pick_composer(available: List[str], name: str) -> Optional[str]:
    low = name.lower()
    for k in available:
        if k.lower() == low: return k
    for k in available:
        if k.lower().startswith(low): return k
    for k in available:
        if low in k.lower(): return k
    return None

def _mean_piece_vector(piece_map: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Compute mean of piece vectors, handling different tensor types safely."""
    vs = []
    for t in piece_map.values():
        # Handle different tensor types safely
        if isinstance(t, torch.Tensor):
            t_processed = t.detach().cpu().float().view(-1)
        else:
            # Handle non-tensor data
            t_processed = torch.tensor(t, dtype=torch.float32).view(-1)
        vs.append(t_processed)
    
    if not vs:
        raise ValueError("No valid tensors found in piece_map")
    
    return torch.stack(vs, 0).mean(0)

# NEW: normalize layers view once (supports text embedding layout or normal layout)
def _extract_layers_view(blob: Dict[str, Any], use_text_embedding: bool) -> Dict[str, Dict[str, Dict[str, torch.Tensor]]]:
    """
    Returns a normalized view:
      layers_view['layerX'][composer_name][piece_name] = Tensor
    """
    if use_text_embedding:
        ce = blob.get("composer_prompt", {})
        if not ce:
            raise ValueError("use_text_embedding=True but 'composer_prompt' missing in embedding blob.")
        # this layout already like ce[composer]['layerX'] = tensor
        # adapt to layers_view
        layers_view: Dict[str, Dict[str, Dict[str, torch.Tensor]]] = {}
        for comp, layer_map in ce.items():
            for lk, vec in layer_map.items():
                if not lk.startswith("layer"): 
                    continue
                layers_view.setdefault(lk, {}).setdefault(comp, {})[f"%{comp}"] = vec
        return layers_view
    else:
        layers = blob.get("layers", {})
        if not layers:
            raise ValueError("Embedding blob missing 'layers' key.")
        return layers

# NEW: cached composer mean vector
def _get_composer_mean_vec(layers_view: Dict[str, Any], layer_key: str, composer: str, device: torch.device, use_text_embedding: bool) -> torch.Tensor:
    cache_key = (layer_key, composer, use_text_embedding)
    if cache_key in _COMPOSER_VEC_CACHE:
        return _COMPOSER_VEC_CACHE[cache_key]
    
    # get composer data
    layer_data = layers_view.get(layer_key, {})
    if composer not in layer_data:
        available_composers = list(layer_data.keys())
        raise ValueError(f"No composer data found for '{composer}' in layer '{layer_key}'. Available: {available_composers}")

    composer_data = layer_data[composer]
    
    # Handle different data structures
    if isinstance(composer_data, torch.Tensor):
        # Direct tensor - this is the mean embedding for the composer
        v = composer_data.detach().cpu().float().view(-1)
    elif isinstance(composer_data, dict):
        # Dictionary of pieces - need to compute mean or select specific piece
        # Use mean of all pieces for this composer
        vecs = [t.detach().cpu().float().view(-1) for t in composer_data.values()]
        if len(vecs) == 0:
            raise ValueError(f"No valid tensors found for composer '{composer}' in layer '{layer_key}'.")
        v = torch.stack(vecs, 0).mean(0)
    else:
        raise ValueError(f"Unexpected data type for composer '{composer}' in layer '{layer_key}': {type(composer_data)}")
    
    v = v.to(device)
    v = torch.nn.functional.normalize(v, dim=0)
    _COMPOSER_VEC_CACHE[cache_key] = v
    return v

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

# NEW: cached combo vector
def build_combo_vector_cached(layers_view: Dict[str, Any], layer_key: str, combo_spec: str, device: torch.device, use_text_embedding: bool) -> Tuple[torch.Tensor, str]:
    cache_key = (layer_key, combo_spec, use_text_embedding)
    if cache_key in _COMBO_VEC_CACHE:
        return _COMBO_VEC_CACHE[cache_key], "+".join([p[0] for p in parse_combo_spec(combo_spec)])
    pairs = parse_combo_spec(combo_spec)
    vec = None
    used_names = []
    for name, w in pairs:
        v_i = _get_composer_mean_vec(layers_view, layer_key, name, device, use_text_embedding)
        vec = v_i * w if vec is None else (vec + v_i * w)
        used_names.append(name)
    vec = torch.nn.functional.normalize(vec, dim=0)
    combo_name = "+".join(used_names)
    _COMBO_VEC_CACHE[cache_key] = vec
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
    abc_protected: bool = True,
    use_cache: bool = True,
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
        "max_length": 128 * PATCH_SIZE,
        "max_time": 20 * 60,
        "genre": genre,
        "abc_protected": abc_protected,
        "use_cache": use_cache
    }

class CustomABCWriter:
    """ABC Writer that saves both raw and cleaned ABC, cleaned goes to output_path."""

    def __init__(self, output_path: str):
        self.output_path = output_path
        self.full_content = []

    def on_start(self, metadata: Dict[str, Any]) -> None:
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        print(f"Custom ABC writer initialized: {self.output_path}")
        self.full_content = []

    def on_chunk(self, chunk) -> None:
        if chunk.tokens_added:
            chars = ''.join(chr(token) for token in chunk.tokens_added if token < 128)
            self.full_content.append(chars)

    def on_end(self) -> None:
        raw_text = ''.join(self.full_content)
        raw_path = self.output_path + "_raw.abc"
        with open(raw_path, 'w', encoding='utf-8', newline='\n') as f:
            f.write(raw_text)
        print(f"ABC raw file saved: {raw_path}")
        try:
            from composervector.utils.clean_abc import normalize, ensure_min_header
            cleaned = ensure_min_header(normalize(raw_text), title=self.output_path)
        except Exception:
            import re
            x = raw_text.replace('\r\n', '\n').replace('\r', '\n')
            x = re.sub(r'[\x00-\x08\x0b-\x1f\x7f]+', '\n', x)
            x = re.sub(r'\n{2,}', '\n', x)
            cleaned = '\n'.join(ln.rstrip() for ln in x.split('\n') if ln.strip())
        clean_path = self.output_path + ".abc"
        with open(clean_path, 'w', encoding='utf-8', newline='\n') as f:
            f.write(cleaned)
        print(f"ABC cleaned file saved: {clean_path}")

class CustomXMLConverter:
    """XML Converter that saves to a specific directory instead of using paths.py logic."""
    def __init__(self, output_path: str):
        self.output_path = output_path
        self.full_content = []

    def on_start(self, metadata: Dict[str, Any]) -> None:
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        print(f"Custom XML converter initialized: {self.output_path}")
        self.full_content = []

    def on_chunk(self, chunk) -> None:
        pass

    def on_end(self) -> None:
        try:
            import subprocess, sys, shutil
            out_dir = os.path.dirname(self.output_path)
            base = self.output_path[:-4] if self.output_path.endswith(".xml") else self.output_path
            abc_path = base + ".abc"
            if not os.path.exists(abc_path):
                raise FileNotFoundError(f"Cleaned ABC not found: {abc_path}")
            cmd = [sys.executable, "-m", "composervector.utils.abc2xml", "-o", out_dir, abc_path]
            print(f"[XMLConverter] Running: {' '.join(cmd)}")
            subprocess.run(cmd, check=True)
            produced_xml = os.path.join(out_dir, os.path.splitext(os.path.basename(abc_path))[0] + ".xml")
            if produced_xml != self.output_path and os.path.exists(produced_xml):
                try:
                    os.replace(produced_xml, self.output_path)
                except Exception:
                    shutil.copyfile(produced_xml, self.output_path)
                    os.remove(produced_xml)
            if os.path.exists(self.output_path):
                print(f"XML file saved: {self.output_path}")
            else:
                print(f"[WARN] XML not found at expected path: {self.output_path}")
        except Exception as e:
            print(f"Error converting ABC to XML via CLI: {e}")
            import traceback
            traceback.print_exc()

# ========= the only entrypoint you asked for =========
@torch.inference_mode()
def run_cross_composer_steering(
    embedding_path: str,
    prompts_path: str,
    output_root: str,
    steering_combos: List[str],      # e.g., ["Bach+Beethoven", "Mozart:0.3+Ravel:0.7", ...]
    strengths: List[float],
    layer: Optional[int] = None,
    seconds: int = 30,
    consumers: Optional[List[str]] = None,
    seed: Optional[int] = None,
    abc_protected: bool = True,
    use_text_embedding: bool = False,
    samples_per_group: int = 1,
    use_cache: bool = True,
) -> None:
    """
    For each prompt (era, composer, genre) in prompts.txt, and each combo in steering_combos:
      - Build combo steering vector from embeddings (mean per composer, then weighted sum, then L2 norm) [CACHED]
      - Generate `samples_per_group` samples at each coefficient in strengths
      - Save ABC/XML into structured folders with sample subdirectories
    """
    # --- helper: tag with weights, safe for folders ---
    def _combo_tag_from_spec(spec: str) -> str:
        pairs = parse_combo_spec(spec)  # List[(name, weight)]
        parts = []
        for name, w in pairs:
            name_s = re.sub(r'[^A-Za-z0-9_.-]+', '_', name.strip().replace(' ', '_'))
            parts.append(f"{name_s}-{w:.2f}")
        tag = "__".join(parts)
        tag = re.sub(r'[^A-Za-z0-9_.-]+', '_', tag)
        return tag

    # init
    run_ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    device = get_device()
    model = get_model()
    patchilizer = get_patchilizer()
    blob = load_embeddings_blob(embedding_path)
    layers_view = _extract_layers_view(blob, use_text_embedding)
    layer_key = _resolve_layer_key(layers_view, layer)

    # prompts
    prompt_triplets = parse_prompts_file(prompts_path)
    prompt_lines = {trip: prompt_lines_from_triplet(*trip) for trip in prompt_triplets}

    # combos -> map spec -> (vector, combo_tag)
    combo_vecs: Dict[str, Tuple[torch.Tensor, str]] = {}
    for combo in steering_combos:
        try:
            v, _ = build_combo_vector_cached(layers_view, layer_key, combo, device, use_text_embedding)
            if v.dim() != 1 or v.numel() != HIDDEN_SIZE:
                raise ValueError(f"Bad steering vector shape {tuple(v.shape)}; expected ({HIDDEN_SIZE},)")
            combo_tag = _combo_tag_from_spec(combo)        # <<< 带权重的目录名
            combo_vecs[combo] = (v, combo_tag)
        except Exception as e:
            print(f"[WARN] skip combo '{combo}': {e}")

    for era, prompt_composer, genre in prompt_triplets:
        lines = prompt_lines[(era, prompt_composer, genre)]
        try:
            input_patches = _prompt_to_patches(lines)
        except Exception as e:
            print(f"[WARN] prompt patchilize failed for {prompt_composer}/{genre}: {e}")
            continue

        for combo in steering_combos:
            if combo not in combo_vecs:
                continue
            steer_vec, combo_tag = combo_vecs[combo]       # <<< 用 combo_tag，不再计算 combo_name

            for coeff in strengths:
                for sample_idx in range(samples_per_group):
                    print(f"Generating sample {sample_idx + 1}/{samples_per_group} for {prompt_composer} -> {combo_tag} (coeff={coeff})")
                    
                    # 用 combo_tag（含权重）作为 steer_by_* 的目录名，增加 sample_idx
                    out_dir = _make_dirs(output_root, run_ts, prompt_composer, combo_tag, coeff, genre, sample_idx)

                    # Use different seed for each sample to ensure variety
                    current_seed = seed + sample_idx if seed is not None else None

                    # 文件名去重：带 seed 或自增索引
                    base = f"generated_{prompt_composer}_{genre}"
                    if current_seed is not None:
                        abc_file = os.path.join(out_dir, f"{base}_seed{current_seed}")
                    else:
                        abc_file = os.path.join(out_dir, base)
                        idx = 1
                        while os.path.exists(abc_file + ".abc") or os.path.exists(abc_file + "_raw.abc"):
                            idx += 1
                            abc_file = os.path.join(out_dir, f"{base}_{idx:02d}")
                    xml_file = abc_file + ".xml"

                    gen_cfg = create_generation_config(
                        composer=prompt_composer,
                        seconds=seconds,
                        steering_strength=float(coeff),
                        steering_vector=steer_vec,
                        seed=current_seed,
                        consumers=["abc", "xml"] if consumers is None else consumers,
                        genre=genre,
                        abc_protected=abc_protected,
                        use_cache=use_cache
                    )

                    consumer_objs = [CustomABCWriter(abc_file), CustomXMLConverter(xml_file)]
                    orch = GenerationOrchestrator(consumer_objs)

                    try:
                        producer = create_producer(model, patchilizer, input_patches, gen_cfg)
                        orch.run_generation(producer, gen_cfg)
                        print(f"✓ Sample {sample_idx + 1} generated successfully")
                    except Exception as e:
                        print(f"[ERROR] Generation failed for sample {sample_idx + 1}: prompt='{prompt_composer}', combo='{combo_tag}', coef={coeff} | {e}")
                        continue

                    # Save config + meta (without vector tensor)
                    cfg_path = os.path.join(out_dir, "config.json")
                    cfg_to_save = dict(gen_cfg); cfg_to_save.pop("steering_vector", None)
                    with open(cfg_path, "w", encoding="utf-8") as jf:
                        json.dump(cfg_to_save, jf, ensure_ascii=False, indent=2)

                    meta = {
                        "run_ts": run_ts,
                        "prompt": {"era": era, "composer": prompt_composer, "genre": genre},
                        "steering": {"combo": combo, "combo_tag": combo_tag, "layer": layer, "coeff": float(coeff)},
                        "embedding_file": embedding_path,
                        "sample_index": sample_idx,
                        "total_samples": samples_per_group,
                    }
                    with open(os.path.join(out_dir, "gen_meta.json"), "w", encoding="utf-8") as jf:
                        json.dump(meta, jf, ensure_ascii=False, indent=2)


# ========= CLI =========
def main():
    ap = argparse.ArgumentParser("Cross-composer steering with vector combinations (Bach+Beethoven).")
    ap.add_argument("--embedding-path", required=True, help="Path to embeddings .pth")
    ap.add_argument("--prompts-path",   required=True, help="Path to prompts.txt")
    ap.add_argument("--output-root",    required=True, help="Root output folder")
    ap.add_argument("--steering-combos", nargs="+", required=True,
                    help="Composer combos like 'Bach+Beethoven' or weighted 'Bach:0.7+Beethoven:0.3'")
    ap.add_argument("--strengths", nargs="+", type=float, required=True, help="List of coefficients")
    ap.add_argument("--layer", type=int, default=None, help="Layer index in embeddings (default: last)")
    ap.add_argument("--seconds", type=int, default=30)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--use-text-embedding", action="store_true", help="Use text-based embeddings if available")
    ap.add_argument("--abc-protected", action="store_true", help="Protect ABC syntax during generation")
    ap.add_argument("--samples-per-group", type=int, default=1, help="Number of samples to generate per configuration (default: 1)")
    ap.add_argument("--use-cache", action="store_true", default=True, help="Use KV cache for faster generation (default: True)")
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
        abc_protected=args.abc_protected,
        use_text_embedding=args.use_text_embedding,
        samples_per_group=args.samples_per_group,
        use_cache=args.use_cache
    )

if __name__ == "__main__":
    main()