import torch
import sys
import json 
from pathlib import Path
import re
import logging
import os
import time
import numpy as np
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple

# Use standardized paths
from composerito.steer.generation import GenerationOrchestrator, TextPrinter, AudioWriter, ABCWriter, XMLConverter, create_producer
from composerito.steer.activation_collector import ActivationCollector
from composerito.utils.metadata import MetadataLogger
from composerito.models.notagen_config import *
from composerito.models.notagen import NotaGenLMHeadModel, Patchilizer

# New imports for prompt and embedding handling
import shutil

from transformers import GPT2Config

# Global variables for lazy loading
_model = None
_patchilizer = None
_device = None

def get_device():
    """Get device, cached."""
    global _device
    if _device is None:
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return _device

def get_patchilizer():
    """Get patchilizer, cached."""
    global _patchilizer
    if _patchilizer is None:
        _patchilizer = Patchilizer()
    return _patchilizer

def get_model():
    """Load and cache model only when needed."""
    global _model
    if _model is None:
        print("Loading NotaGen model...")
        device = get_device()
        
        # Model configuration
        patch_config = GPT2Config(num_hidden_layers=PATCH_NUM_LAYERS,
                                  max_length=PATCH_LENGTH,
                                  max_position_embeddings=PATCH_LENGTH,
                                  n_embd=HIDDEN_SIZE,
                                  num_attention_heads=HIDDEN_SIZE // 64,
                                  vocab_size=1)
        byte_config = GPT2Config(num_hidden_layers=CHAR_NUM_LAYERS,
                                 max_length=PATCH_SIZE + 1,
                                 max_position_embeddings=PATCH_SIZE + 1,
                                 hidden_size=HIDDEN_SIZE,
                                 num_attention_heads=HIDDEN_SIZE // 64,
                                 vocab_size=128)

        _model = NotaGenLMHeadModel(encoder_config=patch_config, decoder_config=byte_config)
        checkpoint = torch.load(INFERENCE_WEIGHTS_PATH, map_location=device)
        _model.load_state_dict(checkpoint['model'])
        _model = _model.to(device)
        _model.eval()
        
        print(f"Model loaded with {sum(p.numel() for p in _model.parameters() if p.requires_grad):,} parameters")
    
    return _model

# Global counter for generation indexing
_generation_counter = 0

def get_next_generation_index() -> int:
    """Get next generation index for file naming."""
    global _generation_counter
    _generation_counter += 1
    return _generation_counter


# =========================
# FEATURE 1: steering vector
# =========================

def load_embeddings_blob(embedding_path: str) -> Dict[str, dict]:
    """
    Load the whole embeddings result dict saved by extract_activations_asap.py.
    Expected keys: 'meta', 'composer_prompt', 'layers' -> 'layer{i}' -> composer -> piece -> tensor
    """
    data = torch.load(embedding_path, map_location="cuda:0" if torch.cuda.is_available() else "cpu")
    if not isinstance(data, dict):
        raise ValueError(f"Unexpected embedding file structure at {embedding_path}")
    return data

def get_steering_vector_from_embeddings(
    blob: Dict[str, dict],
    composer: str,
    layer: Optional[int] = None,
    piece: Optional[str] = None,
    use_mean: bool = False,
    device: torch.device = torch.device("cpu"),
    use_text_embedding: bool = False
) -> torch.Tensor:
    """
    Retrieve a steering vector for `composer`.
    Options:
    - use_mean: if True, average over all pieces for that composer at layer
    - piece: if provided, use this specific piece with that composer
    - layer: if None, default to last encoder layer found in blob.
    """
    layers = {}
    if use_text_embedding:
        blob = blob.get("composer_prompt", {})
        composer_keys = list(blob.keys())
        # get layer keys
        layers_keys = [k for k in blob[composer_keys[0]] if k.startswith("layer")]
        for comp in blob:
            for layer_idx in layers_keys:
                layers[layer_idx] = layers.get(layer_idx, {})
                layers[layer_idx][comp] = {f'%{comp}': blob[comp][layer_idx]}
    else:
        layers = blob.get("layers", {})

    # default to last layer (max index)
    if layer is None:
        layer_ids = sorted(
            [int(k.replace("layer", "")) for k in layers.keys() if k.startswith("layer")]
        )
        if not layer_ids:
            raise ValueError("No layer keys of form 'layer{i}' in embeddings.")
        layer = layer_ids[-1]
        layer = f"layer{layer}"
    else:
        layer = f"layer{layer}"

    # get composer data
    layer_data = layers.get(layer, {})
    if composer not in layer_data:
        available_composers = list(layer_data.keys())
        raise ValueError(f"No composer data found for '{composer}' in layer '{layer}'. Available: {available_composers}")

    composer_data = layer_data[composer]
    
    # Handle different data structures
    if isinstance(composer_data, torch.Tensor):
        # Direct tensor - this is the mean embedding for the composer
        v = composer_data.detach().cpu().float().view(-1)
    elif isinstance(composer_data, dict):
        # Dictionary of pieces - need to compute mean or select specific piece
        if piece is not None and piece in composer_data:
            # Use specific piece
            v = composer_data[piece].detach().cpu().float().view(-1)
        else:
            # Use mean of all pieces for this composer
            vecs = [t.detach().cpu().float().view(-1) for t in composer_data.values()]
            if len(vecs) == 0:
                raise ValueError(f"No valid tensors found for composer '{composer}' in layer '{layer}'.")
            v = torch.stack(vecs, 0).mean(0)
    else:
        raise ValueError(f"Unexpected data type for composer '{composer}' in layer '{layer}': {type(composer_data)}")
    
    return v.to(device)

# ================================================
# FEATURE 2: parse prompts & cross-composer steering
# ================================================

def parse_prompts_file(prompts_path: str) -> List[Tuple[str, str, str]]:
    """
    Read prompts.txt lines like:
      Baroque_Handel, George Frideric_Orchestral
    Returns list of (era, composer, genre).
    Ignores empty and '#' comment lines.
    """
    out = []
    with open(prompts_path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue

            # Split by underscore to get parts
            parts = line.split("_")
            
            # Process each part: replace commas and spaces with underscores
            processed_parts = []
            for part in parts:
                processed_part = part.replace(",", "_").replace(" ", "_")
                processed_parts.append(processed_part)
            
            # Extract era, composer, genre from processed parts
            era = processed_parts[0] if len(processed_parts) >= 1 else "Unknown"
            composer = processed_parts[1] if len(processed_parts) >= 2 else "Unknown"
            genre = processed_parts[2] if len(processed_parts) >= 3 else "General"

            out.append((era, composer, genre))
    return out

def prompt_lines_from_triplet(era: str, composer: str, genre: str) -> List[str]:
    """Convert to NotaGen metadata prompt lines (each starts with %)."""
    return [f"%{era}\n", f"%{composer}\n", f"%{genre}\n", "%end\n"]

def _make_dirs(output_root: str, run_ts: str, prompt_composer: str, steer_composer: str, coeff: float, genre: str, sample_idx: int = 0) -> str:
    cdir = f"composer={prompt_composer}"
    idir = f"instrumental_{genre}"
    sdir = f"steer_by_{steer_composer.replace(' ', '_')}"
    kdir = f"{coeff:.3f}"
    sample_dir = f"sample_{sample_idx:03d}" if sample_idx > 0 else "sample_000"
    out_dir = os.path.join(output_root, run_ts, cdir, idir, sdir, kdir, sample_dir)
    os.makedirs(out_dir, exist_ok=True)
    return out_dir

def _prompt_to_patches(lines: List[str]) -> torch.Tensor:
    """
    Turn metadata lines into patch tokens following the original inference.py pattern.
    Returns 2D tensor (1, T) ready for the producer.
    """
    patchilizer = get_patchilizer()
    device = get_device()
    
    # Use the same BOS patch pattern as inference.py
    bos_patch = [patchilizer.bos_token_id] * (PATCH_SIZE - 1) + [patchilizer.eos_token_id]
    
    # Convert lines to prompt patches using patchilizer
    prompt_patches = patchilizer.patchilize_metadata(lines)
    
    # Convert patches to character ordinals and pad, following inference.py
    prompt_patches = [[ord(c) for c in patch] + [patchilizer.special_token_id] * (PATCH_SIZE - len(patch)) 
                     for patch in prompt_patches]
    
    # Insert BOS patch at the beginning
    prompt_patches.insert(0, bos_patch)
    
    # Convert to tensor and reshape to 2D (1, T)
    input_patches = torch.tensor(prompt_patches, device=device).reshape(1, -1)
    
    return input_patches


class CustomABCWriter:
    """ABC Writer that saves both raw and cleaned ABC, cleaned goes to output_path."""

    def __init__(self, output_path: str):
        self.output_path = output_path  # 注意：这是“基名”，不带扩展名（你现有代码就是这样用的）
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
        # 1) 拼接原始流
        raw_text = ''.join(self.full_content)

        # 2) 保存 RAW
        raw_path = self.output_path + "_raw.abc"
        with open(raw_path, 'w', encoding='utf-8', newline='\n') as f:
            f.write(raw_text)
        print(f"ABC raw file saved: {raw_path}")

        # 3) 清洗并保存 CLEANED（与 CLI clean_abc 行为保持一致）
        try:
            from composerito.utils.clean_abc import normalize, ensure_min_header
            cleaned = ensure_min_header(normalize(raw_text), title=self.output_path)
        except Exception:
            # 兜底：若 clean_abc 不可用，就退化为去控制字节+去空行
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
        self.full_content = []  # 不再使用，但保持不改签名

    def on_start(self, metadata: Dict[str, Any]) -> None:
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        print(f"Custom XML converter initialized: {self.output_path}")
        self.full_content = []

    def on_chunk(self, chunk) -> None:
        # 不需要流式拼接，留空即可（保持接口）
        pass

    def on_end(self) -> None:
        # 只在这里一次性做转换：读取已落盘的 CLEANED ABC，调用 CLI 生成 XML
        try:
            import subprocess, sys, shutil

            out_dir = os.path.dirname(self.output_path)
            base = self.output_path[:-4] if self.output_path.endswith(".xml") else self.output_path
            # 你的 ABCWriter 刚刚生成的清洗文件：<base>.abc
            abc_path = base + ".abc"
            if not os.path.exists(abc_path):
                raise FileNotFoundError(f"Cleaned ABC not found: {abc_path}")

            cmd = [sys.executable, "-m", "composerito.utils.abc2xml", "-o", out_dir, abc_path]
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

def run_cross_composer_steering(
    embedding_path: str,
    prompts_path: str,
    output_root: str,
    steering_composers: List[str],
    strengths: List[float],
    layer: Optional[int] = None,
    use_mean: bool = True,
    seconds: int = 30,
    consumers: Optional[List[str]] = None,
    seed: Optional[int] = None,
    use_text_embedding: bool = False,
    abc_protected: bool = True,
    samples_per_group: int = 1
) -> None:
    """
    For each prompt (converted to %lines), generate music while steering with vectors from
    `steering_composers` at the given `strengths`, saving under:
      <output_root>/<timestamp>/composer=<prompt_composer>/instrumental_<genre>/steer_by_<steer_composer>/<coefficient>/sample_<idx>/
    Generates `samples_per_group` samples for each configuration.
    Saves both output.abc and output.xml.
    """
    run_ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    blob = load_embeddings_blob(embedding_path)
    prompt_triplets = parse_prompts_file(prompts_path)

    for era, prompt_composer, genre in prompt_triplets:
        lines = prompt_lines_from_triplet(era, prompt_composer, genre)

        for steer_composer in steering_composers:
            try:
                steer_vec = get_steering_vector_from_embeddings(
                    blob,
                    composer=steer_composer,
                    layer=layer,
                    piece=None,
                    use_mean=use_mean,
                    device=get_device(),
                    use_text_embedding=use_text_embedding
                )
                print(f"Steering vector for {steer_composer}: {steer_vec}")
                if steer_vec.dim() != 1:
                    steer_vec = steer_vec.reshape(-1)
                if steer_vec.numel() != HIDDEN_SIZE:
                    raise ValueError(f"Steering vector has {steer_vec.numel()} dims, expected {HIDDEN_SIZE}. "
                                   f"Check you're using the encoder-layer embedding.")
            except Exception as e:
                print(f"[WARN] skip steer '{steer_composer}': {e}")
                continue

            for coeff in strengths:
                for sample_idx in range(samples_per_group):
                    print(f"Generating sample {sample_idx + 1}/{samples_per_group} for {prompt_composer} -> {steer_composer} (coeff={coeff})")
                    
                    out_dir = _make_dirs(output_root, run_ts, prompt_composer, steer_composer, coeff, genre, sample_idx)

                    # Use different seed for each sample to ensure variety
                    current_seed = seed + sample_idx if seed is not None else None

                    gen_cfg = create_generation_config(
                        composer=prompt_composer,
                        seconds=seconds,
                        steering_strength=float(coeff),
                        steering_vector=steer_vec,
                        consumers=["abc", "xml"] if consumers is None else consumers,
                        seed=current_seed,
                        abc_protected=abc_protected,
                        use_cache=True  # 默认启用KV缓存
                    )

                    # Create custom consumers that save directly in out_dir
                    abc_file = os.path.join(out_dir, f"generated_{prompt_composer}_{genre}")
                    xml_file = os.path.join(out_dir, f"generated_{prompt_composer}_{genre}.xml")
                    
                    consumer_objs = [
                        CustomABCWriter(abc_file),
                        CustomXMLConverter(xml_file),
                    ]

                    # orchestrate
                    orch = GenerationOrchestrator(consumer_objs)

                    try:
                        input_patches_2d = _prompt_to_patches(lines)
                        model = get_model()
                        patchilizer = get_patchilizer()
                        producer = create_producer(model, patchilizer, input_patches_2d, gen_cfg)
                        orch.run_generation(producer, gen_cfg)
                        print(f"✓ Sample {sample_idx + 1} generated successfully")
                    except Exception as e:
                        print(f"[ERROR] Generation failed for sample {sample_idx + 1} '{prompt_composer}' steered by '{steer_composer}' "
                              f"(coeff={coeff}): {e}")
                        continue

                    # Save config and metadata alongside outputs in out_dir
                    config_path = os.path.join(out_dir, "config.json")
                    cfg_to_save = dict(gen_cfg)
                    # no need to save steering vector
                    cfg_to_save.pop("steering_vector", None)
                    with open(config_path, "w", encoding="utf-8") as jf:
                        json.dump(cfg_to_save, jf, ensure_ascii=False, indent=2)

                    meta_path = os.path.join(out_dir, "gen_meta.json")
                    with open(meta_path, "w", encoding="utf-8") as jf:
                        json.dump({
                            "run_ts": run_ts,
                            "prompt": {"era": era, "composer": prompt_composer, "genre": genre},
                            "steering": {"composer": steer_composer,
                                         "layer": layer,
                                         "use_mean": use_mean,
                                         "coeff": float(coeff)},
                            "embedding_file": embedding_path,
                            "sample_index": sample_idx,
                            "total_samples": samples_per_group,
                        }, jf, ensure_ascii=False, indent=2)


def extract_steering_vector(abc_file: str) -> torch.Tensor:
    """
    Extract steering vector from ABC file using clean activation hooks.
    """
    print(f"Extracting steering vector from {abc_file}")
    
    model = get_model()
    patchilizer = get_patchilizer()
    device = get_device()

    # Read ABC file
    with open(abc_file, 'r') as f:
        abc_content = f.read()

    # Convert to patches
    abc_patches = patchilizer.encode_generate(abc_content)
    abc_patches = [item for sublist in abc_patches for item in sublist]

    print(f"Original data length: {len(abc_patches)}")
    
    # Ensure the data length is divisible by PATCH_SIZE
    remainder = len(abc_patches) % PATCH_SIZE
    if remainder != 0:
        padding_needed = PATCH_SIZE - remainder
        pad_token = getattr(patchilizer, 'special_token_id', 0)
        abc_patches.extend([pad_token] * padding_needed)
        print(f"Padded data length: {len(abc_patches)} (added {padding_needed} padding tokens)")

    abc_patches = torch.tensor([abc_patches], device=device)
    abc_patches = abc_patches.reshape(1, -1, PATCH_SIZE)

    print(f"ABC music converted to {abc_patches.shape[1]} patches")
    
    # Extract features using patch-level decoder
    with torch.no_grad():
        encoded_patches = model.patch_level_decoder(abc_patches)["last_hidden_state"]
        steering_vector = encoded_patches[0, -1, :].cpu()  # Last patch as steering vector
    
    print(f"Steering vector extracted: shape {steering_vector.shape}")
    return steering_vector


def create_generation_config(
    composer: str,
    seconds: int = 30,
    top_k: int = TOP_K,
    top_p: float = TOP_P,
    temperature: float = TEMPERATURE,
    steering_strength: float = 0.0,
    steering_vector: Optional[torch.Tensor] = None,
    seed: Optional[int] = None,
    consumers: List[str] = None,
    abc_protected: bool = True,
    max_new_patches: Optional[int] = 128,
    use_cache: bool = True
) -> Dict[str, Any]:
    """Create generation configuration dictionary."""
    if consumers is None:
        consumers = ["text", "abc", "xml", "activations"]  # Default consumers with ABC and XML output
    
    return {
        "composer": composer,
        "seconds": seconds,
        "top_k": top_k,
        "top_p": top_p,
        "temperature": temperature,
        "steering_strength": steering_strength,
        "steering_vector": steering_vector,
        "seed": seed,
        "consumers": consumers,
        "patch_size": PATCH_SIZE,
        "max_length": max_new_patches * PATCH_SIZE,
        "max_time": 20 * 60,  # 20 minutes max
        "abc_protected": abc_protected,
        "use_cache": use_cache
    }


def run_clean_generation(
    prompt_lines: List[str],
    run_ts: str,
    generation_config: Dict[str, Any]
) -> bool:
    """
    Run generation using the clean Producer/Consumer architecture.
    """
    composer = generation_config["composer"]
    consumers_list = generation_config["consumers"]
    generation_index = get_next_generation_index()
    
    model = get_model()
    patchilizer = get_patchilizer()
    device = get_device()
    
    print(f"Starting generation #{generation_index} for {composer} with consumers: {consumers_list}")
    
    # Initialize metadata logger
    model_info = {
        "name": "NotaGen",
        "checkpoint": INFERENCE_WEIGHTS_PATH,
        "num_layers": PATCH_NUM_LAYERS,
        "hidden_size": HIDDEN_SIZE,
        "patch_size": PATCH_SIZE
    }
    
    metadata_logger = MetadataLogger(composer, run_ts)
    metadata_logger.initialize_metadata(model_info, generation_config, str(device))
    
    # Log the input
    prompt_str = ''.join(prompt_lines)
    metadata_logger.log_input(
        prompt=prompt_str,
        seconds=generation_config["seconds"],
        seed=generation_config.get("seed"),
        notes={"steering_strength": generation_config["steering_strength"]},

    )
    genre=generation_config.get("genre")
    # Create consumers
    consumers = []

    if "text" in consumers_list:
        consumers.append(TextPrinter(enabled=True))

    if "audio" in consumers_list:
        consumers.append(AudioWriter(enabled=True))

    # Always save under output_root (or subdirectory)
    if "abc" in consumers_list:
        consumers.append(ABCWriter(
            enabled=True,
            composer=composer,
            run_ts=run_ts,
            genre=genre,
            generation_index=generation_index
        ))

    if "xml" in consumers_list:
        consumers.append(XMLConverter(
            enabled=True,
            composer=composer,
            run_ts=run_ts,
            genre=genre,
            generation_index=generation_index
        ))

    if "activations" in consumers_list:
        activation_collector = ActivationCollector(
            model=model,
            run_ts=run_ts,
            composer=composer,
            enabled=True
        )
        consumers.append(activation_collector)

    # Create orchestrator
    orchestrator = GenerationOrchestrator(consumers)
    
    # Prepare input patches using the same method as inference.py
    input_patches = _prompt_to_patches(prompt_lines)   # shape: (1, T) ready for producer
    
    # Run generation
    generation_start = time.time()
    success = False
    
    try:
        # Create producer
        producer = create_producer(model, patchilizer, input_patches, generation_config)
        
        # Run orchestrated generation
        orchestrator.run_generation(producer, generation_config)
        
        success = True
        
    except Exception as e:
        print(f"Generation failed: {e}")
        success = False
    
    # Finalize metadata
    generation_duration = time.time() - generation_start
    metadata_logger.finalize_metadata(generation_duration, success)
    
    return success


def safe_normalize_probs(probs):
    """Safely normalize probabilities to avoid NaN/inf issues."""
    epsilon = 1e-12
    probs = np.array(probs, dtype=np.float64)
    probs = np.where(np.isnan(probs) | (probs < 0), 0, probs)
    probs = probs + epsilon
    s = probs.sum()
    if s > 0:
        probs = probs / s
    else:
        probs = np.zeros_like(probs)
        probs[0] = 1.0
    return probs


def run_steering_experiment(
    beethoven_file: str, 
    steering_strengths: List[float] = [0.0, 0.5, 1.0], 
    pieces_per_strength: int = 2
) -> None:
    """
    Run complete steering experiment with different strengths using clean architecture.
    """
    print("=== NotaGen Steering Experiment (Refactored) ===")
    
    # Create run timestamp
    run_ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    print(f"Run timestamp: {run_ts}")
    
    # Extract steering vector from Beethoven
    steering_vector = extract_steering_vector(beethoven_file)
    
    # Bach-style prompt (baseline)
    bach_prompt = [
        "%Bach\n",
        "%Baroque\n", 
        "%Counterpoint\n",
        "%end\n",
    ]
    
    for strength in steering_strengths:
        print(f"\n--- Generating with steering strength: {strength} ---")
        
        # Create generation config
        generation_config = create_generation_config(
            composer="bach_to_beethoven" if strength > 0 else "bach_baseline",
            seconds=30,
            steering_strength=strength,
            steering_vector=steering_vector if strength > 0 else None,
            consumers=["text", "abc", "xml", "activations"]  # Enable text, ABC, XML, and activation collection
        )
        
        # Run multiple pieces with this strength
        for piece_idx in range(pieces_per_strength):
            print(f"\n  Piece {piece_idx + 1}/{pieces_per_strength} (strength={strength})")
            
            success = run_clean_generation(bach_prompt, run_ts, generation_config)
            
            if success:
                print(f"  ✓ Generation successful")
            else:
                print(f"  ✗ Generation failed")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description="Run NotaGen steering experiment")
    parser.add_argument('--strengths', nargs='+', type=float,
                       default=[0.0, 0.2, 0.5],
                       help='Steering strengths to test')
    parser.add_argument('--pieces', type=int, default=1,
                       help='Number of pieces per strength')
    parser.add_argument('--seconds', type=int, default=30,
                       help='Generation length in seconds')
    parser.add_argument('--consumers', nargs='+',
                       default=['text', 'abc', 'xml', 'activations'],
                       help='Consumers to enable: text, audio, abc, xml, activations')
    parser.add_argument('--embedding-path', default="/deepfreeze/xunyijiang/projects/composerito/embedding_composer/asap-dataset/asap_embeddings.pth", help="Path to composer embedding .pth file")
    parser.add_argument('--prompts-path', default="/home/xunyijiang/projects/music/Continues/composerito/utils/prompts.txt", help="Path to prompts.txt file")
    parser.add_argument('--cross-composer', action='store_true', help="Run cross-composer steering experiment using prompts.txt and embedding file")
    parser.add_argument('--steering-composers', nargs='+', default=None, help="List of composers to use as steering vectors (default: all in embedding file)")
    parser.add_argument('--use-mean', action='store_true', help="Use mean vector for steering composer (default: True)")
    parser.add_argument('--output-root', default="/deepfreeze/xunyijiang/projects/composerito/results/steering_experiment", help="Root output directory for cross-composer experiment")
    parser.add_argument('--use-text-embedding', action='store_true', help="Use text embedding instead of activation embedding for steering vector")
    parser.add_argument('--abc-protected', action='store_true', help="Enable ABC protection during generation")
    parser.add_argument('--layer', type=int, default=None, help="Encoder layer index to use for steering vector (default: last layer)")
    parser.add_argument('--use-cache', action='store_true', default=True, help="Use KV cache for faster generation (default: True)")
    parser.add_argument('--samples-per-group', type=int, default=1, help="Number of samples to generate per configuration (default: 1)")

    args = parser.parse_args()
    
    embeddings = load_embeddings_blob(args.embedding_path)
    steering_composers = args.steering_composers if args.steering_composers else list(embeddings['layers'][sorted(embeddings['layers'].keys())[-1]].keys()) # last layer
    run_cross_composer_steering(
        embedding_path=args.embedding_path,
        prompts_path=args.prompts_path,
        output_root=args.output_root,
        steering_composers=steering_composers,
        strengths=args.strengths,
        use_mean=args.use_mean,
        seconds=args.seconds,
        consumers=["abc", "xml"],
        seed=None,
        use_text_embedding=args.use_text_embedding,
        abc_protected=args.abc_protected,
        layer=args.layer,
        samples_per_group=args.samples_per_group
    )
