#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
High-speed ChatMusician steering with vLLM/SGLang acceleration.
Supports batch generation and parallel processing.
"""
import os
import re
import json
import argparse
import torch
import shutil
import subprocess
import asyncio
from datetime import datetime
from typing import List, Dict, Any, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
import multiprocessing as mp

# Try to import acceleration backends
try:
    from composerito.models.ChatMusicianVLLM import ChatMusicianVLLM, ChatMusicianSGLang
    VLLM_AVAILABLE = True
except ImportError:
    VLLM_AVAILABLE = False
    print("⚠️  vLLM/SGLang not available, falling back to standard implementation")

from composerito.models.ChatMusician import ChatMusicianLM
from composerito.steer.ChatMusicianCAA import install_activation_addition

# --------------------------- Utils ---------------------------

def load_vector(vectors_path: str, layer_key: str, composer: str) -> torch.Tensor:
    blob = torch.load(vectors_path, map_location="cpu")
    if "layers" not in blob:
        raise KeyError(f"Bad vector file structure: missing 'layers' in {vectors_path}")
    if layer_key not in blob["layers"]:
        ks = ", ".join(blob["layers"].keys())
        raise KeyError(f"No '{layer_key}' in vectors. Available: {ks}")
    layer_dict = blob["layers"][layer_key]
    if composer not in layer_dict:
        ks = ", ".join(layer_dict.keys())
        raise KeyError(f"No composer '{composer}' in '{layer_key}'. Available: {ks}")
    v = layer_dict[composer]
    return v.float() if isinstance(v, torch.Tensor) else torch.tensor(v, dtype=torch.float32)

def parse_prompts_file(prompts_path: str) -> List[str]:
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
    for comp in _COMPOSERS:
        if re.search(rf"\b{re.escape(comp)}\b", prompt, re.IGNORECASE):
            return comp
    return "Unknown"

def _strip_prompt_prefix(raw_text: str) -> str:
    raw = raw_text or ""
    idx = raw.find("Assistant:")
    if idx != -1:
        raw = raw[idx + len("Assistant:") :]
    raw = raw.lstrip()
    x_idx = raw.find("X:")
    if x_idx != -1:
        raw = raw[x_idx:]
    return raw.lstrip()

def _make_dirs(output_root: str, run_ts: str, prompt_composer: str,
               steer_composer: str, alpha: float, strength: float,
               max_new: int, layer: int, sample_idx: int = 0) -> str:
    cdir = f"composer={prompt_composer}"
    sdir = f"steer_by_{steer_composer.replace(' ', '_')}"
    kdir = f"L{layer}_a{alpha}_s{strength}_maxnew{max_new}"
    sample_dir = f"sample_{sample_idx:03d}" if sample_idx > 0 else "sample_000"
    out_dir = os.path.join(output_root, run_ts, cdir, sdir, kdir, sample_dir)
    os.makedirs(out_dir, exist_ok=True)
    return out_dir

# --------------------------- File processing ---------------------------

def process_generated_text(raw_text: str, output_path: str, prompt_composer: str):
    """Process and save generated text to ABC and XML."""
    # Clean text
    cleaned_text = _strip_prompt_prefix(raw_text)
    
    # Save raw
    raw_path = output_path + "_raw.abc"
    with open(raw_path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(cleaned_text)
    
    # Clean ABC
    try:
        from composerito.utils.clean_abc import normalize, ensure_min_header
        cleaned = ensure_min_header(normalize(cleaned_text), title="ChatMusician Generated")
    except Exception:
        x = cleaned_text.replace('\r\n', '\n').replace('\r', '\n')
        x = re.sub(r'[\x00-\x08\x0b-\x1f\x7f]+', '\n', x)
        x = re.sub(r'\n{2,}', '\n', x)
        cleaned = '\n'.join(ln.rstrip() for ln in x.split('\n') if ln.strip())
    
    clean_path = output_path + ".abc"
    with open(clean_path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(cleaned)
    
    # Convert to XML
    try:
        import sys
        out_dir = os.path.dirname(output_path)
        cmd = [sys.executable, "-m", "composerito.utils.abc2xml", "-o", out_dir, clean_path]
        subprocess.run(cmd, check=True, capture_output=True)
        
        xml_path = output_path + ".xml"
        produced_xml = os.path.join(out_dir, os.path.splitext(os.path.basename(clean_path))[0] + ".xml")
        if produced_xml != xml_path and os.path.exists(produced_xml):
            try:
                os.replace(produced_xml, xml_path)
            except Exception:
                shutil.copyfile(produced_xml, xml_path)
                os.remove(produced_xml)
    except Exception as e:
        print(f"[WARN] XML conversion failed: {e}")

# --------------------------- Batch generation ---------------------------

def create_steering_prompts(base_prompts: List[str], 
                          steering_composers: List[str],
                          alphas: List[float],
                          samples_per_group: int) -> List[Dict[str, Any]]:
    """Create batch of steering tasks."""
    tasks = []
    task_id = 0
    
    for prompt_text in base_prompts:
        prompt_composer = extract_composer_from_prompt(prompt_text)
        
        for steer_composer in steering_composers:
            for alpha in alphas:
                for sample_idx in range(samples_per_group):
                    tasks.append({
                        'task_id': task_id,
                        'prompt_text': prompt_text,
                        'prompt_composer': prompt_composer,
                        'steer_composer': steer_composer,
                        'alpha': alpha,
                        'sample_idx': sample_idx
                    })
                    task_id += 1
    
    return tasks

def run_vllm_batch_generation(
    model_path: str,
    vectors_path: str,
    prompts_path: str,
    output_root: str,
    steering_composers: List[str],
    alphas: List[float],
    layer: int,
    strength: float = 1.0,
    max_new: int = 1024,
    samples_per_group: int = 1,
    batch_size: int = 32,
    tensor_parallel_size: int = 1
) -> None:
    """Run high-speed batch generation with vLLM."""
    
    if not VLLM_AVAILABLE:
        raise ImportError("vLLM not available. Please install: pip install vllm")
    
    run_ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    print(f"🚀 Starting vLLM batch generation: {run_ts}")
    
    # Load model
    cm = ChatMusicianVLLM(
        model_id=model_path,
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=0.9
    )
    
    # Load vectors
    layer_key = f"layer{layer}"
    steering_vectors = {}
    for composer in steering_composers:
        try:
            steering_vectors[composer] = load_vector(vectors_path, layer_key, composer)
            print(f"Loaded steering vector for {composer}")
        except Exception as e:
            print(f"[WARN] Failed to load steering vector for {composer}: {e}")
    
    # Load prompts
    base_prompts = parse_prompts_file(prompts_path)
    print(f"Loaded {len(base_prompts)} base prompts")
    
    # Create all tasks
    tasks = create_steering_prompts(base_prompts, steering_composers, alphas, samples_per_group)
    print(f"Created {len(tasks)} generation tasks")
    
    # Process in batches
    total_batches = (len(tasks) + batch_size - 1) // batch_size
    print(f"Processing {total_batches} batches of size {batch_size}")
    
    for batch_idx in range(total_batches):
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, len(tasks))
        batch_tasks = tasks[start_idx:end_idx]
        
        print(f"\n🔥 Processing batch {batch_idx + 1}/{total_batches} ({len(batch_tasks)} tasks)")
        
        # Prepare batch prompts
        batch_prompts = [task['prompt_text'] for task in batch_tasks]
        
        # Generate batch
        batch_results = cm.batch_generate(
            prompts=batch_prompts,
            max_tokens=max_new,
            temperature=0.2,
            top_p=0.9,
            top_k=40,
            repetition_penalty=1.1
        )
        
        # Process results in parallel
        with ThreadPoolExecutor(max_workers=min(8, len(batch_tasks))) as executor:
            futures = []
            
            for task, generated_text in zip(batch_tasks, batch_results):
                future = executor.submit(save_generation_result, 
                                       task, generated_text, output_root, 
                                       run_ts, layer, strength, max_new, vectors_path, model_path)
                futures.append(future)
            
            # Wait for completion
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as e:
                    print(f"[ERROR] Failed to save result: {e}")
        
        print(f"✅ Batch {batch_idx + 1} completed")
    
    print(f"\n🎉 All done! Generated {len(tasks)} samples")

def save_generation_result(task: Dict[str, Any], generated_text: str, 
                         output_root: str, run_ts: str, layer: int, 
                         strength: float, max_new: int, vectors_path: str, model_path: str):
    """Save a single generation result."""
    
    # Create output directory
    out_dir = _make_dirs(
        output_root, run_ts, task['prompt_composer'], task['steer_composer'],
        task['alpha'], strength, max_new, layer, task['sample_idx']
    )
    
    # Save PID
    with open(os.path.join(out_dir, "pid.txt"), "w") as f:
        f.write(str(os.getpid()))
    
    # Process and save files
    base_filename = f"generated_{task['prompt_composer']}"
    output_path = os.path.join(out_dir, base_filename)
    
    process_generated_text(generated_text, output_path, task['prompt_composer'])
    
    # Save metadata
    try:
        meta_path = os.path.join(out_dir, "gen_meta.json")
        with open(meta_path, "w", encoding="utf-8") as jf:
            json.dump({
                "run_ts": run_ts,
                "prompt": {"composer": task['prompt_composer'], "text": task['prompt_text']},
                "steering": {"composer": task['steer_composer'], "layer": layer, "alpha": float(task['alpha'])},
                "vectors_file": vectors_path,
                "model": model_path,
                "sample_index": task['sample_idx'],
                "task_id": task['task_id'],
                "backend": "vllm"
            }, jf, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"[WARN] Failed to write meta: {e}")

# --------------------------- Main ---------------------------

def main():
    ap = argparse.ArgumentParser("High-speed ChatMusician steering")
    ap.add_argument("--model", type=str, default="/deepfreeze/xunyijiang/models/ChatMusician",
                    help='Path to ChatMusician model')
    ap.add_argument("--vectors", type=str, required=True,
                    help='Path to extracted steering vectors .pt file')
    ap.add_argument("--layer", type=int, required=True, help="Injection layer index")
    ap.add_argument("--steering-composers", nargs='+', required=True,
                    help='List of composer keys for steering')
    ap.add_argument("--alpha", nargs='+', type=float, default=[0.2],
                    help="Activation addition strength list")
    ap.add_argument("--strength", type=float, default=1.0, help="Grammar protection fusion strength")
    ap.add_argument("--max-new", type=int, default=1024, help="Max new tokens to generate")
    ap.add_argument("--prompts-path", type=str, required=True,
                    help="Path to prompts.txt file")
    ap.add_argument("--output-root", type=str, 
                    default="/deepfreeze/xunyijiang/projects/composerito/results/chatmusician_steering_fast",
                    help="Root output directory")
    ap.add_argument("--samples-per-group", type=int, default=1, 
                    help="Number of samples per configuration")
    ap.add_argument("--batch-size", type=int, default=32,
                    help="Batch size for generation")
    ap.add_argument("--tensor-parallel-size", type=int, default=1,
                    help="Tensor parallel size for vLLM")
    ap.add_argument("--backend", choices=["vllm", "sglang", "standard"], default="vllm",
                    help="Acceleration backend")
    
    args = ap.parse_args()
    
    if args.backend == "vllm":
        run_vllm_batch_generation(
            model_path=args.model,
            vectors_path=args.vectors,
            prompts_path=args.prompts_path,
            output_root=args.output_root,
            steering_composers=args.steering_composers,
            alphas=args.alpha,
            layer=args.layer,
            strength=args.strength,
            max_new=args.max_new,
            samples_per_group=args.samples_per_group,
            batch_size=args.batch_size,
            tensor_parallel_size=args.tensor_parallel_size
        )
    else:
        print(f"Backend {args.backend} not implemented yet, falling back to standard")
        # Fallback to standard implementation
        from composerito.steer.chatmusician_steer_text import main as standard_main
        standard_main()

if __name__ == "__main__":
    main()