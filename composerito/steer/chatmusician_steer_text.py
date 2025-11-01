#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os
import re
import json
import argparse
import torch
import shutil
import subprocess
from datetime import datetime
from typing import List

from composerito.models.ChatMusician import ChatMusicianLM
from composerito.steer.ChatMusicianCAA import install_activation_addition
from composerito.steer.chatmusician_producer import create_producer_chatmusician
from composerito.steer.generation import GenerationOrchestrator, TextPrinter

# --------------------------- utils ---------------------------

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

# --------------------------- Writers (top-level) ---------------------------

class CustomABCWriter:
    """ABC Writer that saves both raw and cleaned ABC."""
    def __init__(self, save_dir: str, filename: str):
        self.enabled = True
        self.save_dir = save_dir
        self.filename = filename
        self.full_content = []
        # output_path 是不含扩展名的基名
        self.output_path = os.path.join(save_dir, os.path.splitext(filename)[0])

    def on_start(self, metadata):
        self.full_content = []

    def on_chunk(self, chunk):
        if chunk.tokens_added:
            chars = ''.join(chr(token) for token in chunk.tokens_added if token < 128)
            self.full_content.append(chars)

    def on_end(self):
        raw_text = _strip_prompt_prefix(''.join(self.full_content))
        raw_path = self.output_path + "_raw.abc"
        with open(raw_path, 'w', encoding='utf-8', newline='\n') as f:
            f.write(raw_text)

        # 清洗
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
    """XML Converter that saves to a specific directory."""
    def __init__(self, save_dir: str, xml_filename: str):
        self.enabled = True
        self.save_dir = save_dir
        self.xml_filename = xml_filename
        self.full_content = []
        self.xml_path = os.path.join(save_dir, xml_filename)

    def on_start(self, metadata):
        self.full_content = []

    def on_chunk(self, chunk):
        pass

    def on_end(self):
        try:
            out_dir = os.path.dirname(self.xml_path)
            base = self.xml_path[:-4] if self.xml_path.endswith(".xml") else self.xml_path
            abc_path = base + ".abc"
            if not os.path.exists(abc_path):
                raise FileNotFoundError(f"Cleaned ABC not found: {abc_path}")

            cmd = [os.sys.executable, "-m", "composerito.utils.abc2xml", "-o", out_dir, abc_path]
            subprocess.run(cmd, check=True)

            produced_xml = os.path.join(out_dir, os.path.splitext(os.path.basename(abc_path))[0] + ".xml")
            if produced_xml != self.xml_path and os.path.exists(produced_xml):
                try:
                    os.replace(produced_xml, self.xml_path)
                except Exception:
                    shutil.copyfile(produced_xml, self.xml_path)
                    os.remove(produced_xml)

        except Exception as e:
            print(f"[WARN] XML conversion failed: {e}")

# --------------------------- main ---------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="/deepfreeze/xunyijiang/models/ChatMusician",
                    help='HF repo or local directory')
    ap.add_argument("--vectors", type=str, required=True,
                    help='Path to extracted steering vectors .pt file')
    ap.add_argument("--layer", type=int, required=True, help="Injection layer index")
    ap.add_argument("--steering-composers", nargs='+', required=True,
                    help='List of composer keys for steering, e.g., Bach Beethoven')
    ap.add_argument("--alpha", nargs='+', type=float, default=[0.2],
                    help="Activation addition strength list, e.g., 0.2 0.5 0.8")
    ap.add_argument("--strength", type=float, default=1.0, help="Grammar protection fusion strength")
    ap.add_argument("--max-new", type=int, default=1024, help="Max new tokens to generate")
    ap.add_argument("--prompts-path", type=str, required=True,
                    help="Path to prompts.txt file (one prompt per line)")
    ap.add_argument("--output-root", type=str, default="/deepfreeze/xunyijiang/projects/composerito/results/chatmusician_steering",
                    help="Root output directory")
    ap.add_argument("--print-only", action="store_true", help="Only print to terminal, don't save files")
    ap.add_argument("--enable-token-stream", action="store_true",
                    help="Enable real-time token printing (disabled by default)")
    ap.add_argument("--samples-per-group", type=int, default=1, help="Number of samples to generate per configuration (default: 1)")
    ap.add_argument("--use-cache", action="store_true", default=True, help="Use KV cache for faster generation (default: True)")
    args = ap.parse_args()

    run_ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    print(f"Run timestamp: {run_ts}")

    # 1) 模型
    cm = ChatMusicianLM(args.model)
    device_str = str(next(cm.model.parameters()).device)
    print(f"Model loaded on device: {device_str}")

    # 2) 向量
    layer_key = f"layer{args.layer}"
    steering_vectors = {}
    for composer in args.steering_composers:
        try:
            steering_vectors[composer] = load_vector(args.vectors, layer_key, composer)
            print(f"Loaded steering vector for {composer}")
        except Exception as e:
            print(f"[WARN] Failed to load steering vector for {composer}: {e}")

    # 3) prompts
    prompts = parse_prompts_file(args.prompts_path)
    print(f"Loaded {len(prompts)} prompts from {args.prompts_path}")

    # 4) 生成
    for prompt_text in prompts:
        prompt_composer = extract_composer_from_prompt(prompt_text)
        print(f"\n=== Prompt → target composer: {prompt_composer} ===")

        for steer_composer in args.steering_composers:
            if steer_composer not in steering_vectors:
                print(f"[SKIP] No steering vector for {steer_composer}")
                continue
            steer_vec = steering_vectors[steer_composer]

            for alpha in args.alpha:
                for sample_idx in range(args.samples_per_group):
                    print(f"  Generating sample {sample_idx + 1}/{args.samples_per_group} for {steer_composer} (alpha={alpha})")
                    
                    out_dir = _make_dirs(
                        args.output_root, run_ts, prompt_composer, steer_composer,
                        alpha, args.strength, args.max_new, args.layer, sample_idx
                    )
                    # 记录 PID
                    with open(os.path.join(out_dir, "pid.txt"), "w", encoding="utf-8") as f:
                        f.write(str(os.getpid()))

                    # 安装中间层加法
                    ctrl = install_activation_addition(
                        cm.model,
                        layer_idx=args.layer,
                        steer_vec=steer_vec,
                        alpha=alpha,
                        normalize="match",
                        position="last"
                    )

                    gen_cfg = {
                        "temperature": 0.2,
                        "top_k": 40,
                        "top_p": 0.9,
                        "repetition_penalty": 1.1,
                        "max_new_tokens": args.max_new,
                        "steering_strength": args.strength,
                        "eos_token_id": cm.tokenizer.eos_token_id,
                        "use_cache": args.use_cache,
                    }

                    consumers = []
                    if args.enable_token_stream:
                        consumers.append(TextPrinter(enabled=True))
                    if not args.print_only:
                        abc_writer = CustomABCWriter(out_dir, f"generated_{prompt_composer}.abc")
                        xml_writer = CustomXMLConverter(out_dir, f"generated_{prompt_composer}.xml")
                        consumers += [abc_writer, xml_writer]

                    orch = GenerationOrchestrator(consumers)
                    producer = create_producer_chatmusician(cm, prompt_text, ctrl, gen_cfg)

                    try:
                        meta = {
                            "composer": f"ChatMusician|{steer_composer}",
                            "prompt_composer": prompt_composer,
                            "steer_composer": steer_composer,
                            **gen_cfg,
                            "device": device_str
                        }
                        orch.run_generation(producer, meta)
                        print(f"    ✓ Sample {sample_idx + 1} generated successfully")
                    except Exception as e:
                        print(f"    ✗ Sample {sample_idx + 1} failed: {e}")
                    finally:
                        # 尽量卸载 hook（若实现提供 remove/uninstall）
                        if hasattr(ctrl, "remove"):
                            try: ctrl.remove()
                            except Exception: pass

                    # 保存元信息
                    try:
                        meta_path = os.path.join(out_dir, "gen_meta.json")
                        with open(meta_path, "w", encoding="utf-8") as jf:
                            json.dump({
                                "run_ts": run_ts,
                                "prompt": {"composer": prompt_composer, "text": prompt_text},
                                "steering": {"composer": steer_composer, "layer": args.layer, "alpha": float(alpha)},
                                "vectors_file": args.vectors,
                                "model": args.model,
                                "sample_index": sample_idx,
                                "total_samples": args.samples_per_group,
                            }, jf, ensure_ascii=False, indent=2)
                    except Exception as e:
                        print(f"[WARN] failed to write meta: {e}")

    print("\n[Done] All steering experiments finished.")

if __name__ == "__main__":
    main()
