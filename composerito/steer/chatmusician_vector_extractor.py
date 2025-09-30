#!/usr/bin/env python
import argparse, os, json, sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List, Tuple, Optional
import numpy as np

# ---------- 工具：定位层/装hook ----------
def _get_module_by_path(root, path):
    cur = root
    for n in path.split("."):
        if not hasattr(cur, n): return None
        cur = getattr(cur, n)
    return cur

def find_transformer_blocks(model):
    # 尝试几种常见结构
    for path in ["model.layers", "transformer.h", "transformer.blocks", "gpt_neox.layers"]:
        mod = _get_module_by_path(model, path)
        if mod is None: 
            continue
        blocks = list(mod) if isinstance(mod,(list,tuple)) else list(mod.children())
        if len(blocks)>0:
            return blocks, path
    raise RuntimeError("Cannot locate transformer blocks")

# ---------- 抓取隐藏：与注入位置一样（block 输出） ----------
class CaptureController:
    def __init__(self, layer_idx:int):
        self.layer_idx = layer_idx
        self.handle = None
        self.cache: List[torch.Tensor] = []

    def install(self, model):
        blocks, _ = find_transformer_blocks(model)
        if not (0 <= self.layer_idx < len(blocks)):
            raise IndexError(f"layer_idx out of range: {self.layer_idx} / {len(blocks)}")
        block = blocks[self.layer_idx]

        def hook_fn(module, inputs, output):
            # output 可能是 Tensor 或 (hidden, ...)
            if isinstance(output, torch.Tensor):
                hs = output
            elif isinstance(output, (tuple,list)) and isinstance(output[0], torch.Tensor):
                hs = output[0]
            else:
                return output
            # 形状通常 [B, T, H]
            self.cache.append(hs.detach().to("cpu"))
            return output

        self.handle = block.register_forward_hook(hook_fn, with_kwargs=False)

    def remove(self):
        if self.handle is not None:
            self.handle.remove(); self.handle=None

def read_lines(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        lines = [ln.rstrip("\n") for ln in f if ln.strip()]
    return lines

def load_composer_prompts(json_path: str) -> dict:
    """Load composer prompts from JSON file.
    
    Expected format:
    [
        {"composer": "Bach", "prompt": ["prompt1", "prompt2"]},
        {"composer": "Chopin", "prompt": ["prompt1"]}
    ]
    
    Returns:
        {"Bach": ["prompt1", "prompt2"], "Chopin": ["prompt1"], ...}
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    composer_prompts = {}
    for item in data:
        composer = item["composer"]
        prompt = item["prompt"]
        
        # Handle both string and list formats
        if isinstance(prompt, str):
            composer_prompts[composer] = [prompt]
        elif isinstance(prompt, list):
            composer_prompts[composer] = prompt
        else:
            raise ValueError(f"Invalid prompt format for {composer}: {type(prompt)}")
    
    return composer_prompts

def create_steering_vector(vectors_dict: dict, source_composer: str, target_composer: str, layer: str = "layer20") -> torch.Tensor:
    """Create a steering vector from source to target composer style.
    
    Args:
        vectors_dict: The result from extract_composer_vectors
        source_composer: Source composer name
        target_composer: Target composer name  
        layer: Layer name (e.g., "layer20")
    
    Returns:
        Steering vector (target - source)
    """
    layer_vectors = vectors_dict["layers"][layer]
    return layer_vectors[target_composer] - layer_vectors[source_composer]

def compute_composer_differences(vectors_dict: dict, reference_composer: str = "Bach", target_layer: str = "layer20") -> dict:
    """Compute difference vectors between composers.
    
    Args:
        vectors_dict: The result from extract_composer_vectors
        reference_composer: Composer to use as reference
        target_layer: Layer to analyze
    
    Returns:
        Dictionary of difference vectors
    """
    layer_vectors = vectors_dict["layers"][target_layer]
    reference_vector = layer_vectors[reference_composer]
    
    differences = {}
    for composer, vector in layer_vectors.items():
        if composer != reference_composer:
            differences[f"{composer}_vs_{reference_composer}"] = vector - reference_vector
    
    return differences

def pool_hidden(h: torch.Tensor, pool: str, attention_mask: Optional[torch.Tensor]=None, tokenizer=None, input_ids=None, assistant_only: bool=False) -> torch.Tensor:
    """
    h: [B, T, H]
    pool: "last" / "mean" / "assistant"
    - last: 取每个样本的最后一个 token 隐藏向量（常用于自回归下一步预测）
    - mean: 对全序列（或启用 assistant_only 时对 Assistant 段）做平均
    - assistant: 只对 "Assistant:" 之后的 token 做平均（需要 tokenizer/input_ids）
    """
    assert h.dim()==3
    B, T, H = h.shape
    if pool == "last":
        return h[:, -1, :].mean(dim=0)  # -> [H]，对 batch 再均值
    elif pool in ("mean", "assistant"):
        mask = None
        if pool == "assistant" and tokenizer is not None and input_ids is not None:
            # 简单规则：找到 "Assistant:" 这个片段后的 token 区间
            # 若找不到，就退化为全序列 mean
            target = tokenizer.encode("Assistant:", add_special_tokens=False)
            out_list = []
            for b in range(B):
                ids = input_ids[b].tolist()
                # 找最后一个 "Assistant:" 起点
                start = -1
                for i in range(len(ids)-len(target)+1):
                    if ids[i:i+len(target)] == target:
                        start = i + len(target)
                if start == -1:
                    out_list.append(h[b])  # 全序列
                else:
                    out_list.append(h[b, start:])  # Assistant 段
            hh = torch.cat([x.mean(dim=0, keepdim=True) for x in out_list], dim=0)  # [B, H]
            return hh.mean(dim=0)
        else:
            return h.mean(dim=(0,1))  # [H]
    else:
        raise ValueError(f"Unknown pool: {pool}")

@torch.no_grad()
def extract_composer_vectors(
    model_id_or_path: str,
    composer_prompts: dict,  # {"Bach": ["prompt1", "prompt2"], "Chopin": ["prompt1"]}
    layer_indices: List[int],  # [16, 18, 20, 22, 24]
    pool: str = "last",
    normalize: str = "none",  # "none" | "unit" | "center"
    dtype: str = "float16",
    device_map: str = "cuda",
    assistant_only: bool = False,
    batch_size: int = 4,
):
    tok = AutoTokenizer.from_pretrained(model_id_or_path, trust_remote_code=True, use_fast=False)
    mdl = AutoModelForCausalLM.from_pretrained(
        model_id_or_path,
        torch_dtype=getattr(torch, dtype),
        device_map=device_map,
        trust_remote_code=True
    ).eval()

    # Initialize result structure
    result = {"layers": {}}
    for layer_idx in layer_indices:
        result["layers"][f"layer{layer_idx}"] = {}

    # Process each layer
    for layer_idx in layer_indices:
        print(f"Processing layer {layer_idx}...")
        
        capt = CaptureController(layer_idx)
        capt.install(mdl)

        def run_batch_for_composer(texts: List[str]) -> torch.Tensor:
            # 返回聚合后单个向量 [H]
            vecs = []
            for i in range(0, len(texts), batch_size):
                chunk = texts[i:i+batch_size]
                enc = tok(chunk, return_tensors="pt", add_special_tokens=False, padding=True).to(mdl.device)
                capt.cache.clear()
                _ = mdl(**enc, return_dict=True, use_cache=False)
                if len(capt.cache)==0:
                    raise RuntimeError("Hook captured nothing — check layer index")
                # 有些模型一个 block 可能被多次调用；这里取最后一次
                h = capt.cache[-1]  # [B, T, H] or [B, H]? 我们假设 [B, T, H]
                if h.dim()==2:
                    h = h.unsqueeze(1)  # [B,1,H]
                v = pool_hidden(h, pool=pool, tokenizer=tok, input_ids=enc["input_ids"], assistant_only=assistant_only)
                vecs.append(v)  # [H]
            V = torch.stack(vecs, dim=0).mean(dim=0)  # [H]
            return V

        # Process each composer for this layer
        for composer, texts in composer_prompts.items():
            print(f"  Processing {composer}...")
            
            v_composer = run_batch_for_composer(texts)
            
            # 归一化
            if normalize == "unit":
                v_composer = v_composer / (v_composer.norm()+1e-8)
            elif normalize == "center":
                v_composer = v_composer - v_composer.mean()

            result["layers"][f"layer{layer_idx}"][composer] = v_composer.cpu()

        capt.remove()

    return result, tok, mdl

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="m-a-p/ChatMusician", help="HF repo 或本地目录")
    ap.add_argument("--layers", nargs="+", type=int, default=[16, 18, 20, 22, 24], help="提取层号列表")
    ap.add_argument("--composer-prompts", type=str, required=True, help="Composer prompts JSON file")
    ap.add_argument("--pool", type=str, default="last", choices=["last","mean","assistant"])
    ap.add_argument("--normalize", type=str, default="unit", choices=["none","unit","center"])
    ap.add_argument("--assistant-only", action="store_true", help="pool=assistant时，仅对Assistant段聚合")
    ap.add_argument("--dtype", type=str, default="float16", choices=["float16","bfloat16","float32"])
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--out", type=str, default="composer_vectors_by_layer.pt")
    args = ap.parse_args()

    # Load composer prompts from JSON
    composer_prompts = load_composer_prompts(args.composer_prompts)
    print(f"Loaded prompts for composers: {list(composer_prompts.keys())}")

    # Extract vectors for all composers across all layers
    result, tok, mdl = extract_composer_vectors(
        model_id_or_path=args.model,
        composer_prompts=composer_prompts,
        layer_indices=args.layers,
        pool=args.pool,
        normalize=args.normalize,
        dtype=args.dtype,
        assistant_only=args.assistant_only,
        batch_size=args.batch_size,
    )

    # Save the result
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save(result, args.out)
    
    # Print summary
    print(f"\n[OK] saved composer vectors: {args.out}")
    for layer_name, composers in result["layers"].items():
        print(f"{layer_name}: {list(composers.keys())}")
        for composer, vector in composers.items():
            print(f"  {composer}: {vector.shape}, norm: {float(vector.norm()):.6f}")
    
    print(f"\nTotal layers: {len(result['layers'])}")
    print(f"Total composers: {len(composer_prompts)}")

if __name__ == "__main__":
    main()
