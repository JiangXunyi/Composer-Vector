#!/usr/bin/env python
# -*- coding: utf-8 -*-
import argparse, json, os, csv
import torch
import numpy as np
from typing import List, Dict, Tuple, Optional
from transformers import AutoTokenizer, AutoModelForCausalLM

# ---------- 模块定位 ----------
def _get_module_by_path(root, path):
    cur = root
    for n in path.split("."):
        if not hasattr(cur, n): return None
        cur = getattr(cur, n)
    return cur

def find_transformer_blocks(model):
    for path in ["model.layers", "transformer.h", "transformer.blocks", "gpt_neox.layers"]:
        mod = _get_module_by_path(model, path)
        if mod is None:
            continue
        blocks = list(mod) if isinstance(mod,(list,tuple)) else list(mod.children())
        if len(blocks)>0:
            return blocks, path
    raise RuntimeError("Cannot locate transformer blocks")

# ---------- Hook ----------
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
            if isinstance(output, torch.Tensor):
                hs = output
            elif isinstance(output, (tuple,list)) and isinstance(output[0], torch.Tensor):
                hs = output[0]
            else:
                return output
            # 直接转 float32 提前避免 fp16 数值问题
            self.cache.append(hs.detach().to("cpu", dtype=torch.float32))
            return output

        self.handle = block.register_forward_hook(hook_fn, with_kwargs=False)

    def remove(self):
        if self.handle is not None:
            self.handle.remove(); self.handle=None

# ---------- 数据 ----------
def load_composer_prompts(json_path: str) -> Dict[str, List[str]]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    out = {}
    for comp, pieces in data.items():
        out[comp] = pieces if isinstance(pieces, list) else [pieces]
    return out

def _assistant_slice(tokenizer, ids, fallback_last_n=64):
    tgt = tokenizer.encode("Assistant:", add_special_tokens=False)
    start = -1
    for i in range(len(ids)-len(tgt)+1):
        if ids[i:i+len(tgt)] == tgt:
            start = i + len(tgt)
    # 没找到 → 用全序列
    if start == -1:
        return slice(0, len(ids))
    # 找到了但在末尾没有任何内容 → 退回到最后 fallback_last_n 个 token
    if start >= len(ids):
        s = max(0, len(ids) - fallback_last_n)
        return slice(s, len(ids))
    return slice(start, len(ids))


# ---------- 指标 ----------
def _unit(X: np.ndarray) -> np.ndarray:
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n = np.where(n==0, 1.0, n)
    return X / n

def loo_1nn_acc(X: np.ndarray, y: np.ndarray) -> Optional[float]:
    # 若任意类样本数 <2，则 LOO 1-NN 不定义
    unique, counts = np.unique(y, return_counts=True)
    if (counts < 2).any():
        return None
    Xn = _unit(X)
    S = Xn @ Xn.T
    np.fill_diagonal(S, -np.inf)
    nn = S.argmax(axis=1)
    return float((y[nn] == y).mean())

def inter_intra_ratio(X: np.ndarray, y: np.ndarray) -> Optional[float]:
    # 单样本类 -> intra = 0，分母不稳；直接返回 None
    unique, counts = np.unique(y, return_counts=True)
    if (counts < 2).any():
        return None
    classes = np.unique(y)
    cents = np.stack([X[y==c].mean(axis=0) for c in classes], axis=0)
    intra = []
    for c in classes:
        xc = X[y==c]
        mc = xc.mean(axis=0, keepdims=True)
        intra.append(np.linalg.norm(xc - mc, axis=1).mean())
    intra = float(np.mean(intra)) if len(intra)>0 else 0.0
    inter = []
    for i in range(len(classes)):
        for j in range(i+1, len(classes)):
            inter.append(np.linalg.norm(cents[i]-cents[j]))
    inter = float(np.mean(inter)) if len(inter)>0 else 0.0
    return inter / (intra + 1e-12)

def centroid_mpd_cos(X: np.ndarray, y: np.ndarray) -> float:
    # 质心余弦距离均值（单样本也可用）
    classes = np.unique(y)
    C = np.stack([X[y==c].mean(axis=0) for c in classes], axis=0)
    C = _unit(C)
    if C.shape[0] < 2: return 0.0
    S = C @ C.T
    n = S.shape[0]
    tril = S[np.tril_indices(n, k=-1)]
    dist = 1.0 - tril
    return float(np.nan_to_num(dist, nan=0.0).mean())

def centroid_margin_cos(X: np.ndarray, y: np.ndarray) -> float:
    # 最近他类质心“边际” = 1 - max_offdiag(sim)，越大越好（单样本也可用）
    classes = np.unique(y)
    C = np.stack([X[y==c].mean(axis=0) for c in classes], axis=0)
    C = _unit(C)
    if C.shape[0] < 2: return 0.0
    S = C @ C.T  # 余弦相似度
    for i in range(S.shape[0]):
        S[i, i] = -np.inf
    max_other = np.max(S, axis=1)  # 每个类与最近“他类”的相似度
    margin = 1.0 - max_other       # 边际
    return float(np.nan_to_num(margin, nan=0.0).mean())

# ---------- 主流程 ----------
@torch.no_grad()
def score_layers(model_id_or_path: str,
                 composer_prompts_json: str,
                 layers: List[int],
                 dtype: str = "float16",
                 device_map: str = "cuda",
                 max_prompts_per_class: int = 16,
                 max_length: int = 2048
                 ) -> Tuple[List[dict], Dict[str, Dict[str, torch.Tensor]]]:

    tok = AutoTokenizer.from_pretrained(model_id_or_path, trust_remote_code=True, use_fast=False)
    mdl = AutoModelForCausalLM.from_pretrained(
        model_id_or_path,
        torch_dtype=getattr(torch, dtype),
        device_map=device_map,
        trust_remote_code=True
    ).eval()

    comp2prompts = load_composer_prompts(composer_prompts_json)
    composers = sorted(comp2prompts.keys())

    layer_vectors: Dict[str, Dict[str, torch.Tensor]] = {}  # {"layer20":{"Bach":tensor,...}}
    layer_individual_vectors: Dict[str, Dict[str, List[torch.Tensor]]] = {}  # {"layer20":{"Bach":[tensor1,tensor2,...]}}
    results = []

    for L in layers:
        print(f"\n--- Processing Layer {L} ---")
        capt = CaptureController(L); capt.install(mdl)

        vecs, labels = [], []
        per_comp_vec = {}  # 本层每作曲家均值向量（torch.float32）
        per_comp_individual_vecs = {}  # 本层每作曲家所有单独向量（torch.float32）

        for ci, comp in enumerate(composers):
            texts = comp2prompts[comp][:max_prompts_per_class]
            comp_vecs = []
            comp_individual_vecs = []  # 存储该作曲家的所有单独向量
            print(f"  {comp}: {len(texts)} prompts")
            for txt in texts:
                # 截断过长的输入以节省内存
                enc = tok([txt], return_tensors="pt", add_special_tokens=False, 
                         padding=False, truncation=True, max_length=max_length).to(mdl.device)
                # 先缓存 input_ids，避免后续删除 enc 后无法使用
                ids_list = enc["input_ids"][0].tolist()
                capt.cache.clear()
                _ = mdl(**enc, return_dict=True, use_cache=False)
                if len(capt.cache)==0:
                    raise RuntimeError(f"[layer {L}] captured nothing")
                
                # 立即释放 GPU 上的输入张量
                del enc
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                H = capt.cache[-1]          # [B=1, T, H] or [B=1, H] (float32, on CPU)
                if H.dim()==2:
                    H = H.unsqueeze(1)
                sl = _assistant_slice(tok, ids_list)

                token_h = H[0, sl, :].float()          # [T', H]
                # 使用 last token 作为代表向量（每个 prompt 一个样本点）
                v = token_h[-1]                        # [H]  torch.float32
                v_np = v.cpu().numpy()
                v_np = np.nan_to_num(v_np, nan=0.0, posinf=0.0, neginf=0.0)
                vecs.append(v_np); labels.append(ci)  # 每个 prompt 是一个样本
                comp_vecs.append(v_np)
                comp_individual_vecs.append(torch.from_numpy(v_np.astype(np.float32)))  # 存储单独向量
                
                # 释放中间变量
                del H, token_h, v

            # 该作曲家在本层的"代表向量"= 对其多个 prompt 的均值（用于后续 steering）
            comp_mean = np.mean(np.stack(comp_vecs, axis=0), axis=0) if len(comp_vecs)>1 else comp_vecs[0]
            per_comp_vec[comp] = torch.from_numpy(comp_mean.astype(np.float32))
            per_comp_individual_vecs[comp] = comp_individual_vecs  # 存储所有单独向量

        # 保存本层作曲家均值向量（用于后续 steering）
        layer_vectors[f"layer{L}"] = per_comp_vec
        # 保存本层作曲家所有单独向量（用于后续分析）
        layer_individual_vectors[f"layer{L}"] = per_comp_individual_vecs

        # 计算指标：所有样本点参与（每个 composer 的每个 prompt 都是一个独立样本）
        X = np.stack(vecs, axis=0); y = np.array(labels, dtype=np.int64)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        acc = loo_1nn_acc(X, y)                         # 可能为 None
        ratio = inter_intra_ratio(X, y)                 # 可能为 None
        mpd = centroid_mpd_cos(X, y)                    # 可用
        margin = centroid_margin_cos(X, y)              # 可用

        # 统计每个类的实际样本数
        unique, counts = np.unique(y, return_counts=True)
        
        results.append({
            "layer": L,
            "loo1nn_acc": (None if acc is None else float(acc)),
            "inter_intra": (None if ratio is None else float(ratio)),
            "centroid_mpd": float(mpd),
            "centroid_margin": float(margin),
            "num_classes": int(len(composers)),
            "total_samples": int(len(vecs)),
            "samples_per_class_min": int(counts.min()),
            "samples_per_class_max": int(counts.max()),
            "samples_per_class_mean": float(counts.mean())
        })
        
        acc_str = f"{acc:.3f}" if acc is not None else "N/A"
        ratio_str = f"{ratio:.2f}" if ratio is not None else "N/A"
        print(f"  Layer {L} metrics: 1-NN={acc_str}, Inter/Intra={ratio_str}")
        
        capt.remove()
        
        # 清理内存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 排序：优先可用的 LOO，其次 margin、MPD；单样本类会根据 margin/MPD 排
    def sort_key(r):
        # 将 None 当作 -inf 处理
        loo = r["loo1nn_acc"]; loo = -1.0 if loo is None else loo
        return (loo, r["centroid_margin"], r["centroid_mpd"])
    results.sort(key=sort_key, reverse=True)
    return results, layer_vectors, layer_individual_vectors

def save_outputs(out_dir: str,
                 scores: List[dict],
                 layer_vectors: Dict[str, Dict[str, torch.Tensor]],
                 layer_individual_vectors: Dict[str, Dict[str, List[torch.Tensor]]]) -> None:
    os.makedirs(out_dir, exist_ok=True)

    # 1) 指标 JSON
    json_path = os.path.join(out_dir, "layer_scores.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(scores, f, ensure_ascii=False, indent=2)

    # 2) 指标 CSV（便于快速对比）
    csv_path = os.path.join(out_dir, "layer_scores.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["layer","loo1nn_acc","inter_intra","centroid_mpd","centroid_margin",
                    "num_classes","total_samples","samples_per_class_min","samples_per_class_max","samples_per_class_mean"])
        for r in scores:
            w.writerow([
                r["layer"], r["loo1nn_acc"], r["inter_intra"], r["centroid_mpd"], r["centroid_margin"],
                r["num_classes"], r["total_samples"], r["samples_per_class_min"], 
                r["samples_per_class_max"], r["samples_per_class_mean"]
            ])

    # 3) 向量（与后续 steering 文件结构一致）
    vec_blob = {"layers": layer_vectors}
    torch.save(vec_blob, os.path.join(out_dir, "vectors_by_layer.pt"))
    
    # 4) 单独向量（用于分析）
    individual_vec_blob = {"layers": layer_individual_vectors}
    torch.save(individual_vec_blob, os.path.join(out_dir, "individual_vectors_by_layer.pt"))

    # 5) 文本总结
    txt_path = os.path.join(out_dir, "summary.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("Layer ranking (desc):\n")
        for r in scores:
            loo = "n/a" if r["loo1nn_acc"] is None else f"{r['loo1nn_acc']:.3f}"
            intra = "n/a" if r["inter_intra"] is None else f"{r['inter_intra']:.2f}"
            f.write(f"  L{r['layer']:>2} | 1-NN={loo}  Inter/Intra={intra}  MPD={r['centroid_mpd']:.3f}  "
                    f"Margin={r['centroid_margin']:.3f}  Samples={r['total_samples']} ({r['samples_per_class_mean']:.1f}/class)\n")
        best = scores[0]
        loo = "n/a" if best["loo1nn_acc"] is None else f"{best['loo1nn_acc']:.3f}"
        intra = "n/a" if best["inter_intra"] is None else f"{best['inter_intra']:.2f}"
        f.write(f"\nRecommended layer: L{best['layer']}  (1-NN={loo}, Inter/Intra={intra}, "
                f"MPD={best['centroid_mpd']:.3f}, Margin={best['centroid_margin']:.3f}, "
                f"Total samples={best['total_samples']})\n")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="m-a-p/ChatMusician")
    ap.add_argument("--composer-prompts", type=str, required=True,
                    help="JSON: [{'composer':'Bach','prompt':['p1','p2',...]}, ...]")
    ap.add_argument("--layers", nargs="+", type=int, default=[12,14,16,18,20,22,24])
    ap.add_argument("--dtype", type=str, default="float16", choices=["float16","bfloat16","float32"])
    ap.add_argument("--device-map", type=str, default="cuda")
    ap.add_argument("--max-prompts-per-class", type=int, default=100)
    ap.add_argument("--max-length", type=int, default=512,
                    help="最大输入长度（截断以节省显存）")
    ap.add_argument("--out-dir", type=str, required=True,
                    help="结果保存目录（将写入 layer_scores.{json,csv}, summary.txt, vectors_by_layer.pt）")
    args = ap.parse_args()

    scores, layer_vectors, layer_individual_vectors = score_layers(
        model_id_or_path=args.model,
        composer_prompts_json=args.composer_prompts,
        layers=args.layers,
        dtype=args.dtype,
        device_map=args.device_map,
        max_prompts_per_class=args.max_prompts_per_class,
        max_length=args.max_length
    )
    save_outputs(args.out_dir, scores, layer_vectors, layer_individual_vectors)

    # 终端精简摘要
    print("Success")
    print(os.path.abspath(args.out_dir))

if __name__ == "__main__":
    main()
