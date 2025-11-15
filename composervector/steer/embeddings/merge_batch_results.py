#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
合并多个批次的分析结果
"""
import argparse
import json
import csv
import os
import torch
from typing import List

def merge_batch_results(batch_dirs: List[str], out_dir: str):
    """合并多个批次的分析结果"""
    os.makedirs(out_dir, exist_ok=True)
    
    all_scores = []
    all_layer_vectors = {}
    all_individual_vectors = {}
    
    # 读取所有批次
    for batch_dir in batch_dirs:
        json_path = os.path.join(batch_dir, "layer_scores.json")
        vec_path = os.path.join(batch_dir, "vectors_by_layer.pt")
        individual_vec_path = os.path.join(batch_dir, "individual_vectors_by_layer.pt")
        
        if not os.path.exists(json_path):
            print(f"Warning: {json_path} not found, skipping...")
            continue
        
        # 读取分数
        with open(json_path, "r") as f:
            batch_scores = json.load(f)
            all_scores.extend(batch_scores)
        
        # 读取向量
        if os.path.exists(vec_path):
            batch_vectors = torch.load(vec_path, map_location="cpu")
            if "layers" in batch_vectors:
                all_layer_vectors.update(batch_vectors["layers"])
            else:
                all_layer_vectors.update(batch_vectors)
        
        # 读取个别向量
        if os.path.exists(individual_vec_path):
            batch_individual_vectors = torch.load(individual_vec_path, map_location="cpu")
            if "layers" in batch_individual_vectors:
                # 合并个别向量需要更仔细的处理
                for layer_name, layer_data in batch_individual_vectors["layers"].items():
                    if layer_name not in all_individual_vectors:
                        all_individual_vectors[layer_name] = {}
                    
                    for composer, vectors in layer_data.items():
                        if composer not in all_individual_vectors[layer_name]:
                            all_individual_vectors[layer_name][composer] = []
                        all_individual_vectors[layer_name][composer].extend(vectors)
            else:
                # 如果没有layers包装，直接更新
                for layer_name, layer_data in batch_individual_vectors.items():
                    if layer_name not in all_individual_vectors:
                        all_individual_vectors[layer_name] = {}
                    
                    for composer, vectors in layer_data.items():
                        if composer not in all_individual_vectors[layer_name]:
                            all_individual_vectors[layer_name][composer] = []
                        all_individual_vectors[layer_name][composer].extend(vectors)
    
    # 排序
    def sort_key(r):
        loo = r.get("loo1nn_acc")
        loo = -1.0 if loo is None else loo
        return (loo, r.get("centroid_margin", 0), r.get("centroid_mpd", 0))
    
    all_scores.sort(key=sort_key, reverse=True)
    
    # 保存合并结果
    # 1) JSON
    json_path = os.path.join(out_dir, "layer_scores.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_scores, f, ensure_ascii=False, indent=2)
    
    # 2) CSV
    csv_path = os.path.join(out_dir, "layer_scores.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["layer", "loo1nn_acc", "inter_intra", "centroid_mpd", "centroid_margin",
                    "num_classes", "total_samples", "samples_per_class_min", 
                    "samples_per_class_max", "samples_per_class_mean"])
        for r in all_scores:
            w.writerow([
                r["layer"], r.get("loo1nn_acc"), r.get("inter_intra"), 
                r.get("centroid_mpd"), r.get("centroid_margin"),
                r.get("num_classes"), r.get("total_samples"),
                r.get("samples_per_class_min"), r.get("samples_per_class_max"), 
                r.get("samples_per_class_mean")
            ])
    
    # 3) 向量
    vec_blob = {"layers": all_layer_vectors}
    torch.save(vec_blob, os.path.join(out_dir, "vectors_by_layer.pt"))
    
    # 4) 个别向量 (如果有的话)
    if all_individual_vectors:
        individual_vec_blob = {"layers": all_individual_vectors}
        torch.save(individual_vec_blob, os.path.join(out_dir, "individual_vectors_by_layer.pt"))
        print(f"Merged individual vectors for {len(all_individual_vectors)} layers")
    
    # 5) 总结
    txt_path = os.path.join(out_dir, "summary.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("Layer ranking (desc):\n")
        f.write("=" * 100 + "\n")
        for r in all_scores:
            loo = "n/a" if r.get("loo1nn_acc") is None else f"{r['loo1nn_acc']:.3f}"
            intra = "n/a" if r.get("inter_intra") is None else f"{r['inter_intra']:.2f}"
            f.write(f"  L{r['layer']:>2} | 1-NN={loo}  Inter/Intra={intra}  "
                    f"MPD={r.get('centroid_mpd', 0):.3f}  Margin={r.get('centroid_margin', 0):.3f}  "
                    f"Samples={r.get('total_samples', 0)} ({r.get('samples_per_class_mean', 0):.1f}/class)\n")
        
        f.write("\n" + "=" * 100 + "\n")
        if all_scores:
            best = all_scores[0]
            loo = "n/a" if best.get("loo1nn_acc") is None else f"{best['loo1nn_acc']:.3f}"
            intra = "n/a" if best.get("inter_intra") is None else f"{best['inter_intra']:.2f}"
            f.write(f"Recommended layer: L{best['layer']}\n")
            f.write(f"  1-NN Accuracy: {loo}\n")
            f.write(f"  Inter/Intra Ratio: {intra}\n")
            f.write(f"  Centroid MPD: {best.get('centroid_mpd', 0):.3f}\n")
            f.write(f"  Centroid Margin: {best.get('centroid_margin', 0):.3f}\n")
            f.write(f"  Total Samples: {best.get('total_samples', 0)}\n")
    
    print(f"\nMerged {len(all_scores)} layer results")
    if all_individual_vectors:
        total_individual_samples = sum(
            len(vectors) for layer_data in all_individual_vectors.values() 
            for vectors in layer_data.values()
        )
        print(f"Merged individual vectors: {total_individual_samples} total samples across {len(all_individual_vectors)} layers")
    print(f"Results saved to: {os.path.abspath(out_dir)}")

def main():
    parser = argparse.ArgumentParser(description="合并批次分析结果")
    parser.add_argument("--batch-dirs", nargs="+", required=True,
                        help="批次结果目录列表")
    parser.add_argument("--out-dir", type=str, required=True,
                        help="合并后的输出目录")
    args = parser.parse_args()
    
    merge_batch_results(args.batch_dirs, args.out_dir)

if __name__ == "__main__":
    main()
