#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analyze_one_vs_all_summary.py

用 one_vs_all_summary.csv（含列：
prompt,steer,coef,top1_rate,mean_rank_s,mean_rank_c,mean_delta_sc,mean_margin,n）
做快速统计 + 出图。
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def load_df(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # 规范列名
    need = {"prompt","steer","coef","top1_rate","mean_rank_s","mean_rank_c",
            "mean_delta_sc","mean_margin","n"}
    miss = need - set(map(str, df.columns))
    if miss:
        raise ValueError(f"缺少列：{miss}")
    # 统一类型
    df["coef"] = df["coef"].astype(str)
    for c in ["top1_rate","mean_rank_s","mean_rank_c","mean_delta_sc","mean_margin","n"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def summarize_by_coef(df: pd.DataFrame) -> pd.DataFrame:
    # 四个判定
    df["_pos_delta"]  = df["mean_delta_sc"] > 0
    df["_pos_margin"] = df["mean_margin"]   > 0
    df["_top1"]       = df["top1_rate"]     > 0
    df["_both_strict"]= df["_pos_delta"] & df["_pos_margin"]

    g = df.groupby("coef")
    out = pd.DataFrame({
        "count_total": g.size(),
        "count_pos_delta": g["_pos_delta"].sum(),
        "count_pos_margin": g["_pos_margin"].sum(),
        "count_top1": g["_top1"].sum(),
        "count_both_strict": g["_both_strict"].sum(),
        "ratio_pos_delta": g["_pos_delta"].mean(),
        "ratio_pos_margin": g["_pos_margin"].mean(),
        "ratio_top1": g["_top1"].mean(),
        "ratio_both_strict": g["_both_strict"].mean(),
        "mean_delta_sc": g["mean_delta_sc"].mean(),
        "mean_margin": g["mean_margin"].mean(),
    }).reset_index()

    return out

def top_tables(df: pd.DataFrame, out_dir: str, topk:int=20):
    os.makedirs(out_dir, exist_ok=True)
    for coef, g in df.groupby("coef"):
        t1 = g.sort_values("mean_delta_sc", ascending=False).head(topk)
        t2 = g.sort_values("mean_margin",   ascending=False).head(topk)
        t1.to_csv(os.path.join(out_dir, f"top_by_delta_coef={coef}.csv"), index=False)
        t2.to_csv(os.path.join(out_dir, f"top_by_margin_coef={coef}.csv"), index=False)
        print(f"[done] top@{topk} by Δ_sc → {coef}")
        print(f"[done] top@{topk} by margin → {coef}")

def bar_counts(df_summary: pd.DataFrame, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    # 画每个系数的四个计数
    x = np.arange(len(df_summary["coef"]))
    w = 0.2

    fig = plt.figure(figsize=(10,5), dpi=200)
    plt.bar(x-1.5*w, df_summary["count_pos_delta"],  width=w, label="Δ_sc>0")
    plt.bar(x-0.5*w, df_summary["count_pos_margin"], width=w, label="margin>0")
    plt.bar(x+0.5*w, df_summary["count_top1"],       width=w, label="Top1")
    plt.bar(x+1.5*w, df_summary["count_both_strict"],width=w, label="Δ_sc>0 & margin>0")
    plt.xticks(x, df_summary["coef"])
    plt.xlabel("coef")
    plt.ylabel("count")
    plt.title("成功数量统计（按系数）")
    plt.legend()
    plt.tight_layout()
    fp = os.path.join(out_dir, "counts_by_coef.png")
    plt.savefig(fp, bbox_inches="tight"); plt.close(fig)
    print("[fig]", fp)

def per_prompt_bars(df: pd.DataFrame, out_dir: str, metric="mean_delta_sc"):
    """
    对每个 prompt，在每个 coef 下画一张条形图：横轴为 steer，纵轴为 metric（默认 Δ_sc）
    """
    os.makedirs(out_dir, exist_ok=True)
    for coef, gk in df.groupby("coef"):
        for prompt, gp in gk.groupby("prompt"):
            # 按 Δ_sc 从高到低排，更容易看出“谁有效”
            gp = gp.sort_values(metric, ascending=False)
            fig = plt.figure(figsize=(max(8, 0.4*len(gp)), 4.5), dpi=200)
            plt.bar(range(len(gp)), gp[metric].values)
            plt.xticks(range(len(gp)), gp["steer"].values, rotation=35, ha="right")
            plt.axhline(0, linestyle="--", linewidth=1)
            plt.ylabel(metric)
            plt.title(f"{prompt} @ coef={coef}  ({metric})")
            plt.tight_layout()
            fp = os.path.join(out_dir, f"{metric}_bars_prompt={prompt}_coef={coef}.png")
            plt.savefig(fp, bbox_inches="tight"); plt.close(fig)
    print(f"[fig] per-prompt bars saved to {out_dir}")

def write_conclusions(df: pd.DataFrame, df_sum: pd.DataFrame, out_txt: str, topn:int=8):
    """
    输出一份可直接粘到邮件/文档里的结论摘要
    """
    lines=[]
    lines.append("=== 快速结论（基于 one_vs_all_summary.csv）===\n")
    # 汇总行
    lines.append("【整体成功计数（按系数）】\n")
    for _,r in df_sum.iterrows():
        lines.append(
            f"- coef={r['coef']}: "
            f"Δ_sc>0: {int(r['count_pos_delta'])}, "
            f"margin>0: {int(r['count_pos_margin'])}, "
            f"Top1: {int(r['count_top1'])}, "
            f"Δ_sc>0 & margin>0: {int(r['count_both_strict'])}  "
            f"(mean Δ_sc={r['mean_delta_sc']:.4f}, mean margin={r['mean_margin']:.4f})"
        )
    lines.append("")

    # 每个 coef 给出正例 TopN（Δ_sc 最大）
    for coef, g in df.groupby("coef"):
        pos = g[g["mean_delta_sc"]>0].copy()
        pos = pos.sort_values(["mean_delta_sc","mean_margin"], ascending=[False,False])
        lines.append(f"【coef={coef} 的正例 Top{topn}（按 Δ_sc）】")
        if pos.empty:
            lines.append("  - 无正例")
        else:
            for _,row in pos.head(topn).iterrows():
                lines.append(
                    f"  - {row['prompt']} → {row['steer']}: "
                    f"Δ_sc={row['mean_delta_sc']:.3f}, "
                    f"margin={row['mean_margin']:.3f}, "
                    f"rank_s={row['mean_rank_s']:.0f}, rank_c={row['mean_rank_c']:.0f}, "
                    f"Top1={int(row['top1_rate']>0)}"
                )
        lines.append("")

    # 哪些 prompt 最“可转向”：统计每个 prompt 的正例数
    df["_pos_delta"] = df["mean_delta_sc"]>0
    best_prompt = (df.groupby("prompt")["_pos_delta"].sum()
                     .sort_values(ascending=False)
                     .head(min(topn, df["prompt"].nunique())))
    lines.append("【最容易被转向的 prompt（按 Δ_sc>0 次数）】")
    for p, cnt in best_prompt.items():
        lines.append(f"  - {p}: {int(cnt)} 次 Δ_sc>0")
    lines.append("")

    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("[done]", out_txt)
    print("\n".join(lines[:40]))  # 也打印前几行在控制台

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="one_vs_all_summary.csv")
    ap.add_argument("--out_dir", default="./one_vs_all_analysis")
    ap.add_argument("--topk", type=int, default=20)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = load_df(args.csv)

    # 1) 统计表
    df_sum = summarize_by_coef(df)
    df_sum.to_csv(os.path.join(args.out_dir, "summary_by_coef.csv"), index=False)
    print(df_sum)

    # 2) Top 表
    top_tables(df, os.path.join(args.out_dir, "tops"), topk=args.topk)

    # 3) 图
    bar_counts(df_sum, args.out_dir)
    per_prompt_bars(df, os.path.join(args.out_dir, "per_prompt_bars"), metric="mean_delta_sc")

    # 4) 文本结论
    write_conclusions(df, df_sum, os.path.join(args.out_dir, "conclusions.txt"), topn=8)

if __name__ == "__main__":
    main()
