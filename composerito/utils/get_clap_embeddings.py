#!/usr/bin/env python3
import os
import argparse
from pathlib import Path
from typing import List, Optional
import torch
from tqdm import tqdm

# pip install laion-clap
import laion_clap


# ------------------------ Model loading ------------------------
def load_clap(device: str = "auto",
              clap_ckpt: Optional[str] = None,
              enable_fusion: bool = True):
    """
    Load CLAP model and move to device.
    - device: "auto" | "cpu" | "cuda"
    - clap_ckpt: local checkpoint path (.pt / .ckpt). If None, will try default downloader.
    - enable_fusion: True if using fusion model checkpoint
    """
    if device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    print(f"[INFO] Loading CLAP, fusion={enable_fusion}) on {dev} ...")
    model = laion_clap.CLAP_Module(enable_fusion=enable_fusion)

    if clap_ckpt:
        ckpt = os.path.expanduser(clap_ckpt)
        if not os.path.exists(ckpt):
            raise FileNotFoundError(f"CLAP checkpoint not found: {ckpt}")
        # 兼容不同版本的 laion_clap 参数名
        loaded = False
        for call in [
            lambda: model.load_ckpt(ckpt),
            lambda: model.load_ckpt(ckpt=ckpt),
            lambda: model.load_ckpt(ckpt_path=ckpt),
            lambda: model.load_ckpt(checkpoint_path=ckpt),
        ]:
            try:
                call()
                loaded = True
                break
            except TypeError:
                continue
        if not loaded:
            raise RuntimeError(f"Failed to load CLAP checkpoint from {ckpt}")
    else:
        # 会尝试联网下载；若环境不允许联网，这里会报错
        model.load_ckpt()

    model.to(dev)
    model.eval()
    return model, dev


# ------------------------ File discovery ------------------------
def list_all_mp3(root_dir: str) -> List[str]:
    """Recursively list all .mp3 under root_dir (sorted)."""
    root = Path(root_dir)
    files = sorted([str(p) for p in root.rglob("*.mp3")])
    return files


# ------------------------ Embedding ------------------------
@torch.no_grad()
def embed_files(model, files: List[str], return_tensor: bool = True) -> torch.Tensor:
    """
    Use CLAP's internal loader to embed a batch of files.
    Returns torch.Tensor of shape (B, D) if return_tensor=True.
    """
    return model.get_audio_embedding_from_filelist(x=files, use_tensor=return_tensor)


# ------------------------ Main ------------------------
def main():
    ap = argparse.ArgumentParser(description="Extract CLAP embeddings from .mp3 files in a folder (recursively).")
    ap.add_argument("--root_dir", required=True, help="Root directory that contains .mp3 files (recursively).")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Device to run CLAP on.")
    ap.add_argument("--batch_size", type=int, default=8, help="Batch size for CLAP filelist API.")
    ap.add_argument("--clap_ckpt", default="/deepfreeze/xunyijiang/models/laion_clap/630k-audioset-fusion-best.pt",
                    help="Path to local CLAP checkpoint (.pt / .ckpt).")
    ap.add_argument("--save_suffix", default=".clap.pth",
                    help="Suffix for saved embedding files (default: .clap.pth).")
    ap.add_argument("--fusion", action="store_true",
                    help="Use fusion model (enable_fusion=True). Default ON via --fusion.")
    ap.add_argument("--no_fusion", action="store_true",
                    help="Disable fusion model (enable_fusion=False).")
    args = ap.parse_args()

    enable_fusion = True
    if args.no_fusion:
        enable_fusion = False
    if args.fusion:
        enable_fusion = True  # explicit

    # 1) load model
    model, device = load_clap(
        device=args.device,
        clap_ckpt=args.clap_ckpt,
        enable_fusion=enable_fusion
    )

    # 2) scan files
    mp3_files = list_all_mp3(args.root_dir)
    if len(mp3_files) == 0:
        print(f"[WARN] No .mp3 found under: {args.root_dir} — skipped.")
        return

    print(f"[INFO] Found {len(mp3_files)} .mp3 files. Extracting embeddings...")

    # 3) batch over files and save per-file .pth
    bs = max(1, int(args.batch_size))
    saved = 0
    with tqdm(total=len(mp3_files), desc="CLAP", unit="file") as pbar:
        for i in range(0, len(mp3_files), bs):
            batch = mp3_files[i:i+bs]
            try:
                emb = embed_files(model, batch, return_tensor=True)  # (B, D)
            except Exception as e:
                # 如果 batch 失败，逐个文件兜底
                for f in batch:
                    try:
                        e1 = embed_files(model, [f], return_tensor=True)  # (1, D)
                        out_path = Path(f).with_suffix(args.save_suffix)
                        torch.save(e1.squeeze(0).cpu(), out_path)
                        saved += 1
                    except Exception:
                        pass
                    pbar.update(1)
                continue

            # 正常批处理保存
            for j, f in enumerate(batch):
                out_path = Path(f).with_suffix(args.save_suffix)
                torch.save(emb[j].cpu(), out_path)
                saved += 1
                pbar.update(1)

    print(f"[INFO] Done. Saved {saved}/{len(mp3_files)} embeddings.")

if __name__ == "__main__":
    main()
