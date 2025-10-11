#!/bin/bash
# 简单合并多个时间戳目录到一个 merged 目录

ROOT="/deepfreeze/xunyijiang/projects/composerito/results/chatmusician_steering"
DEST="$ROOT/merged"
mkdir -p "$DEST"

for d in "$ROOT"/2025-* ; do
  [ -d "$d" ] || continue
  echo "合并 $d -> $DEST"
  rsync -a --ignore-existing "$d"/ "$DEST"/
done

echo "合并完成，结果在: $DEST"