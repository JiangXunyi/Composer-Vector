#!/usr/bin/env bash
# 用法:
#   ./copy_original_generation_chatmusician.sh /path/to/.../results/chatmusician_steering/<ts> \
#       [--src Bach] [--coeff L20_a0.0_s1.0_maxnew1024] [--force] [--dry-run]
#
# 作用:
#   在每个 composer=* 目录下，把 steer_by_<SRC>/<COEFF> 的内容
#   复制到 steer_by_<TARGET>/<COEFF>，以"补齐"零系数结果。
#
# 备注:
#   - 默认 SRC=Bach，COEFF=L20_a0.0_s1.0_maxnew1024（注意层号是20）
#   - --force 覆盖已存在文件；默认不覆盖
#   - --dry-run 只打印要做什么，不落盘

set -euo pipefail

COMPOSERS=(Bach Beethoven Chopin Debussy Haydn Liszt Mozart Rachmaninoff Ravel Schubert Schumann Scriabin)

usage() {
  echo "用法: $0 <ts-root> [--src NAME] [--coeff COEFF_DIR] [--force] [--dry-run]"
  echo ""
  echo "示例:"
  echo "  $0 /path/to/2025-09-30_21-52-36 --src Bach --coeff 'L2_a0.0_*' --dry-run"
  exit 1
}

[[ $# -lt 1 ]] && usage
ROOT="${1%/}"; shift || true

SRC_NAME="Bach"
COEFF_PATTERN="L2_a0.0_*"  # 使用通配符匹配完整目录名
FORCE=0
DRY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --src)   SRC_NAME="${2:?}"; shift 2 ;;
    --coeff) COEFF_PATTERN="${2:?}"; shift 2 ;;
    --force) FORCE=1; shift ;;
    --dry-run) DRY=1; shift ;;
    *) usage ;;
  esac
done

[[ -d "$ROOT" ]] || { echo "ERROR: 找不到 ts 根目录: $ROOT" >&2; exit 2; }

RSYNC_FLAGS=(-a)
[[ $FORCE -eq 0 ]] && RSYNC_FLAGS+=(--ignore-existing)
[[ $DRY -eq 1  ]] && RSYNC_FLAGS+=(-n -v)

copy_in_one_composer_dir() {
  local comp_dir="$1"   # .../<ts>/composer=*
  local src_base="$comp_dir/steer_by_${SRC_NAME}"

  if [[ ! -d "$src_base" ]]; then
    echo "跳过（源目录不存在）: $src_base"
    return
  fi

  # 使用通配符查找匹配的系数目录
  shopt -s nullglob
  local src_dirs=("$src_base"/$COEFF_PATTERN)
  shopt -u nullglob

  if [[ ${#src_dirs[@]} -eq 0 ]]; then
    echo "跳过（未找到匹配 $COEFF_PATTERN 的源目录）: $src_base"
    return
  fi

  echo "处理: $comp_dir"
  
  for src_dir in "${src_dirs[@]}"; do
    local coeff_name=$(basename "$src_dir")
    echo "  源系数目录: $coeff_name"
    
    for tgt in "${COMPOSERS[@]}"; do
      # 源同名跳过，避免自拷贝
      if [[ "$tgt" == "$SRC_NAME" ]]; then
        echo "    跳过源作曲家 steer_by_${tgt}"
        continue
      fi
      
      local tgt_dir="$comp_dir/steer_by_${tgt}/${coeff_name}"
      echo "    复制到: steer_by_${tgt}/${coeff_name}"
      
      [[ $DRY -eq 0 ]] && mkdir -p "$tgt_dir"
      
      # 修复：移除多余的引号和空格
      rsync "${RSYNC_FLAGS[@]}" --exclude '.DS_Store' "$src_dir/" "$tgt_dir/"
    done
  done
}

shopt -s nullglob
for comp_dir in "$ROOT"/composer=*; do
  [[ -d "$comp_dir" ]] || continue
  copy_in_one_composer_dir "$comp_dir"
done
shopt -u nullglob

echo "完成。"
