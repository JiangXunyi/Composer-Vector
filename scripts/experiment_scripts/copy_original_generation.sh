#!/usr/bin/env bash
# expand_zeros_all.sh
# 输入：steering_experiment 的某个时间戳根目录
# 作用：对其下所有 composer=*/instrumental_* 执行：
#       复制 steer_by_Mozart/0.000 -> steer_by_<Bach..Scriabin>/0.000

set -euo pipefail

# 目标作曲家（可按需修改/增删/排序）
COMPOSERS=(Bach Beethoven Chopin Debussy Haydn Liszt Mozart Rachmaninoff Ravel Schubert Schumann Scriabin)

usage() {
  echo "用法: $0 /path/to/.../results/steering_experiment/<ts> [--force] [--dry-run] [--src Mozart]"
  echo "示例: $0 /deepfreeze/xunyijiang/projects/composerito/results/steering_experiment/2025-09-12_10-44-08"
  echo "参数:"
  echo "  --force    允许覆盖已存在文件（默认只复制不存在的文件）"
  echo "  --dry-run  仅打印将执行的操作，不实际复制"
  echo "  --src NAME 源 steer_by_NAME（默认 Mozart）"
  exit 1
}

[[ $# -lt 1 ]] && usage
ROOT="${1%/}"
shift || true

FORCE=0
DRYRUN=0
SRC_NAME="Mozart"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --force)   FORCE=1; shift ;;
    --dry-run) DRYRUN=1; shift ;;
    --src)     SRC_NAME="${2:-Mozart}"; shift 2 ;;
    *) usage ;;
  esac
done

if [[ ! -d "$ROOT" ]]; then
  echo "ERROR: 根目录不存在: $ROOT" >&2
  exit 2
fi

# rsync 参数
RSYNC_FLAGS=(-a)     # 递归+保留权限时间
[[ $FORCE -eq 0 ]] && RSYNC_FLAGS+=("--ignore-existing")
[[ $DRYRUN -eq 1 ]] && RSYNC_FLAGS+=("-n" "-v")

copy_one_instrument_dir () {
  local instr_dir="$1"                           # .../composer=.../instrumental_*
  local src_dir="${instr_dir}/steer_by_${SRC_NAME}/0.000"

  if [[ ! -d "$src_dir" ]]; then
    echo "跳过（源不存在）: $src_dir"
    return
  fi

  echo "处理: $instr_dir"
  for comp in "${COMPOSERS[@]}"; do
    # 源同名则跳过（避免 Mozart->Mozart 重复）
    if [[ "$comp" == "$SRC_NAME" ]]; then
      echo "  跳过源作曲家: steer_by_${comp}"
      continue
    fi
    local tgt_dir="${instr_dir}/steer_by_${comp}/0.000"
    echo "  -> 复制到: $tgt_dir"
    [[ $DRYRUN -eq 0 ]] && mkdir -p "$tgt_dir"
    rsync "${RSYNC_FLAGS[@]}" --exclude '.DS_Store' "$src_dir"/ "$tgt_dir"/
  done
}

# 遍历所有 composer=*/instrumental_* 目录
shopt -s nullglob
for comp_dir in "$ROOT"/composer=*; do
  [[ -d "$comp_dir" ]] || continue
  for instr_dir in "$comp_dir"/instrumental_*; do
    [[ -d "$instr_dir" ]] || continue
    copy_one_instrument_dir "$instr_dir"
  done
done
shopt -u nullglob

echo "完成。"
