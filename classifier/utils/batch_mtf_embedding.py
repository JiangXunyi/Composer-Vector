#!/usr/bin/env python3
"""
批量对MTF文件进行CLaMP3 embedding
使用extract_clamp3.py进行特征提取
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path

def parse_args():
    parser = argparse.ArgumentParser(description="批量MTF文件CLaMP3 embedding")
    parser.add_argument(
        "input_dir",
        type=str,
        help="包含MTF文件的根目录"
    )
    parser.add_argument(
        "--get_global",
        action="store_true",
        help="获取全局特征"
    )
    parser.add_argument(
        "--epoch",
        type=str,
        default=None,
        help="指定checkpoint的epoch"
    )
    return parser.parse_args()

def find_mtf_files(input_dir):
    """递归查找所有MTF文件"""
    mtf_files = []
    for root, dirs, files in os.walk(input_dir):
        for file in files:
            if file.lower().endswith('.mtf'):
                mtf_files.append(os.path.join(root, file))
    return mtf_files

def main():
    args = parse_args()
    
    input_dir = os.path.abspath(args.input_dir)
    if not os.path.exists(input_dir):
        print(f"错误：输入目录不存在: {input_dir}")
        sys.exit(1)
    
    # 查找所有MTF文件
    print("正在搜索MTF文件...")
    mtf_files = find_mtf_files(input_dir)
    
    if not mtf_files:
        print("未找到MTF文件")
        return
    
    print(f"找到 {len(mtf_files)} 个MTF文件")
    
    # 构建extract_clamp3.py的命令

    script_path = (Path(__file__).resolve().parents[1] / 'clamp3' / 'extract_clamp3.py')

    if not os.path.exists(script_path):
        print(f"错误：找不到extract_clamp3.py脚本: {script_path}")
        sys.exit(1)

    cmd = [sys.executable, str(script_path)]

    # 添加epoch参数
    if args.epoch:
        cmd.extend(['--epoch', args.epoch])
    
    # 添加get_global参数
    if args.get_global:
        cmd.append('--get_global')
    
    # 添加输入和输出目录
    cmd.extend([input_dir, input_dir])  # 输出到同一目录
    
    print(f"执行命令: {' '.join(cmd)}")
    print("开始提取特征...")
    
    # 执行extract_clamp3.py
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print("特征提取完成!")
        print(result.stdout)

        
    except subprocess.CalledProcessError as e:
        print("特征提取失败:")
        print(e.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"执行过程中出现错误: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
