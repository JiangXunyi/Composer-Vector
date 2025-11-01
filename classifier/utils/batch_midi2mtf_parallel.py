#!/usr/bin/env python3
"""
并行批量转换MIDI文件为MTF格式
适用于深层嵌套目录结构，每个目录可能只有少量文件
"""

import os
import sys
import math
import mido
import argparse
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
from pathlib import Path

def parse_args():
    parser = argparse.ArgumentParser(description="并行转换MIDI文件为MTF格式")
    parser.add_argument(
        "input_dir",
        type=str,
        help="包含MIDI文件的根目录"
    )
    parser.add_argument(
        "--m3_compatible",
        action="store_true",
        help="启用M3兼容模式（移除元数据）"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=cpu_count(),
        help=f"并行工作进程数（默认：{cpu_count()}）"
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="静默模式，减少输出信息"
    )
    return parser.parse_args()

def msg_to_str(msg):
    """将MIDI消息转换为字符串"""
    str_msg = ""
    for key, value in msg.dict().items():
        str_msg += " " + str(value)
    return str_msg.strip().encode('unicode_escape').decode('utf-8')

def convert_single_midi(args):
    """转换单个MIDI文件"""
    midi_file, m3_compatible, quiet = args
    
    try:
        # 生成输出文件路径
        mtf_file = str(Path(midi_file).with_suffix('.mtf'))
        
        # 如果MTF文件已存在，跳过
        if os.path.exists(mtf_file):
            return f"SKIP: {midi_file} (MTF already exists)"
        
        # 加载MIDI文件
        mid = mido.MidiFile(midi_file)
        msg_list = ["ticks_per_beat " + str(mid.ticks_per_beat)]

        # 转换MIDI消息
        for msg in mid.merged_track:
            if m3_compatible and msg.is_meta:
                if msg.type in ["text", "copyright", "track_name", "instrument_name", 
                                "lyrics", "marker", "cue_marker", "device_name"]:
                    continue
            str_msg = msg_to_str(msg)
            msg_list.append(str_msg)
        
        # 写入MTF文件
        mtf_content = "\n".join(msg_list)
        with open(mtf_file, 'w', encoding='utf-8') as f:
            f.write(mtf_content)
        
        return f"OK: {midi_file}"
        
    except Exception as e:
        return f"ERROR: {midi_file} - {str(e)}"

def find_midi_files(input_dir):
    """递归查找所有MIDI文件"""
    midi_files = []
    for root, dirs, files in os.walk(input_dir):
        for file in files:
            if file.lower().endswith(('.mid', '.midi')):
                midi_files.append(os.path.join(root, file))
    return midi_files

def main():
    args = parse_args()
    
    input_dir = os.path.abspath(args.input_dir)
    if not os.path.exists(input_dir):
        print(f"错误：输入目录不存在: {input_dir}")
        sys.exit(1)
    
    # 查找所有MIDI文件
    if not args.quiet:
        print("正在搜索MIDI文件...")
    
    midi_files = find_midi_files(input_dir)
    
    if not midi_files:
        print("未找到MIDI文件")
        return
    
    if not args.quiet:
        print(f"找到 {len(midi_files)} 个MIDI文件")
        print(f"使用 {args.workers} 个并行进程")
    
    # 准备参数列表
    task_args = [(f, args.m3_compatible, args.quiet) for f in midi_files]
    
    # 并行处理
    success_count = 0
    skip_count = 0
    error_count = 0
    
    with Pool(processes=args.workers) as pool:
        if args.quiet:
            # 静默模式，不显示进度条
            results = pool.map(convert_single_midi, task_args)
        else:
            # 显示进度条
            results = []
            for result in tqdm(pool.imap(convert_single_midi, task_args), 
                             total=len(task_args), 
                             desc="转换MIDI文件"):
                results.append(result)
    
    # 统计结果
    for result in results:
        if result.startswith("OK:"):
            success_count += 1
        elif result.startswith("SKIP:"):
            skip_count += 1
        elif result.startswith("ERROR:"):
            error_count += 1
            if not args.quiet:
                print(result)
    
    # 输出统计
    print(f"\n转换完成:")
    print(f"  成功: {success_count}")
    print(f"  跳过: {skip_count}")
    print(f"  错误: {error_count}")
    print(f"  总计: {len(midi_files)}")

if __name__ == "__main__":
    main()