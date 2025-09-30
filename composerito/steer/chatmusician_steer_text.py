#!/usr/bin/env python
import os
import argparse
import torch

from composerito.models.ChatMusician import ChatMusicianLM
from composerito.steer.ChatMusicianCAA import install_activation_addition
from composerito.steer.chatmusician_producer import create_producer_chatmusician
from composerito.steer.generation import GenerationOrchestrator, TextPrinter, ABCWriter, XMLConverter

def load_vector(vectors_path: str, layer_key: str, composer: str) -> torch.Tensor:
    blob = torch.load(vectors_path, map_location="cpu")
    if "layers" not in blob:
        raise KeyError(f"Bad vector file structure: missing 'layers' in {vectors_path}")
    if layer_key not in blob["layers"]:
        ks = ", ".join(blob["layers"].keys())
        raise KeyError(f"No '{layer_key}' in vectors. Available: {ks}")
    layer_dict = blob["layers"][layer_key]
    if composer not in layer_dict:
        ks = ", ".join(layer_dict.keys())
        raise KeyError(f"No composer '{composer}' in '{layer_key}'. Available: {ks}")
    v = layer_dict[composer]
    if isinstance(v, torch.Tensor):
        return v.float()
    return torch.tensor(v, dtype=torch.float32)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="/deepfreeze/xunyijiang/models/ChatMusician",
                    help='HF repo 或本地目录，比如 "/deepfreeze/.../ChatMusician" 或 "m-a-p/ChatMusician"')
    ap.add_argument("--vectors", type=str, required=True,
                    help='提取好的向量文件 .pt (结构 {"layers":{"layer20":{"Bach":tensor,...}}})')
    ap.add_argument("--layer", type=int, required=True, help="注入层索引（与提取时一致）")
    ap.add_argument("--composer", type=str, required=True, help='作曲家 key，比如 "Bach"')
    ap.add_argument("--alpha", type=float, default=0.2, help="隐空间加法幅度（activation addition 强度）")
    ap.add_argument("--strength", type=float, default=1.0, help="语法保护概率融合强度（producer 里用）")
    ap.add_argument("--max-new", type=int, default=512, help="最大新生成 tokens")
    ap.add_argument("--prompt", type=str,
                    default="Human: Provide a musical piece that draws inspiration from Bach’s compositions. </s> Assistant:",
                    help="输入提示（建议与你提取时的模板一致）")
    ap.add_argument("--save-dir", type=str, default="out_chatmusician",
                    help="若指定，则保存 ABC 和 XML（会自动创建目录）")
    ap.add_argument("--target-composer", type=str, default=None,
                    help="目标作曲家（prompt中要生成的风格），用于构建路径。如果不指定，会尝试从prompt中自动提取")
    ap.add_argument("--print-only", action="store_true", help="只在终端打印，不保存文件")
    args = ap.parse_args()

    # 1) 加载模型
    cm = ChatMusicianLM(args.model)  # 内部会加载 tokenizer 与 model
    device_str = str(next(cm.model.parameters()).device)

    # 2) 加载 steering 向量
    layer_key = f"layer{args.layer}"
    v = load_vector(args.vectors, layer_key, args.composer)

    # 3) 安装中间层激活加法（与提取层一致）
    ctrl = install_activation_addition(
        cm.model,
        layer_idx=args.layer,
        steer_vec=v,
        alpha=args.alpha,
        normalize="match",   # 维持与该层隐态范数相近
        position="last"      # block 输出 residual（与我们捕获/提取的一致）
    )

    # 4) 生成配置（与原 inference/generation 风格一致）
    gen_cfg = {
        "temperature": 0.2,
        "top_k": 40,
        "top_p": 0.9,
        "repetition_penalty": 1.1,
        "max_new_tokens": args.max_new,
        "steering_strength": args.strength,     # 语法保护融合强度（你的 producer 里会用到）
        "eos_token_id": cm.tokenizer.eos_token_id,
    }

    # 5) 组装消费者（打印必开；可选保存 ABC/XML）
    consumers = [TextPrinter(enabled=True)]
    if not args.print_only and args.save_dir:
        # 构建正确的路径结构: run_time/composer=<target>/steer_by_<steering>/<coef>/
        from datetime import datetime
        run_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 如果没有指定target_composer，尝试从prompt中提取
        target_composer = args.target_composer
        if target_composer is None:
            # 更灵活的启发式提取，处理多种模式
            import re
            # 模式1: "from {composer}'s compositions"
            match = re.search(r"from (\w+)'s compositions", args.prompt, re.IGNORECASE)
            if not match:
                # 模式2: "inspiration from {composer}"
                match = re.search(r"inspiration from (\w+)", args.prompt, re.IGNORECASE)
            if not match:
                # 模式3: "{composer} compositions"
                match = re.search(r"(\w+) compositions", args.prompt, re.IGNORECASE)
            if not match:
                # 模式4: 直接查找常见作曲家名字
                composers = ['Bach', 'Beethoven', 'Mozart', 'Chopin', 'Debussy', 'Haydn', 'Liszt', 'Rachmaninoff', 'Ravel', 'Schubert', 'Schumann', 'Scriabin']
                for composer in composers:
                    if composer.lower() in args.prompt.lower():
                        match = type('Match', (), {'group': lambda self, x: composer})()
                        break
            
            if match:
                target_composer = match.group(1)
            else:
                target_composer = "Unknown"
        
        # 构建系数字符串
        coef = f"L{args.layer}_a{args.alpha}_s{args.strength}_maxnew{args.max_new}"
        
        # 构建完整路径
        full_save_dir = os.path.join(
            args.save_dir, 
            run_time,
            f"composer={target_composer}",
            f"steer_by_{args.composer}",
            coef
        )
        os.makedirs(full_save_dir, exist_ok=True)
        
        # Create custom ABC and XML writers that use the structured save directory
        class CustomABCWriter:
            """ABC Writer that saves both raw and cleaned ABC, cleaned goes to output_path."""
            
            def __init__(self, save_dir: str, filename: str):
                self.enabled = True
                self.save_dir = save_dir
                self.filename = filename
                self.full_content = []
                self.output_path = os.path.join(save_dir, filename.replace('.abc', ''))  # 注意：这是"基名"，不带扩展名
                
            def on_start(self, metadata):
                print(f"Custom ABC writer initialized: {self.output_path}")
                self.full_content = []
                
            def on_chunk(self, chunk):
                if chunk.tokens_added:
                    chars = ''.join(chr(token) for token in chunk.tokens_added if token < 128)
                    self.full_content.append(chars)
                    
            def on_end(self):
                # 1) 拼接原始流
                raw_text = ''.join(self.full_content)

                # 2) 保存 RAW
                raw_path = self.output_path + "_raw.abc"
                with open(raw_path, 'w', encoding='utf-8', newline='\n') as f:
                    f.write(raw_text)
                print(f"ABC raw file saved: {raw_path}")

                # 3) 清洗并保存 CLEANED（与 CLI clean_abc 行为保持一致）
                try:
                    from composerito.utils.clean_abc import normalize, ensure_min_header
                    cleaned = ensure_min_header(normalize(raw_text), title="ChatMusician Generated")
                except Exception:
                    # 兜底：若 clean_abc 不可用，就退化为去控制字节+去空行
                    import re
                    x = raw_text.replace('\r\n', '\n').replace('\r', '\n')
                    x = re.sub(r'[\x00-\x08\x0b-\x1f\x7f]+', '\n', x)
                    x = re.sub(r'\n{2,}', '\n', x)
                    cleaned = '\n'.join(ln.rstrip() for ln in x.split('\n') if ln.strip())

                clean_path = self.output_path + ".abc"
                with open(clean_path, 'w', encoding='utf-8', newline='\n') as f:
                    f.write(cleaned)
                print(f"ABC cleaned file saved: {clean_path}")
        
        class CustomXMLConverter:
            """XML Converter that saves to a specific directory instead of using paths.py logic."""
            
            def __init__(self, save_dir: str, xml_filename: str):
                self.enabled = True
                self.save_dir = save_dir
                self.xml_filename = xml_filename
                self.full_content = []  # 不再使用，但保持不改签名
                self.xml_path = os.path.join(save_dir, xml_filename)
                
            def on_start(self, metadata):
                print(f"Custom XML converter initialized: {self.xml_path}")
                self.full_content = []
                
            def on_chunk(self, chunk):
                # 不需要流式拼接，留空即可（保持接口）
                pass
                    
            def on_end(self):
                # 只在这里一次性做转换：读取已落盘的 CLEANED ABC，调用 CLI 生成 XML
                try:
                    import subprocess, sys, shutil

                    out_dir = os.path.dirname(self.xml_path)
                    base = self.xml_path[:-4] if self.xml_path.endswith(".xml") else self.xml_path
                    # 你的 ABCWriter 刚刚生成的清洗文件：<base>.abc
                    abc_path = base + ".abc"
                    if not os.path.exists(abc_path):
                        raise FileNotFoundError(f"Cleaned ABC not found: {abc_path}")

                    cmd = [sys.executable, "-m", "composerito.utils.abc2xml", "-o", out_dir, abc_path]
                    print(f"[XMLConverter] Running: {' '.join(cmd)}")
                    subprocess.run(cmd, check=True)

                    produced_xml = os.path.join(out_dir, os.path.splitext(os.path.basename(abc_path))[0] + ".xml")
                    if produced_xml != self.xml_path and os.path.exists(produced_xml):
                        try:
                            os.replace(produced_xml, self.xml_path)
                        except Exception:
                            shutil.copyfile(produced_xml, self.xml_path)
                            os.remove(produced_xml)

                    if os.path.exists(self.xml_path):
                        print(f"XML file saved: {self.xml_path}")
                    else:
                        print(f"[WARN] XML not found at expected path: {self.xml_path}")

                except Exception as e:
                    print(f"Error converting ABC to XML via CLI: {e}")
                    import traceback
                    traceback.print_exc()
        
        abc_filename = "generated.abc"
        xml_filename = "generated.xml"
        
        abc_writer = CustomABCWriter(full_save_dir, abc_filename)
        xml_writer = CustomXMLConverter(full_save_dir, xml_filename)
        consumers += [abc_writer, xml_writer]

    # 6) Producer + Orchestrator
    producer = create_producer_chatmusician(cm, args.prompt, ctrl, gen_cfg)
    meta = {"composer": f"ChatMusician|{args.composer}", **gen_cfg, "device": device_str}
    orch = GenerationOrchestrator(consumers)
    orch.run_generation(producer, meta)

    print("\n[Done] steering finished.")

if __name__ == "__main__":
    main()
