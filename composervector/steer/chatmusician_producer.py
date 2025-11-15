# steer/chatmusician_producer.py
import time, torch, numpy as np
from dataclasses import dataclass
from typing import Iterator, Dict, Any, List, Optional
from .ChatMusicianCAA import (
    build_melody_mask_from_tokenizer,
    fuse_probs_melody_only,
    safe_normalize_probs, simple_top_k_sampling, simple_top_p_sampling, simple_temperature_sampling,
)

@dataclass
class GenerationChunk:
    step: int
    tokens_added: List[int]
    patch_hidden: Optional[torch.Tensor]
    total_duration: float
    is_final: bool=False
    full_text: str=""

@torch.no_grad()
def create_producer_chatmusician(
    cm,                      # models.ChatMusician.ChatMusicianLM 实例
    prompt_text: str,
    controller,              # ActivationAdditionController（已安装到 cm.model）
    gen_cfg: Dict[str,Any],  # 包含 temperature/top_k/top_p/max_new_tokens/repetition_penalty/steering_strength 等
) -> Iterator[GenerationChunk]:

    tokenizer = cm.tokenizer
    device = cm.device
    t0=time.time()
    step=0

    # 编码 prompt，先走一次提示前向（不加风格）
    controller.disable()
    enc = cm.encode(prompt_text)
    out_logits, past = cm.step(enc["input_ids"], past_key_values=None, use_cache=True)
    last_token = enc["input_ids"][:,-1:]
    full_ids = enc["input_ids"].clone()

    # melody mask（若未给就自动构建）
    melody_mask = gen_cfg.get("melody_mask", None)
    if melody_mask is None:
        melody_mask = build_melody_mask_from_tokenizer(tokenizer)

    TOP_K = gen_cfg.get("top_k", 40)
    TOP_P = gen_cfg.get("top_p", 0.9)
    TEMP  = gen_cfg.get("temperature", 0.8)
    MAX_NEW = gen_cfg.get("max_new_tokens", 2048)
    REP = gen_cfg.get("repetition_penalty", 1.0)
    STEER = gen_cfg.get("steering_strength", 1.0)
    EOS_ID = gen_cfg.get("eos_token_id", tokenizer.eos_token_id)

    # 先把 prompt 打印给 TextPrinter（字符级）
    yield GenerationChunk(
        step=0, tokens_added=[ord(c) for c in prompt_text if ord(c)<128],
        patch_hidden=None, total_duration=time.time()-t0, is_final=False, full_text=prompt_text
    )
    full_text = prompt_text
    generated: List[int] = []

    for i in range(MAX_NEW):
        step += 1

        # base：关闭 hook
        controller.disable()
        logits_base, _ = cm.step(last_token, past, use_cache=True)

        # style：启用 hook，并把 style 的 past 用作下一步状态
        controller.enable()
        logits_style, past_next = cm.step(last_token, past, use_cache=True)
        controller.disable()

        if REP!=1.0 and len(generated)>0:
            for tid in set(generated):
                logits_base[0, tid] /= REP
                logits_style[0, tid] /= REP

        p_base = torch.softmax(logits_base / max(TEMP,1e-8), dim=-1)[0].detach().cpu().numpy()
        p_style= torch.softmax(logits_style/ max(TEMP,1e-8), dim=-1)[0].detach().cpu().numpy()

        probs = fuse_probs_melody_only(p_base, p_style, melody_mask, strength=STEER)
        probs = safe_normalize_probs(probs)
        probs = simple_top_k_sampling(probs, TOP_K) if TOP_K>0 else probs
        probs = safe_normalize_probs(probs)
        probs = simple_top_p_sampling(probs, TOP_P) if TOP_P<1.0 else probs
        probs = safe_normalize_probs(probs)

        next_id = int(np.random.choice(len(probs), p=probs))
        generated.append(next_id)
        last_token = torch.tensor([[next_id]], device=device, dtype=torch.long)
        past = past_next
        full_ids = torch.cat([full_ids, last_token], dim=-1)

        # 终止
        if EOS_ID is not None and next_id==int(EOS_ID):
            txt = cm.decode(full_ids[0][enc["input_ids"].shape[1]:].tolist())
            yield GenerationChunk(step=step, tokens_added=[], patch_hidden=None,
                                  total_duration=time.time()-t0, is_final=True, full_text=prompt_text+txt)
            return

        # 流式吐出“新增字符”
        delta_txt = cm.decode([next_id])
        full_text += delta_txt
        yield GenerationChunk(
            step=step,
            tokens_added=[ord(c) for c in delta_txt if ord(c)<128],
            patch_hidden=None,
            total_duration=time.time()-t0,
            is_final=False,
            full_text=full_text
        )

    # 达到长度上限
    yield GenerationChunk(step=step, tokens_added=[], patch_hidden=None,
                          total_duration=time.time()-t0, is_final=True, full_text=full_text)
