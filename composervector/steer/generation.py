"""
Producer/Consumer architecture for clean separation of generation and side effects.
Based on the reference NotaGen steering implementation.

Producer: Yields uniform chunks with no side effects (no prints, no file writes).
Consumers: Handle side effects like printing, saving, activation collection.
Orchestrator: Coordinates producer and consumers.
"""
import time
import torch
import numpy as np
import os
from typing import Iterator, Dict, Any, List, Optional, Protocol
from dataclasses import dataclass
from datetime import datetime


@dataclass
class GenerationChunk:
    """Uniform chunk produced by generator - document the contract here."""
    step: int                           # Generation step index
    tokens_added: List[int]             # Newly sampled tokens/patch
    patch_hidden: Optional[torch.Tensor] # Hidden states for last generated patch (if available)
    total_duration: float               # Total generation time so far
    is_final: bool = False              # True if this is the final chunk
    full_text: str = ""                 # Full generated text so far
    

def safe_normalize_probs(probs):
    """Safely normalize probabilities to avoid NaN/inf issues."""
    epsilon = 1e-12
    probs = np.array(probs, dtype=np.float64)
    probs = np.where(np.isnan(probs) | (probs < 0), 0, probs)
    probs = probs + epsilon
    s = probs.sum()
    if s > 0:
        probs = probs / s
    else:
        probs = np.zeros_like(probs)
        probs[0] = 1.0
    return probs


def simple_top_k_sampling(probs, top_k):
    """Simple top-k sampling implementation."""
    if top_k <= 0:
        return probs
    sorted_indices = np.argsort(probs)[::-1]
    probs_copy = np.zeros_like(probs)
    probs_copy[sorted_indices[:top_k]] = probs[sorted_indices[:top_k]]
    return probs_copy


def simple_top_p_sampling(probs, top_p):
    """Simple top-p sampling implementation."""
    if top_p >= 1.0:
        return probs
    sorted_indices = np.argsort(probs)[::-1]
    sorted_probs = probs[sorted_indices]
    cumsum_probs = np.cumsum(sorted_probs)
    cutoff = np.where(cumsum_probs > top_p)[0]
    if len(cutoff) > 0:
        cutoff_idx = cutoff[0]
        probs_copy = np.zeros_like(probs)
        probs_copy[sorted_indices[:cutoff_idx+1]] = probs[sorted_indices[:cutoff_idx+1]]
        return probs_copy
    return probs


def simple_temperature_sampling(probs, temperature):
    """Simple temperature sampling implementation."""
    if temperature <= 0:
        return np.argmax(probs)
    probs = np.power(probs, 1.0/temperature)
    probs = safe_normalize_probs(probs)
    return np.random.choice(len(probs), p=probs)


class Consumer(Protocol):
    """Protocol for all consumers that process generation chunks."""
    
    def on_start(self, metadata: Dict[str, Any]) -> None:
        """Called once before generation starts."""
        pass
        
    def on_chunk(self, chunk: GenerationChunk) -> None:
        """Called for each generation chunk."""
        pass
        
    def on_end(self) -> None:
        """Called once after generation ends (for flush/close)."""
        pass


class TextPrinter:
    """Consumer that prints generated text to stdout."""
    
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        
    def on_start(self, metadata: Dict[str, Any]) -> None:
        if self.enabled:
            print(f"=== Generation started: {metadata.get('composer', 'unknown')} ===")
            
    def on_chunk(self, chunk: GenerationChunk) -> None:
        if self.enabled and chunk.tokens_added:
            # Convert tokens to characters and print
            chars = ''.join(chr(token) for token in chunk.tokens_added if token < 128)
            print(chars, end='', flush=True)
            
    def on_end(self) -> None:
        if self.enabled:
            print("\n=== Generation complete ===")


class AudioWriter:
    """Consumer that saves audio outputs."""
    
    def __init__(self, enabled: bool = False, output_path: Optional[str] = None):
        self.enabled = enabled
        self.output_path = output_path
        self.full_content = []
        
    def on_start(self, metadata: Dict[str, Any]) -> None:
        if self.enabled:
            print(f"Audio writer initialized: {self.output_path}")
            self.full_content = []
            
    def on_chunk(self, chunk: GenerationChunk) -> None:
        if self.enabled and chunk.tokens_added:
            chars = ''.join(chr(token) for token in chunk.tokens_added if token < 128)
            self.full_content.append(chars)
            
    def on_end(self) -> None:
        if self.enabled and self.output_path:
            full_text = ''.join(self.full_content)
            with open(self.output_path, 'w') as f:
                f.write(full_text)
            print(f"Audio saved to: {self.output_path}")


class ABCWriter:
    """Consumer that saves generated ABC content to files."""

    def __init__(self, enabled: bool = False, composer: str = "unknown", run_ts: str = "", generation_index: int = 0, genre: str = "unknown"):
        self.enabled = enabled
        self.composer = composer
        self.run_ts = run_ts
        self.generation_index = generation_index
        self.genre = genre
        self.full_content = []
        self.output_path = None
        
    def on_start(self, metadata: Dict[str, Any]) -> None:
        if self.enabled:
            from composervector.utils.paths import output_abc_file, ensure_composer_dir
            ensure_composer_dir(self.composer, self.run_ts)
            self.output_path = output_abc_file(self.composer, self.run_ts, self.genre, self.generation_index)
            print(f"ABC writer initialized: {self.output_path}")
            self.full_content = []
            
    def on_chunk(self, chunk: GenerationChunk) -> None:
        if self.enabled and chunk.tokens_added:
            chars = ''.join(chr(token) for token in chunk.tokens_added if token < 128)
            self.full_content.append(chars)
            
    def on_end(self) -> None:
        if self.enabled and self.output_path:
            full_text = ''.join(self.full_content)
            with open(self.output_path, 'w', encoding='utf-8') as f:
                f.write(full_text)
            print(f"ABC file saved: {self.output_path}")



class XMLConverter:
    """Consumer that converts generated ABC to XML using abc2xml."""
    
    def __init__(self, enabled: bool = False, composer: str = "unknown", run_ts: str = "", generation_index: int = 0, genre: str = "unknown"):
        self.enabled = enabled
        self.composer = composer
        self.run_ts = run_ts
        self.generation_index = generation_index
        self.genre = genre
        self.full_content = []
        self.abc_path = None
        self.xml_path = None
        
    def on_start(self, metadata: Dict[str, Any]) -> None:
        if self.enabled:
            from composervector.utils.paths import output_abc_file, output_xml_file, ensure_composer_dir
            ensure_composer_dir(self.composer, self.run_ts)
            self.abc_path = output_abc_file(self.composer, self.run_ts, self.genre, self.generation_index)
            self.xml_path = output_xml_file(self.composer, self.run_ts, self.genre, self.generation_index)
            print(f"XML converter initialized: {self.abc_path} -> {self.xml_path}")
            self.full_content = []
            
    def on_chunk(self, chunk: GenerationChunk) -> None:
        if self.enabled and chunk.tokens_added:
            chars = ''.join(chr(token) for token in chunk.tokens_added if token < 128)
            self.full_content.append(chars)
            
    def on_end(self) -> None:
        if self.enabled and self.abc_path and self.xml_path:
            full_text = ''.join(self.full_content)
            
            try:
                # Import abc2xml utilities
                from composervector.utils.abc2xml import getXmlDocs
                import os
                
                # First save the ABC content to a temporary file for processing
                temp_abc_path = self.abc_path + ".temp"
                with open(temp_abc_path, 'w', encoding='utf-8') as f:
                    f.write(full_text)
                
                # Convert ABC to XML using abc2xml utilities
                xml_docs = getXmlDocs(full_text, skip=0, num=1, rOpt=False, bOpt=False, fOpt=False)
                
                if xml_docs:
                    xml_doc = xml_docs[0]
                    
                    # Convert XML document to string
                    from composervector.utils.abc2xml import fixDoctype
                    xml_str = fixDoctype(xml_doc)
                    
                    # Save XML file
                    with open(self.xml_path, 'w', encoding='utf-8') as f:
                        f.write(xml_str)
                    
                    print(f"XML file saved: {self.xml_path}")
                else:
                    print(f"Warning: Could not convert ABC to XML for {self.abc_path}")
                
                # Clean up temporary file
                if os.path.exists(temp_abc_path):
                    os.remove(temp_abc_path)
                    
            except Exception as e:
                print(f"Error converting ABC to XML: {e}")
                import traceback
                traceback.print_exc()


class GenerationOrchestrator:
    """Orchestrates producer and consumers."""
    
    def __init__(self, consumers: List[Consumer]):
        self.consumers = consumers
        
    def run_generation(self, producer: Iterator[GenerationChunk], metadata: Dict[str, Any]) -> None:
        """Run generation with all consumers."""
        
        # Initialize all consumers
        for consumer in self.consumers:
            consumer.on_start(metadata)
            
        try:
            # Process all chunks
            for chunk in producer:
                for consumer in self.consumers:
                    consumer.on_chunk(chunk)
                    
                if chunk.is_final:
                    break
                    
        finally:
            # Ensure cleanup happens even on error
            for consumer in self.consumers:
                consumer.on_end()


def generate_with_steering(model, patches, steering_vector, steering_strength, top_k=0, top_p=1, temperature=1.0, device='cuda', use_norm=True, use_cache=True):
    """
    Generate next patch with steering vector applied.
    Based on the reference implementation with KV cache support.
    """
    PATCH_SIZE = 16  # From config
    
    if patches.shape[-1] % PATCH_SIZE != 0:
        tokens = patches[:,:,-(patches.shape[-1]%PATCH_SIZE):].squeeze(0, 1)
        tokens = torch.cat((torch.tensor([model.bos_token_id], device=device), tokens), dim=-1)
        patches = patches[:,:,:-(patches.shape[-1]%PATCH_SIZE)]
    else:
        tokens = torch.tensor([model.bos_token_id], device=device)

    patches = patches.reshape(len(patches), -1, PATCH_SIZE)
    
    # Get patch-level features with optional caching
    with torch.no_grad():
        current_patch_count = patches.shape[1]
        
        if use_cache and hasattr(model, 'patch_cache'):
            # 使用缓存的patch编码逻辑
            if (model.patch_cache['encoded_patches'] is not None and 
                model.patch_cache['cache_length'] == current_patch_count - 1):
                # 只需要编码最后一个patch
                last_patch = patches[:, -1:, :]
                outputs = model.patch_level_decoder(
                    last_patch, 
                    past_key_values=model.patch_cache['past_key_values'],
                    use_cache=True
                )
                new_encoded_patch = outputs["last_hidden_state"]
                
                # 更新缓存
                model.patch_cache['encoded_patches'] = torch.cat([
                    model.patch_cache['encoded_patches'], 
                    new_encoded_patch
                ], dim=1)
                model.patch_cache['past_key_values'] = outputs.get("past_key_values")
                model.patch_cache['cache_length'] = current_patch_count
                
                encoded_patches = model.patch_cache['encoded_patches']
            else:
                # 重新计算所有patches
                outputs = model.patch_level_decoder(patches, use_cache=True)
                encoded_patches = outputs["last_hidden_state"]
                
                # 更新缓存
                model.patch_cache['encoded_patches'] = encoded_patches
                model.patch_cache['past_key_values'] = outputs.get("past_key_values")
                model.patch_cache['cache_length'] = current_patch_count
        else:
            # 传统方式，不使用缓存
            encoded_patches = model.patch_level_decoder(patches)["last_hidden_state"]
        
        # Apply steering to the last patch representation with normalization
        if steering_vector is not None and steering_strength > 0:
            steering_vector = steering_vector.to(device)
            # Normalize steering vector to prevent over-steering
            steering_norm = torch.norm(steering_vector)
            original_norm = torch.norm(encoded_patches[0, -1, :])
            
            if use_norm:
                h_s = steering_strength * steering_vector + encoded_patches[0, -1, :]
                h_s = h_s / torch.norm(h_s) * original_norm
                encoded_patches[0, -1, :] = h_s
            else:
                effective_strength = steering_strength * (original_norm / (steering_norm + 1e-8)) * 0.1
                encoded_patches[0, -1, :] = encoded_patches[0, -1, :] + effective_strength * steering_vector
    
    generated_patch = []
    
    # Generate characters for this patch with optional char-level caching
    char_past_key_values = None
    with torch.no_grad():
        while True:
            if use_cache and hasattr(model.char_level_decoder, 'generate_with_cache'):
                prob, char_past_key_values = model.char_level_decoder.generate_with_cache(
                    encoded_patches[0][-1], tokens, past_key_values=char_past_key_values
                )
                prob = prob.cpu().detach().numpy()
            else:
                prob = model.char_level_decoder.generate(encoded_patches[0][-1], tokens).cpu().detach().numpy()
            
            prob = safe_normalize_probs(prob)
            prob = simple_top_k_sampling(prob, top_k) if top_k > 0 else prob
            prob = safe_normalize_probs(prob)
            prob = simple_top_p_sampling(prob, top_p) if top_p < 1.0 else prob
            prob = safe_normalize_probs(prob)
            token = simple_temperature_sampling(prob, temperature)
            
            generated_patch.append(token)

            if len(tokens) >= PATCH_SIZE:
                break
            else:
                tokens = torch.cat((tokens, torch.tensor([token], device=device)), dim=0)
    
    return generated_patch


# # 旋律相关字符：音名、升降还原、八度标记、连线与装饰的一部分（保守起步）
_MELODY_CHARS = set(list("ABCDEFGabcdefg^_='.,-"))

# 强制判为“语法”的字符：头部字段、分隔符、数字、时值斜杠、空白/换行等
_GRAMMAR_CHARS = set(list("KMLQVXTZCI") +      # 常见头字段首字母
                     list("|:") +            # 小节线与重复标记
                     list(" \t\r\n") +         # 空白
                     list("0123456789/"))      # 时值数字和斜杠

def build_melody_mask_ascii(vocab_size=128):
    melody_mask = np.zeros(vocab_size, dtype=bool)
    for i in range(vocab_size):
        ch = chr(i)
        if ch in _MELODY_CHARS:
            melody_mask[i] = True
    # 语法字符一票否决（即使也在旋律集合里，也强制不加偏置）
    for ch in _GRAMMAR_CHARS:
        if ord(ch) < vocab_size:
            melody_mask[ord(ch)] = False
    return melody_mask

# 全局常量：长度=128 的布尔数组
MELODY_MASK_ASCII = build_melody_mask_ascii()

def fuse_probs_melody_only(p_base: np.ndarray,
                           p_style: np.ndarray,
                           melody_mask: np.ndarray,
                           strength: float = 1.0) -> np.ndarray:
    """
    只对旋律 token 子集做 log 概率差分融合；语法 token 概率保持 base 不变，
    且保持语法与旋律两大类的总概率质量不改变（避免格式被稀释）。
    """
    eps = 1e-12
    pb = safe_normalize_probs(p_base)
    ps = safe_normalize_probs(p_style)
    m = melody_mask

    if strength <= 0.0:
        return pb

    # 计算 melody 子集的 log-差分
    log_pb_m = np.log(pb[m] + eps)
    log_ps_m = np.log(ps[m] + eps)
    # s_m ∝ pb_m * exp( strength * (log_ps - log_pb) )
    s_m = pb[m] * np.exp(strength * (log_ps_m - log_pb_m))

    # 归一到“原本旋律总质量”以不影响语法 token 的绝对概率和
    sum_pb_m = pb[m].sum()
    sum_s_m = s_m.sum()
    if sum_s_m > 0:
        s_m = s_m * (sum_pb_m / sum_s_m)
    # 汇总：语法保持 base，旋律替换为 s_m
    out = pb.copy()
    out[m] = s_m
    # 现在 out 的总和与 pb 完全一致（=1）
    return out

def generate_with_steering_abc_protected(model, patches, steering_vector, steering_strength,
                           top_k=0, top_p=1, temperature=1.0, device='cuda', use_norm=True, use_cache=True):
    """
    单步生成一个 patch；对字符级分布做“语法保护 + 只旋律加偏置”的差分融合。
    """
    PATCH_SIZE = 16  # From config

    if patches.shape[-1] % PATCH_SIZE != 0:
        tokens = patches[:,:,-(patches.shape[-1]%PATCH_SIZE):].squeeze(0, 1)
        tokens = torch.cat((torch.tensor([model.bos_token_id], device=device), tokens), dim=-1)
        patches = patches[:,:,:-(patches.shape[-1]%PATCH_SIZE)]
    else:
        tokens = torch.tensor([model.bos_token_id], device=device)

    patches = patches.reshape(len(patches), -1, PATCH_SIZE)

    with torch.no_grad():
        # Get patch-level features with optional caching (同generate_with_steering逻辑)
        current_patch_count = patches.shape[1]
        
        if use_cache and hasattr(model, 'patch_cache'):
            # 使用缓存的patch编码逻辑
            if (model.patch_cache['encoded_patches'] is not None and 
                model.patch_cache['cache_length'] == current_patch_count - 1):
                # 只需要编码最后一个patch
                last_patch = patches[:, -1:, :]
                outputs = model.patch_level_decoder(
                    last_patch, 
                    past_key_values=model.patch_cache['past_key_values'],
                    use_cache=True
                )
                new_encoded_patch = outputs["last_hidden_state"]
                
                # 更新缓存
                model.patch_cache['encoded_patches'] = torch.cat([
                    model.patch_cache['encoded_patches'], 
                    new_encoded_patch
                ], dim=1)
                model.patch_cache['past_key_values'] = outputs.get("past_key_values")
                model.patch_cache['cache_length'] = current_patch_count
                
                encoded = model.patch_cache['encoded_patches']
            else:
                # 重新计算所有patches
                outputs = model.patch_level_decoder(patches, use_cache=True)
                encoded = outputs["last_hidden_state"]
                
                # 更新缓存
                model.patch_cache['encoded_patches'] = encoded
                model.patch_cache['past_key_values'] = outputs.get("past_key_values")
                model.patch_cache['cache_length'] = current_patch_count
        else:
            # 传统方式，不使用缓存
            encoded = model.patch_level_decoder(patches)["last_hidden_state"]  # [1, T, H]
            
        h_base = encoded[0, -1, :].clone()

        # 如果需要 steering，构造 h_style；否则直接用 base
        if steering_vector is not None and steering_strength > 0:
            sv = steering_vector.to(device)
            if use_norm:
                original_norm = torch.norm(h_base)
                h_style = steering_strength * sv + h_base
                h_style = h_style / torch.norm(h_style) * (original_norm + 1e-8)
            else:
                steering_norm = torch.norm(sv) + 1e-8
                scale = steering_strength * (torch.norm(h_base) / steering_norm) * 0.1
                h_style = h_base + scale * sv
        else:
            h_style = h_base

    generated_patch = []
    
    # Initialize cache for char-level generation
    char_past_key_values_base = None
    char_past_key_values_style = None

    with torch.no_grad():
        while True:
            # ---- 两路分布：base 与 style ----
            if use_cache and hasattr(model.char_level_decoder, 'generate_with_cache'):
                p_base, char_past_key_values_base = model.char_level_decoder.generate_with_cache(
                    h_base, tokens, past_key_values=char_past_key_values_base
                )
                p_base = p_base.cpu().detach().numpy()
                
                p_style, char_past_key_values_style = model.char_level_decoder.generate_with_cache(
                    h_style, tokens, past_key_values=char_past_key_values_style
                )
                p_style = p_style.cpu().detach().numpy()
            else:
                p_base = model.char_level_decoder.generate(h_base, tokens).cpu().detach().numpy()
                p_style = model.char_level_decoder.generate(h_style, tokens).cpu().detach().numpy()

            probs = fuse_probs_melody_only(p_base, p_style, MELODY_MASK_ASCII, steering_strength)

            probs = safe_normalize_probs(probs)
            probs = simple_top_k_sampling(probs, top_k) if top_k > 0 else probs
            probs = safe_normalize_probs(probs)
            probs = simple_top_p_sampling(probs, top_p) if top_p < 1.0 else probs
            probs = safe_normalize_probs(probs)

            token = simple_temperature_sampling(probs, temperature)

            generated_patch.append(token)

            if len(tokens) >= PATCH_SIZE:
                break
            else:
                tokens = torch.cat((tokens, torch.tensor([token], device=device)), dim=0)

    return generated_patch


def create_producer(
    model, 
    patchilizer, 
    input_patches: torch.Tensor, 
    generation_config: Dict[str, Any],
    device: str = 'cuda'
) -> Iterator[GenerationChunk]:
    """
    Producer function that yields generation chunks with no side effects.
    Closely follows the reference inference_with_steering implementation.
    """
    # Extract generation parameters
    PATCH_SIZE = generation_config.get('patch_size', 16)
    PATCH_LENGTH = generation_config.get('patch_length', 1024)
    TOP_K = generation_config.get('top_k', 9)
    TOP_P = generation_config.get('top_p', 0.9)
    TEMPERATURE = generation_config.get('temperature', 1.2)
    steering_vector = generation_config.get('steering_vector')
    steering_strength = generation_config.get('steering_strength', 0.0)
    max_time = generation_config.get('max_time', 20 * 60)  # 20 minutes
    max_length = generation_config.get('max_length', 2048)
    abc_protected = generation_config.get('abc_protected', True)
    use_cache = generation_config.get('use_cache', True)
    
    gen_fn = generate_with_steering_abc_protected if abc_protected else generate_with_steering
    
    # 在生成开始时清除缓存
    if use_cache and hasattr(model, 'clear_cache'):
        model.clear_cache()
    
    start_time = time.time()
    step = 0
    
    current_patches = input_patches.clone()
    byte_list = []
    
    # Initialize byte_list with initial prompt
    for token in current_patches.flatten():
        if token.item() < 128:  # Valid ASCII
            byte_list.append(chr(token.item()))
    
    # Print initial prompt (following reference implementation)
    initial_text = ''.join(byte_list)
    print(initial_text, end='', flush=True)
    
    # Repetition detection (from reference)
    recent_patches = []
    repetition_threshold = 5
    tunebody_flag = False
    cut_index = None
    
    while True:
        step += 1
        current_duration = time.time() - start_time
        
        # Check termination conditions
        if current_duration > max_time:
            print(f"\n[Info] Time limit reached ({max_time/60:.1f} minutes)")
            break
            
        if len(byte_list) > max_length:
            print(f"\n[Info] Length limit reached ({max_length} chars)")
            break
            
        # Check if we need to boost randomness due to recent repetition
        boost_temp = False
        if len(recent_patches) >= 3:
            recent_content = ''.join(recent_patches[-3:])
            if recent_content.count(recent_patches[-1]) >= 2:
                boost_temp = True
                
        # Adjust temperature dynamically (from reference)
        current_temp = TEMPERATURE * 1.8 if boost_temp else TEMPERATURE
        current_top_p = min(TOP_P * 1.2, 0.95) if boost_temp else TOP_P
        
        try:
            # Generate next patch with steering
            predicted_patch = gen_fn(
                model,
                current_patches.unsqueeze(0),
                steering_vector,
                steering_strength,
                top_k=TOP_K,
                top_p=current_top_p,
                temperature=current_temp,
                device=device,
                use_cache=use_cache
            )
            
            # Special handling for tunebody (from reference)
            if not tunebody_flag and patchilizer.decode([predicted_patch]).startswith('[r:'):
                tunebody_flag = True
                r0_patch = torch.tensor([ord(c) for c in '[r:0/']).unsqueeze(0).to(device)
                temp_input_patches = torch.concat([current_patches, r0_patch], axis=-1)
                predicted_patch = gen_fn(
                    model,
                    temp_input_patches.unsqueeze(0),
                    steering_vector,
                    steering_strength,
                    top_k=TOP_K,
                    top_p=current_top_p,
                    temperature=current_temp,
                    device=device,
                    use_cache=use_cache
                )
                predicted_patch = [ord(c) for c in '[r:0/'] + predicted_patch
            
            # Check for end token
            if predicted_patch[0] == patchilizer.bos_token_id and predicted_patch[1] == patchilizer.eos_token_id:
                yield GenerationChunk(
                    step=step,
                    tokens_added=predicted_patch,
                    patch_hidden=None,
                    total_duration=current_duration,
                    is_final=True,
                    full_text=''.join(byte_list)
                )
                break
            
            # Decode patch and update byte_list
            next_patch = patchilizer.decode([predicted_patch])

            # Check for repetition (from reference)
            recent_patches.append(next_patch)
            if len(recent_patches) > repetition_threshold:
                recent_patches.pop(0)
                
            # Detect excessive repetition
            if len(recent_patches) == repetition_threshold and len(set(recent_patches)) == 1:
                print(f"\n[Warning] Detected repetitive generation: '{next_patch}'. Breaking loop to prevent infinite repetition.")
                break
            
            # Add to byte_list
            for char in next_patch:
                byte_list.append(char)
            
            # Get patch-level hidden states if available
            patch_hidden = None
            if hasattr(model, 'patch_level_decoder'):
                with torch.no_grad():
                    patches_reshaped = current_patches.reshape(1, -1, PATCH_SIZE)
                    encoded_patches = model.patch_level_decoder(patches_reshaped)["last_hidden_state"]
                    patch_hidden = encoded_patches[0, -1, :].cpu()
            
            # Clean up patch (from reference)
            patch_end_flag = False
            for j in range(len(predicted_patch)):
                if patch_end_flag:
                    predicted_patch[j] = patchilizer.special_token_id
                if predicted_patch[j] == patchilizer.eos_token_id:
                    patch_end_flag = True

            # Add predicted patch to current patches
            predicted_tensor = torch.tensor([predicted_patch], device=device)
            current_patches = torch.cat([current_patches, predicted_tensor], dim=1)
            
            # Yield chunk
            yield GenerationChunk(
                step=step,
                tokens_added=predicted_patch,
                patch_hidden=patch_hidden,
                total_duration=current_duration,
                is_final=False,
                full_text=''.join(byte_list)
            )
            
            # Stream generation handling (from reference)
            if current_patches.shape[1] >= PATCH_LENGTH * PATCH_SIZE:
                print('\n[Info] Stream generating...')
                abc_code = ''.join(byte_list)
                abc_lines = abc_code.split('\n')

                tunebody_index = None
                for i, line in enumerate(abc_lines):
                    if line.startswith('[r:') or line.startswith('[V:'):
                        tunebody_index = i
                        break
                        
                if tunebody_index is None or tunebody_index == len(abc_lines) - 1:
                    break

                metadata_lines = abc_lines[:tunebody_index]
                tunebody_lines = abc_lines[tunebody_index:]

                metadata_lines = [line + '\n' for line in metadata_lines]
                if not abc_code.endswith('\n'):
                    tunebody_lines = [tunebody_lines[i] + '\n' for i in range(len(tunebody_lines) - 1)] + [tunebody_lines[-1]]
                else:
                    tunebody_lines = [tunebody_lines[i] + '\n' for i in range(len(tunebody_lines))]

                if cut_index is None:
                    cut_index = len(tunebody_lines) // 2

                abc_code_slice = ''.join(metadata_lines + tunebody_lines[-cut_index:])
                new_input_patches = patchilizer.encode_generate(abc_code_slice)
                new_input_patches = [item for sublist in new_input_patches for item in sublist]
                current_patches = torch.tensor([new_input_patches], device=device)
                current_patches = current_patches.reshape(1, -1)
                
                # Update byte_list to match the sliced content
                byte_list = list(abc_code_slice)
            
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"\n[Error] CUDA out of memory at step {step}. Attempting cleanup...")
                torch.cuda.empty_cache()
                # Try to continue with smaller batch or break
                break
            else:
                print(f"\n[Error] Generation error at step {step}: {e}")
                break
        except Exception as e:
            print(f"\n[Error] Generation error at step {step}: {e}")
            break
            
    # Final cleanup
    torch.cuda.empty_cache()
    
    # Final chunk if we haven't sent one yet
    yield GenerationChunk(
        step=step,
        tokens_added=[],
        patch_hidden=None,
        total_duration=time.time() - start_time,
        is_final=True,
        full_text=''.join(byte_list)
    )
