# models/ChatMusicianVLLM.py
import torch
import numpy as np
from typing import List, Dict, Any, Optional, Union
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
import asyncio
import time

class ChatMusicianVLLM:
    """ChatMusician with vLLM acceleration for batch generation."""
    
    def __init__(self, model_id="/deepfreeze/xunyijiang/models/ChatMusician", 
                 tensor_parallel_size=1, gpu_memory_utilization=0.9, 
                 max_model_len=4096, dtype="float16"):
        """
        Initialize ChatMusician with vLLM backend.
        
        Args:
            model_id: Path to ChatMusician model
            tensor_parallel_size: Number of GPUs for tensor parallel
            gpu_memory_utilization: GPU memory utilization ratio
            max_model_len: Maximum sequence length
            dtype: Model dtype
        """
        self.model_id = model_id
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        
        # Initialize vLLM engine
        self.llm = LLM(
            model=model_id,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            dtype=dtype,
            trust_remote_code=True,
            enforce_eager=True  # Better for steering
        )
        
        print(f"✅ vLLM ChatMusician loaded: {model_id}")
        print(f"   - Tensor parallel size: {tensor_parallel_size}")
        print(f"   - GPU memory utilization: {gpu_memory_utilization}")
    
    def batch_generate(self, 
                      prompts: List[str],
                      max_tokens: int = 1024,
                      temperature: float = 0.2,
                      top_p: float = 0.9,
                      top_k: int = 40,
                      repetition_penalty: float = 1.1,
                      stop_tokens: Optional[List[str]] = None) -> List[str]:
        """
        Batch generation with vLLM.
        
        Args:
            prompts: List of input prompts
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling
            top_k: Top-k sampling
            repetition_penalty: Repetition penalty
            stop_tokens: Stop tokens
            
        Returns:
            List of generated texts
        """
        sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_tokens=max_tokens,
            frequency_penalty=repetition_penalty - 1.0,  # Convert to vLLM format
            stop=stop_tokens,
            skip_special_tokens=True
        )
        
        start_time = time.time()
        outputs = self.llm.generate(prompts, sampling_params)
        generation_time = time.time() - start_time
        
        results = []
        for output in outputs:
            generated_text = output.outputs[0].text
            results.append(generated_text)
        
        print(f"⚡ Batch generated {len(prompts)} samples in {generation_time:.2f}s")
        print(f"   - Average: {generation_time/len(prompts):.3f}s per sample")
        
        return results
    
    def encode(self, text: str):
        """Encode text to tokens (for compatibility)."""
        return self.tokenizer(text, return_tensors="pt", add_special_tokens=False)
    
    def decode(self, ids):
        """Decode tokens to text (for compatibility)."""
        return self.tokenizer.decode(ids, skip_special_tokens=True)

class ChatMusicianSGLang:
    """ChatMusician with SGLang acceleration."""
    
    def __init__(self, model_id="/deepfreeze/xunyijiang/models/ChatMusician",
                 tp_size=1, mem_fraction_static=0.85):
        """
        Initialize ChatMusician with SGLang backend.
        
        Args:
            model_id: Path to ChatMusician model
            tp_size: Tensor parallelism size
            mem_fraction_static: Memory fraction for static allocation
        """
        import sglang as sgl
        
        self.model_id = model_id
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        
        # Start SGLang runtime
        self.runtime = sgl.Runtime(
            model_path=model_id,
            tp_size=tp_size,
            mem_fraction_static=mem_fraction_static,
            trust_remote_code=True
        )
        
        print(f"✅ SGLang ChatMusician loaded: {model_id}")
        print(f"   - Tensor parallel size: {tp_size}")
    
    async def async_batch_generate(self,
                                  prompts: List[str], 
                                  max_tokens: int = 1024,
                                  temperature: float = 0.2,
                                  top_p: float = 0.9,
                                  top_k: int = 40) -> List[str]:
        """
        Async batch generation with SGLang.
        """
        import sglang as sgl
        
        @sgl.function
        def generate_music(s, prompt):
            s += prompt
            s += sgl.gen("response", 
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k)
        
        # Run batch generation
        start_time = time.time()
        tasks = [generate_music.async_run(prompt=prompt) for prompt in prompts]
        results = await asyncio.gather(*tasks)
        generation_time = time.time() - start_time
        
        outputs = [result["response"] for result in results]
        
        print(f"⚡ SGLang batch generated {len(prompts)} samples in {generation_time:.2f}s")
        print(f"   - Average: {generation_time/len(prompts):.3f}s per sample")
        
        return outputs
    
    def batch_generate(self, prompts: List[str], **kwargs) -> List[str]:
        """Sync wrapper for batch generation."""
        return asyncio.run(self.async_batch_generate(prompts, **kwargs))