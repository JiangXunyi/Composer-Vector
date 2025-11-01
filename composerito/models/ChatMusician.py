# models/ChatMusician.py
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

class ChatMusicianLM:
    def __init__(self, model_id="m-a-p/ChatMusician", dtype=torch.float16, device="cuda"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        
        # 不使用 device_map，改为手动指定设备
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=dtype, trust_remote_code=True
        ).eval()
        
        # 手动移动到指定设备
        if device and torch.cuda.is_available():
            self.model = self.model.to(device)

    @property
    def device(self):
        return next(self.model.parameters()).device

    def encode(self, text: str):
        return self.tokenizer(text, return_tensors="pt", add_special_tokens=False).to(self.device)

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    @torch.no_grad()
    def step(self, input_ids, past_key_values=None, use_cache=True):
        """单步前向；返回 (logits[1,V], past)；input_ids 形状 [1,1] 或 [1,T]。"""
        out = self.model(
            input_ids=input_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            return_dict=True,
        )
        return out.logits[:, -1, :], out.past_key_values
