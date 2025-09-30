# models/ChatMusician.py
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

class ChatMusicianLM:
    def __init__(self, model_id="m-a-p/ChatMusician", dtype=torch.float16, device_map="cuda"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=dtype, device_map=device_map, trust_remote_code=True
        ).eval()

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
