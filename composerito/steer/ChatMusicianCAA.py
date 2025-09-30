# steer/ChatMusicianCAA.py
import torch
import numpy as np

# ---------- 层定位 + hook 安装 ----------
def _get_module_by_path(root, path):
    cur = root
    for n in path.split("."):
        if not hasattr(cur, n): return None
        cur = getattr(cur, n)
    return cur

def find_transformer_blocks(model):
    for path in ["model.layers","transformer.h","transformer.blocks","gpt_neox.layers"]:
        mod = _get_module_by_path(model, path)
        if mod is None: continue
        blocks = list(mod) if isinstance(mod,(list,tuple)) else list(mod.children())
        if len(blocks)>0: return blocks, path
    raise RuntimeError("Cannot locate transformer blocks")

class ActivationAdditionController:
    def __init__(self, handle, v, alpha, normalize, position, layer_idx, path):
        self.handle=handle; self.v=v; self.alpha=alpha
        self.normalize=normalize; self.position=position
        self.layer_idx=layer_idx; self.path=path; self.enabled=True
    def enable(self): self.enabled=True
    def disable(self): self.enabled=False
    def remove(self):
        if self.handle is not None: self.handle.remove(); self.handle=None

def install_activation_addition(model, layer_idx, steer_vec, alpha=0.2, normalize="match", position="last"):
    blocks, path = find_transformer_blocks(model)
    if not (0<=layer_idx<len(blocks)): raise IndexError("layer_idx out of range")
    block = blocks[layer_idx]
    v = steer_vec.detach().to(next(model.parameters()).device).float()
    if normalize=="unit": v = v/(v.norm()+1e-8)
    ctrl = ActivationAdditionController(None, v, alpha, normalize, position, layer_idx, path)

    def hook_fn(module, inputs, output):
        if not ctrl.enabled: return output
        if isinstance(output, torch.Tensor):
            hs, as_tuple = output, False
        elif isinstance(output,(tuple,list)) and isinstance(output[0], torch.Tensor):
            hs, as_tuple = output[0], True
        else:
            return output

        v_ = ctrl.v.to(hs.device, dtype=hs.dtype); a = ctrl.alpha
        if hs.dim()==3:  # [B,T,H]
            if ctrl.position=="last":
                base = hs[:, -1, :].clone()
                h_new = base + a*v_
                if ctrl.normalize=="match":
                    h_new = h_new/(h_new.norm(dim=-1,keepdim=True)+1e-8) * (base.norm(dim=-1,keepdim=True)+1e-8)
                hs = hs.clone(); hs[:, -1, :] = h_new
            else:
                base = hs.clone()
                h_new = hs + a*v_
                if ctrl.normalize=="match":
                    n_new = h_new.norm(dim=-1,keepdim=True)+1e-8
                    n_base= base.norm(dim=-1,keepdim=True)+1e-8
                    h_new = h_new/n_new*n_base
                hs = h_new

            if not as_tuple: return hs
            out=list(output); out[0]=hs; return type(output)(out)
        elif hs.dim()==2:
            base = hs.clone()
            h_new = base + a*v_
            if ctrl.normalize=="match":
                h_new = h_new/(h_new.norm(dim=-1,keepdim=True)+1e-8)*(base.norm(dim=-1,keepdim=True)+1e-8)
            if not as_tuple: return h_new
            out=list(output); out[0]=h_new; return type(output)(out)
        return output

    handle = block.register_forward_hook(hook_fn, with_kwargs=False)
    ctrl.handle = handle
    return ctrl

# ---------- 旋律掩码 + 概率融合（你的实现） ----------
def safe_normalize_probs(probs):
    eps=1e-12
    probs=np.array(probs,dtype=np.float64)
    probs=np.where(np.isnan(probs)|(probs<0),0,probs)+eps
    s=probs.sum()
    if s>0: probs=probs/s
    else:
        probs=np.zeros_like(probs); probs[0]=1.0
    return probs

def simple_top_k_sampling(probs, top_k):
    if top_k<=0: return probs
    idx=np.argsort(probs)[::-1]
    out=np.zeros_like(probs); out[idx[:top_k]]=probs[idx[:top_k]]
    return out

def simple_top_p_sampling(probs, top_p):
    if top_p>=1.0: return probs
    idx=np.argsort(probs)[::-1]
    sp=probs[idx]; c=np.cumsum(sp)
    cut=np.where(c>top_p)[0]
    if len(cut)>0:
        k=cut[0]; out=np.zeros_like(probs); out[idx[:k+1]]=probs[idx[:k+1]]
        return out
    return probs

def simple_temperature_sampling(probs, temperature):
    if temperature<=0: return int(np.argmax(probs))
    p=np.power(probs, 1.0/max(temperature,1e-8)); p=safe_normalize_probs(p)
    return int(np.random.choice(len(p), p=p))

def build_melody_mask_from_tokenizer(tokenizer, vocab_limit=None):
    MELODY=set(list("ABCDEFGabcdefg^_='.,-"))
    GRAM=set(list("KMLQVXTZCI")+list("|:")+list(" \t\r\n")+list("0123456789/"))
    V = tokenizer.vocab_size if vocab_limit is None else min(vocab_limit, tokenizer.vocab_size)
    mask=np.zeros(V,dtype=bool)
    for tid in range(V):
        try:
            s=tokenizer.decode([tid], skip_special_tokens=True)
        except Exception:
            continue
        if len(s)==1 and (s in MELODY) and (s not in GRAM):
            mask[tid]=True
    return mask

def fuse_probs_melody_only(p_base: np.ndarray, p_style: np.ndarray, melody_mask: np.ndarray, strength: float=1.0)->np.ndarray:
    eps=1e-12
    pb=safe_normalize_probs(p_base); ps=safe_normalize_probs(p_style); m=melody_mask
    if strength<=0.0: return pb
    log_pb_m=np.log(pb[m]+eps); log_ps_m=np.log(ps[m]+eps)
    s_m = pb[m]*np.exp(strength*(log_ps_m-log_pb_m))
    sum_pb_m=pb[m].sum(); sum_s_m=s_m.sum()
    if sum_s_m>0: s_m = s_m*(sum_pb_m/sum_s_m)
    out=pb.copy(); out[m]=s_m
    return out
