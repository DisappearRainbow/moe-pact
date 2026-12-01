"""exp13 B3 基线：每个参与方一个 LoRA 槽（手术层的注意力投影 + MoE 块输出旁路），按逐 token 掩码相加。

与 exp09 lora_baseline.LoRABank 同构（注意力 scale = α/r = 1，MoE 旁路 scale = α/r_moe），
区别只在：注意力目标随架构变化（DeepSeek MLA 为 q_proj / kv_a_proj_with_mqa / kv_b_proj / o_proj），
MoE 块输出可以是张量（DeepSeek）或 (h, logits) 元组；槽单独存盘，掩码 None = 全关。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .arch import Arch
from .increments import LoRAPair, MultiLoRALinear, _attn_shapes


class LoRASlot(nn.Module):
    def __init__(self, meta: dict, attn_shapes: dict[str, tuple[int, int]]):
        super().__init__()
        self.meta = meta
        self.name = meta["name"]
        self.layers = [int(li) for li in meta["layers"]]
        r, rm, a, H = meta["rank"], meta["moe_rank"], meta["alpha"], meta["hidden"]
        # rank = 0 → 只有 MoE 旁路（B3-FFN）；moe_rank = 0 → 只有注意力（B3-Attn）
        self.attn = nn.ModuleDict({k: LoRAPair(*attn_shapes[k], r, a) for k in attn_shapes}) if r else nn.ModuleDict()
        self.moe = nn.ModuleDict({str(li): LoRAPair(H, H, rm, a) for li in self.layers}) if rm else nn.ModuleDict()


def new_slot(model, arch: Arch, name, layers, rank, moe_rank, alpha=None, seed=0) -> LoRASlot:
    torch.manual_seed(seed)
    layers = [int(li) for li in layers]
    meta = {"name": name, "model_type": arch.model_type, "layers": layers, "hidden": arch.hidden_size(),
            "rank": int(rank), "moe_rank": int(moe_rank), "alpha": float(alpha or rank or moe_rank)}
    return LoRASlot(meta, _attn_shapes(model, arch, layers, rank)).to(next(model.parameters()).device)


def save_slot(slot: LoRASlot, path):
    torch.save({"meta": slot.meta, "state": {k: v.detach().cpu() for k, v in slot.state_dict().items()}}, path)


def load_slot(path, model, arch: Arch, name=None) -> LoRASlot:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    meta = dict(ck["meta"])
    if meta["model_type"] != arch.model_type:
        raise ValueError(f"{path} 是 {meta['model_type']} 的 LoRA 槽，当前基座是 {arch.model_type}")
    if name is not None:
        meta["name"] = name
    s = LoRASlot(meta, _attn_shapes(model, arch, meta["layers"], meta["rank"]))
    s.load_state_dict(ck["state"])
    return s.to(next(model.parameters()).device)


class LoRASet:
    """接口与 IncrementSet 相同：set_mask((..., T) bool 或 None)，列顺序 = slots 顺序。"""

    def __init__(self, model, arch: Arch, slots: list[LoRASlot]):
        names = [s.name for s in slots]
        self.model, self.arch, self.slots, self.names = model, arch, slots, names
        self.mask = None
        order = sorted(range(len(names)), key=lambda j: names[j])
        self._lins, self._hooks = [], []
        layers = sorted({li for s in slots for li in s.layers})
        for li in layers:
            att = arch.attn_module(model, li)
            for nm in arch.attn_names(model, li):
                key = f"{li}_{nm}"
                ps = [(j, slots[j].attn[key]) for j in order if key in slots[j].attn]
                if not ps:
                    continue
                lin = getattr(att, nm)
                if not isinstance(lin, MultiLoRALinear):
                    lin = MultiLoRALinear(lin, self)
                    setattr(att, nm, lin)
                    self._lins.append((att, nm, lin))
                lin.pairs[:] = ps
            pairs = [(j, slots[j].moe[str(li)]) for j in order if str(li) in slots[j].moe]
            self._hooks.append(arch.block(model, li).register_forward_hook(self._moe_hook(pairs)))

    def _moe_hook(self, pairs):
        def hook(mod, inp, out):
            if self.mask is None:
                return out
            y, rest = (out[0], out[1:]) if isinstance(out, tuple) else (out, None)
            h = inp[0].reshape(-1, inp[0].shape[-1])
            flat = y.reshape(-1, y.shape[-1])
            for j, pair in pairs:
                mj = self.mask[:, j]
                if not bool(mj.any()):
                    continue
                d = pair(h.float()).float() * mj[:, None].to(torch.float32)
                flat = flat + d.to(flat.dtype)
            y = flat.reshape(y.shape)
            return (y, *rest) if rest is not None else y
        return hook

    def set_mask(self, mask):
        self.mask = None if mask is None else mask.reshape(-1, mask.shape[-1]).bool()

    def detach(self):
        for h in self._hooks:
            h.remove()
        for att, nm, lin in self._lins:
            setattr(att, nm, lin.base)
        self._hooks, self._lins = [], []
