"""exp13 通用增量：一个参与方的增量 = 若干手术层上各 1 个专家 + 1 行路由（+ 可选写出增益、条件化注意力 LoRA）。

与 exp09 的 surgery/multi_increment.py 的区别：增量不写进基座的专家表（Granite 的专家是堆叠张量，无法追加），
而是作为独立模块挂在 MoE 块旁边，单独存盘。组合规则与 exp09 规范计算（_canonical_forward）相同：

  对每个 token，设本层开启的增量有 n 个：
    softmax_topk（OLMoE / Qwen / DeepSeek）：原生概率前 K−n 个原专家 + n 个增量；
        权重 = 同一 softmax（分母 = 全部原专家 + 开启的增量）下的概率，再乘 routed_scaling_factor，
        norm_topk_prob 时在 K 个槽上归一。
    topk_softmax（Granite）：原生 logits 前 K−n 个原专家 + n 个增量，只在这 K 个上做 softmax。
  训练时只开一个增量 = 它占末位槽（exp09 的 force 口径），训练与推理用同一段代码。

逐位性质的来源：
  - 全部关闭：直接调用原生 forward，与基座逐位相同（不经过任何新代码）；
  - 有增量开启的行单独走组合路径，其浮点运算只取决于本 token 开启的增量集合：
    原专家按编号累加，增量按名字顺序累加，分母先加原专家再按名字加增量，
    所以"移除某方 ≡ 从未加入"、"合并顺序无关"逐位成立。
"""
from __future__ import annotations

from types import MethodType

import torch
import torch.nn as nn
import torch.nn.functional as F

from .arch import Arch


# ---------------------------------------------------------------- 模块

class IncExpert(nn.Module):
    """SwiGLU 专家（与四种基座的原生专家同构：down(act(gate x) * up x)）。"""

    def __init__(self, hidden: int, width: int, act: nn.Module):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, width, bias=False)
        self.up_proj = nn.Linear(hidden, width, bias=False)
        self.down_proj = nn.Linear(width, hidden, bias=False)
        self.act_fn = act

    def forward(self, x):
        # 可训参数常为 fp32 而基座为 bf16：无 autocast 时把输入转到参数精度，输出转回
        xd = x.dtype
        x = x.to(self.gate_proj.weight.dtype)
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x)).to(xd)


class LoRAPair(nn.Module):
    def __init__(self, d_in: int, d_out: int, rank: int, alpha: float | None = None):
        super().__init__()
        self.A = nn.Linear(d_in, rank, bias=False)
        self.B = nn.Linear(rank, d_out, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=5 ** 0.5)
        nn.init.zeros_(self.B.weight)
        self.scale = (alpha or rank) / rank

    def forward(self, x):
        return self.B(self.A(x.to(self.A.weight.dtype))) * self.scale


class Increment(nn.Module):
    """一个参与方的全部可训参数。meta 记录结构，足以在任意同基座模型上重建骨架。"""

    def __init__(self, meta: dict, acts: dict[int, nn.Module], attn_shapes: dict[str, tuple[int, int]]):
        super().__init__()
        self.meta = meta
        self.name = meta["name"]
        self.layers = [int(li) for li in meta["layers"]]
        H = meta["hidden"]
        self.experts = nn.ModuleDict({str(li): IncExpert(H, meta["width"], acts[li]) for li in self.layers})
        self.rows = nn.ParameterDict({str(li): nn.Parameter(torch.zeros(H)) for li in self.layers})
        self.gains = nn.ParameterDict({str(li): nn.Parameter(torch.ones(())) for li in self.layers}) \
            if meta.get("gain") else nn.ParameterDict()
        r = meta.get("attn_rank", 0)
        self.attn = nn.ModuleDict({k: LoRAPair(*attn_shapes[k], r) for k in attn_shapes}) if r else nn.ModuleDict()

    def expert_out(self, li: int, x):
        y = self.experts[str(li)](x)
        if str(li) in self.gains:
            y = y * self.gains[str(li)].to(y.dtype)
        return y

    def row(self, li: int):
        return self.rows[str(li)]


def _attn_shapes(model, arch: Arch, layers, rank: int) -> dict[str, tuple[int, int]]:
    if not rank:
        return {}
    out = {}
    for li in layers:
        a = arch.attn_module(model, li)
        for n in arch.attn_names(model, li):
            lin = getattr(a, n)
            lin = getattr(lin, "base", lin)
            out[f"{li}_{n}"] = (lin.in_features, lin.out_features)
    return out


def _acts(model, arch: Arch, layers):
    return {li: arch.act(arch.block(model, li)) for li in layers}


def count_params(meta: dict, attn_shapes: dict[str, tuple[int, int]] | None = None) -> int:
    H, W, L = meta["hidden"], meta["width"], len(meta["layers"])
    n = L * (3 * H * W + H + (1 if meta.get("gain") else 0))
    r = meta.get("attn_rank", 0)
    for d_in, d_out in (attn_shapes or {}).values():
        n += r * (d_in + d_out)
    return n


# ---------------------------------------------------------------- 构造 / 存取

@torch.no_grad()
def new_increment(model, arch: Arch, name: str, layers, donors: dict[int, int], width: int, *,
                  reinit_frac: float = 0.5, gate_noise_std: float = 0.01, gain: bool = True,
                  attn_rank: int = 0, seed: int = 0) -> Increment:
    """exp09 的 copy_reinit 初始化：donor 专家随机取 width 个通道（width 大于原宽时多出的通道随机、
    down 列置零），再把 reinit_frac 的通道重新初始化；路由行 = donor 行 + N(0, gate_noise_std)。"""
    layers = [int(li) for li in layers]
    g = torch.Generator().manual_seed(seed)
    std = getattr(model.config, "initializer_range", 0.02)
    meta = {"name": name, "model_type": arch.model_type, "layers": layers, "hidden": arch.hidden_size(),
            "width": int(width), "gain": bool(gain), "attn_rank": int(attn_rank),
            "donors": {str(li): int(donors[li]) for li in layers},
            "init": {"reinit_frac": reinit_frac, "gate_noise_std": gate_noise_std, "seed": seed}}
    shapes = _attn_shapes(model, arch, layers, attn_rank)
    inc = Increment(meta, _acts(model, arch, layers), shapes)
    for li in layers:
        blk = arch.block(model, li)
        d = int(donors[li])
        wg, wu, wd = (w.detach().float().cpu() for w in arch.expert_weights(blk, d))
        inter = wg.shape[0]
        if width <= inter:
            idx = torch.randperm(inter, generator=g)[:width]
            wg, wu, wd = wg[idx], wu[idx], wd[:, idx]
        else:
            extra = width - inter
            wg = torch.cat([wg, torch.empty(extra, wg.shape[1]).normal_(0, std, generator=g)])
            wu = torch.cat([wu, torch.empty(extra, wu.shape[1]).normal_(0, std, generator=g)])
            wd = torch.cat([wd, torch.zeros(wd.shape[0], extra)], dim=1)
        n = max(1, int(round(reinit_frac * width))) if reinit_frac > 0 else 0
        if n:
            ri = torch.randperm(width, generator=g)[:n]
            wg[ri] = torch.empty(n, wg.shape[1]).normal_(0, std, generator=g)
            wu[ri] = torch.empty(n, wu.shape[1]).normal_(0, std, generator=g)
            wd[:, ri] = torch.empty(wd.shape[0], n).normal_(0, std, generator=g)
        ex = inc.experts[str(li)]
        ex.gate_proj.weight.copy_(wg)
        ex.up_proj.weight.copy_(wu)
        ex.down_proj.weight.copy_(wd)
        row = arch.router_row(blk, d).detach().float().cpu().clone()
        if gate_noise_std > 0:
            row += torch.empty(row.shape).normal_(0, gate_noise_std, generator=g)
        inc.rows[str(li)].copy_(row)
    dev = next(model.parameters()).device
    return inc.to(dev)


def save_increment(inc: Increment, path) -> None:
    torch.save({"meta": inc.meta, "state": {k: v.detach().cpu() for k, v in inc.state_dict().items()}}, path)


def load_increment(path, model, arch: Arch, name: str | None = None) -> Increment:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    meta = dict(ck["meta"])
    if meta["model_type"] != arch.model_type:
        raise ValueError(f"{path} 是 {meta['model_type']} 的增量，当前基座是 {arch.model_type}")
    if name is not None:
        meta["name"] = name
    inc = Increment(meta, _acts(model, arch, meta["layers"]),
                    _attn_shapes(model, arch, meta["layers"], meta.get("attn_rank", 0)))
    inc.load_state_dict(ck["state"])
    return inc.to(next(model.parameters()).device)


# ---------------------------------------------------------------- 组合前向

def _composed(arch: Arch, blk, li: int, parts, h, on):
    """有增量开启的行。h (n, H)；parts = [(列 j, Increment)] 已按名字排序；on (n, T) bool。"""
    n = h.shape[0]
    K = arch.top_k(blk)
    raw, natf = arch.logits(blk, h)
    on_l = torch.stack([on[:, j] for j, _ in parts], dim=1)          # (n, P)，本层参与的增量
    n_on = on_l.sum(dim=1)
    keep = torch.arange(K, device=h.device)[None] < (K - n_on)[:, None]    # 保留的原专家槽
    inc_l = [arch.inc_logit(blk, h, inc.row(li)) for _, inc in parts]      # 各 (n, 1) fp32
    ninf = torch.full((n, 1), float("-inf"), device=h.device)
    if arch.routing == "softmax_topk":
        _, sel = torch.topk(arch.native_probs(raw), K, dim=-1)
        m = natf.max(dim=1, keepdim=True).values
    else:                                                            # topk_softmax
        top_l, sel = natf.topk(K, dim=1)
        m = torch.where(keep, top_l, ninf).max(dim=1, keepdim=True).values
    for p, l in enumerate(inc_l):
        m = torch.maximum(m, torch.where(on_l[:, p:p + 1], l, ninf))
    m = m.detach()                                                   # 结果与平移量无关，只为数值稳定
    if arch.routing == "softmax_topk":
        e_nat = torch.exp(natf - m)
        denom = e_nat.sum(dim=1, keepdim=True)
        e_sel = e_nat.gather(1, sel)
    else:
        e_sel = torch.exp(torch.where(keep, top_l - m, float("-inf")))
        denom = e_sel.sum(dim=1, keepdim=True)
    e_inc = []
    for p, l in enumerate(inc_l):
        # 先选后 exp：关闭位置给 -inf → exp 精确为 0，且不会因 l−m 溢出在反向里产生 0·inf
        e = torch.exp(torch.where(on_l[:, p:p + 1], l - m, ninf))
        e_inc.append(e)
        denom = denom + e
    w_nat = torch.where(keep, e_sel / denom, torch.zeros_like(e_sel))
    w_inc = [e / denom for e in e_inc]
    s = arch.scale(blk)
    if s != 1.0:
        w_nat = w_nat * s
        w_inc = [w * s for w in w_inc]
    if arch.norm_topk(blk):
        tot = w_nat.sum(dim=1, keepdim=True)
        for w in w_inc:
            tot = tot + w
        w_nat = w_nat / tot
        w_inc = [w / tot for w in w_inc]

    acc = torch.float32 if arch.acc_fp32 else h.dtype
    final = torch.zeros(h.shape, dtype=acc, device=h.device)
    w_nat = w_nat.to(acc)
    hit = torch.unique(sel[keep])                                     # 升序：原专家按编号累加
    for e in hit.tolist():
        rows, slot = torch.where((sel == e) & keep)
        out = arch.expert(blk, e, h[rows]).to(acc) * w_nat[rows, slot, None]
        final.index_add_(0, rows, out)
    for p, (_, inc) in enumerate(parts):                              # 增量按名字顺序累加
        rows = torch.where(on_l[:, p])[0]
        if rows.numel() == 0:
            continue
        out = inc.expert_out(li, h[rows]).to(acc) * w_inc[p][rows].to(acc)
        final.index_add_(0, rows, out)
    final = final.to(h.dtype)
    sh = arch.shared(blk, h)
    if sh is not None:
        final = final + sh
    return final, raw


def _block_forward(self, hidden_states, *args, **kwargs):
    st = self._mb
    mask = st["set"].mask
    if mask is None or not bool(mask[:, st["cols"]].any()):
        return self._mb_native(hidden_states, *args, **kwargs)
    arch, li = st["arch"], st["li"]
    shape = hidden_states.shape
    h = hidden_states.reshape(-1, shape[-1])
    if mask.shape[0] != h.shape[0]:
        raise ValueError(f"增量掩码 {tuple(mask.shape)} 与本层 token 数 {h.shape[0]} 不符（掩码过期？）")
    any_on = mask[:, st["cols"]].any(dim=1)
    if bool(any_on.all()):
        out, raw = _composed(arch, self, li, st["parts"], h, mask)
    else:
        on_rows = torch.where(any_on)[0]
        off_rows = torch.where(~any_on)[0]
        y_on, _ = _composed(arch, self, li, st["parts"], h[on_rows], mask[on_rows])
        y_off = self._mb_native(h[off_rows][None], *args, **kwargs)
        y_off = (y_off[0] if isinstance(y_off, tuple) else y_off).reshape(-1, shape[-1])
        out = torch.empty_like(h)
        out[on_rows] = y_on.to(h.dtype)
        out[off_rows] = y_off
        raw = arch.logits(self, h)[0] if arch.returns_logits else None
    out = out.reshape(shape)
    return arch.wrap(out, raw)


class MultiLoRALinear(nn.Module):
    """包住冻结 Linear：y = base(x) + Σ_j（按名字顺序）mask_j ⊙ LoRA_j(x)。掩码全 0 时直接返回 base(x)。"""

    def __init__(self, base: nn.Linear, owner):
        super().__init__()
        self.base = base
        object.__setattr__(self, "owner", owner)
        object.__setattr__(self, "pairs", [])          # [(列 j, LoRAPair)]，按名字排序

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    @property
    def weight(self):
        return self.base.weight

    def forward(self, x):
        y = self.base(x)
        mask = self.owner.mask
        if mask is None:
            return y
        for j, pair in self.pairs:
            mj = mask[:, j]
            if not bool(mj.any()):
                continue
            d = pair(x.float()).float() * mj.reshape(*x.shape[:-1], 1).to(torch.float32)
            y = y + d.to(y.dtype)
        return y


class IncrementSet:
    """把若干增量挂到模型上并统一管理逐 token 掩码。

    mask 列顺序 = 构造时 increments 的顺序（与门控头一致）；组合时内部一律按名字排序。
    """

    def __init__(self, model, arch: Arch, increments: list[Increment]):
        names = [inc.name for inc in increments]
        if len(set(names)) != len(names):
            raise ValueError(f"增量重名：{names}")
        self.model, self.arch, self.increments, self.names = model, arch, increments, names
        self.mask = None                                  # (N, T) bool 或 None
        order = sorted(range(len(names)), key=lambda j: names[j])
        self._blocks, self._lins = [], []
        layers = sorted({li for inc in increments for li in inc.layers})
        for li in layers:
            blk = arch.block(model, li)
            parts = [(j, increments[j]) for j in order if li in increments[j].layers]
            if len(parts) > arch.top_k(blk):
                raise ValueError(f"层 {li} 有 {len(parts)} 个增量，超过 top-k={arch.top_k(blk)}")
            blk._mb_native = blk.forward
            blk._mb = {"set": self, "arch": arch, "li": li, "parts": parts, "cols": [j for j, _ in parts]}
            blk.forward = MethodType(_block_forward, blk)
            self._blocks.append(blk)
            att = arch.attn_module(model, li)
            for nm in arch.attn_names(model, li):
                key = f"{li}_{nm}"
                ps = [(j, increments[j].attn[key]) for j in order if key in increments[j].attn]
                if not ps:
                    continue
                lin = getattr(att, nm)
                if not isinstance(lin, MultiLoRALinear):
                    lin = MultiLoRALinear(lin, self)
                    setattr(att, nm, lin)
                    self._lins.append((att, nm, lin))
                lin.pairs[:] = ps

    def set_mask(self, mask):
        """mask: None（全关）或 (..., T) bool，前面的维度展平后须等于本次前向的 token 数。"""
        self.mask = None if mask is None else mask.reshape(-1, mask.shape[-1]).bool()

    def detach(self):
        for blk in self._blocks:
            blk.forward = blk._mb_native
            del blk._mb, blk._mb_native
        for att, nm, lin in self._lins:
            setattr(att, nm, lin.base)
        self._blocks, self._lins = [], []
