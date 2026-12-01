"""exp13 冒烟测试：四种 MoE 的小型随机配置上，在 CPU 上检查通用增量层。

  1. 挂上增量但掩码为 None / 全 0：整模 logits 与原模型逐位相同（bf16）
  2. 组合路由与朴素参考实现一致（fp32，逐 token 显式 softmax）：全开行、部分行开启
  3. 移除 ≡ 从未加入：{A,B} 中 B 全关 与 只挂 {A} 逐位相同（bf16）
  4. 顺序无关：增量以 [A,B] 和 [B,A] 挂上，同一组开关下逐位相同（bf16）
  5. 训练：只有增量参数拿到梯度，基座无梯度；存取往返逐位相同

Usage: python tests/test_guarantees.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from moe_pact import IncrementSet, get_arch, load_increment, new_increment, save_increment
from moe_pact.increments import _attn_shapes, count_params


def feature_layer(model) -> int:
    """Gate feature layer: about a quarter of the depth (as in the paper)."""
    return int(round(len(model.model.layers) / 4))

V = 128


def tiny_configs():
    from transformers import DeepseekV2Config, GraniteMoeConfig, OlmoeConfig, Qwen2MoeConfig
    common = dict(vocab_size=V, hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
                  num_key_value_heads=4, max_position_embeddings=128)
    return {
        "olmoe": OlmoeConfig(**common, intermediate_size=32, num_experts=8, num_experts_per_tok=3),
        "qwen2_moe": Qwen2MoeConfig(**common, intermediate_size=64, moe_intermediate_size=32,
                                    shared_expert_intermediate_size=64, num_experts=8,
                                    num_experts_per_tok=3, decoder_sparse_step=1, norm_topk_prob=False),
        "granitemoe": GraniteMoeConfig(**common, intermediate_size=32, num_local_experts=8,
                                       num_experts_per_tok=3, embedding_multiplier=12.0,
                                       residual_multiplier=0.22, attention_multiplier=0.125,
                                       logits_scaling=6.0, tie_word_embeddings=True),
        "deepseek_v2": DeepseekV2Config(**common, intermediate_size=128, moe_intermediate_size=32,
                                        n_routed_experts=8, n_shared_experts=1, num_experts_per_tok=3,
                                        first_k_dense_replace=1, kv_lora_rank=16, q_lora_rank=None,
                                        qk_nope_head_dim=8, qk_rope_head_dim=8, v_head_dim=8,
                                        routed_scaling_factor=1.5, topk_method="greedy"),
    }


def build(cfg, dtype):
    torch.manual_seed(0)
    cfg._attn_implementation = "eager"
    m = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32).eval()
    # 随机初始化 std=0.02 的路由太平，放大到接近真实模型的 logit 分布，让 top-k 有区分度
    arch = get_arch(cfg)
    with torch.no_grad():
        for li in arch.moe_layers(m):
            blk = arch.block(m, li)
            w = blk.router.layer.weight if hasattr(blk, "router") else blk.gate.weight
            w.normal_(0, 0.5)
    for p in m.parameters():
        p.requires_grad_(False)
    return m.to(dtype), arch


def make_incs(m, arch, layers, names, dtype, attn_rank=4, seed=0):
    incs = []
    for k, nm in enumerate(names):
        donors = {li: (k + li) % arch.n_experts(arch.block(m, li)) for li in layers}
        inc = new_increment(m, arch, nm, layers, donors, width=24, reinit_frac=0.5,
                            gate_noise_std=0.3, gain=True, attn_rank=attn_rank, seed=seed + k)
        with torch.no_grad():                         # 让 LoRA 非零，否则开启时与关闭无差别
            for pair in inc.attn.values():
                pair.B.weight.normal_(0, 0.05)
            for g in inc.gains.values():
                g.fill_(1.3)
            for li in layers:                         # 提高增量 logit，确保会被"自然选中"的情形也出现
                inc.rows[str(li)].mul_(1.5)
        incs.append(inc.to(dtype))
    return incs


def logits(m, ids):
    with torch.no_grad():
        return m(input_ids=ids, use_cache=False).logits


# ---------------------------------------------------------------- 朴素参考

def ref_block(arch, blk, li, incs_on, h):
    """逐 token 显式计算。incs_on: list[(Increment, (n,) bool)]。h (n, H) fp32。"""
    K = arch.top_k(blk)
    _, natf = arch.logits(blk, h)
    out = torch.zeros_like(h)
    for t in range(h.shape[0]):
        act = [inc for inc, on in incs_on if bool(on[t])]
        il = torch.stack([F.linear(h[t], inc.row(li)) for inc in act]) if act else torch.zeros(0)
        n = len(act)
        if arch.routing == "softmax_topk":
            p = torch.softmax(torch.cat([natf[t], il]), dim=0)
            pn = p[:natf.shape[1]]
            sel = torch.topk(pn, K - n).indices
            w_nat, w_inc = pn[sel], p[natf.shape[1]:]
        else:
            sel = torch.topk(natf[t], K - n).indices
            p = torch.softmax(torch.cat([natf[t][sel], il]), dim=0)
            w_nat, w_inc = p[:K - n], p[K - n:]
        s = arch.scale(blk)
        w_nat, w_inc = w_nat * s, w_inc * s
        if arch.norm_topk(blk):
            tot = w_nat.sum() + w_inc.sum()
            w_nat, w_inc = w_nat / tot, w_inc / tot
        y = sum(w_nat[i] * arch.expert(blk, int(e), h[t:t + 1])[0] for i, e in enumerate(sel))
        for i, inc in enumerate(act):
            y = y + w_inc[i] * inc.expert_out(li, h[t:t + 1])[0]
        out[t] = y
    sh = arch.shared(blk, h)
    return out if sh is None else out + sh


# ---------------------------------------------------------------- 测试

def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg, flush=True)
    if not cond:
        check.failed += 1


check.failed = 0


def run(mt, cfg):
    print(f"== {mt}", flush=True)
    torch.manual_seed(1)
    ids = torch.randint(0, V, (2, 12))
    N = ids.numel()

    # ---- 1 / 3 / 4：bf16 逐位
    m, arch = build(cfg, torch.bfloat16)
    layers = arch.moe_layers(m)[-3:]
    shapes = _attn_shapes(m, arch, layers, 4)
    check(set(k.split("_", 1)[1] for k in shapes) == set(arch.attn_names(m, layers[0])),
          f"注意力目标 {sorted(set(k.split('_', 1)[1] for k in shapes))}")
    base = logits(m, ids)
    A, B = make_incs(m, arch, layers, ["incA", "incB"], torch.bfloat16)
    meta = A.meta
    n_par = sum(p.numel() for p in A.parameters())
    check(n_par == count_params(meta, shapes), f"参数计数 {n_par} == count_params")

    s = IncrementSet(m, arch, [A, B])
    s.set_mask(None)
    check(torch.equal(logits(m, ids), base), "掩码 None ≡ 原模型（逐位）")
    s.set_mask(torch.zeros(2, 12, 2, dtype=torch.bool))
    check(torch.equal(logits(m, ids), base), "掩码全 0 ≡ 原模型（逐位）")

    g = torch.Generator().manual_seed(3)
    mA = torch.rand(2, 12, generator=g) < 0.6
    mB = torch.rand(2, 12, generator=g) < 0.5
    s.set_mask(torch.stack([mA, mB], -1))
    y_ab = logits(m, ids)
    check(not torch.equal(y_ab, base), "开启增量后输出确有变化")
    s.set_mask(torch.stack([mA, torch.zeros_like(mB)], -1))
    y_a_boff = logits(m, ids)
    s.detach()
    check(torch.equal(logits(m, ids), base), "detach 后 ≡ 原模型（逐位）")

    s = IncrementSet(m, arch, [A])
    s.set_mask(mA[..., None])
    check(torch.equal(logits(m, ids), y_a_boff), "移除 ≡ 从未加入：{A,B} 中 B 全关 ≡ 只挂 {A}（逐位）")
    s.detach()

    s = IncrementSet(m, arch, [B, A])
    s.set_mask(torch.stack([mB, mA], -1))
    check(torch.equal(logits(m, ids), y_ab), "顺序无关：[A,B] ≡ [B,A]（逐位）")
    s.detach()

    # 全部 token 都开（走"全开"分支）同样满足顺序无关
    ones = torch.ones(2, 12, dtype=torch.bool)
    s = IncrementSet(m, arch, [A, B]); s.set_mask(torch.stack([ones, ones], -1)); y1 = logits(m, ids); s.detach()
    s = IncrementSet(m, arch, [B, A]); s.set_mask(torch.stack([ones, ones], -1)); y2 = logits(m, ids); s.detach()
    check(torch.equal(y1, y2), "全开分支顺序无关（逐位）")

    # ---- 2：fp32 与朴素参考一致（块级）
    m32, arch = build(cfg, torch.float32)
    A32, B32 = make_incs(m32, arch, layers, ["incA", "incB"], torch.float32)
    torch.manual_seed(5)
    worst = 0.0
    for li in layers:
        blk = arch.block(m32, li)
        h = torch.randn(1, N, cfg.hidden_size)
        for mask in (torch.stack([ones, ones], -1).reshape(N, 2),
                     torch.stack([mA, mB], -1).reshape(N, 2),
                     torch.stack([mA, torch.zeros_like(mB)], -1).reshape(N, 2)):
            s = IncrementSet(m32, arch, [A32, B32])
            s.set_mask(mask)
            with torch.no_grad():
                y = blk(h)
                y = (y[0] if isinstance(y, tuple) else y).reshape(N, -1)
                r = ref_block(arch, blk, li, [(A32, mask[:, 0]), (B32, mask[:, 1])], h[0])
            s.detach()
            worst = max(worst, float((y - r).abs().max() / r.abs().max()))
    check(worst < 1e-5, f"组合路由 ≡ 朴素参考（fp32，最大相对误差 {worst:.2e}）")

    # 增量被自然选进 top-k 的情形确实出现过（否则"挤掉末位"之外的分支没被测到）
    blk = arch.block(m32, layers[-1])
    h = torch.randn(N, cfg.hidden_size)
    with torch.no_grad():
        _, natf = arch.logits(blk, h)
        il = F.linear(h, A32.row(layers[-1]))
        kth = natf.topk(arch.top_k(blk), dim=1).values[:, -1:]
    print(f"  info 增量 logit 高于第 K 名原专家的 token 占比 {float((il > kth).float().mean()):.2f}")

    # ---- 5：训练梯度 + 存取往返
    for p in A32.parameters():
        p.requires_grad_(True)
    s = IncrementSet(m32, arch, [A32])
    s.set_mask(ones[..., None])
    out = m32(input_ids=ids, labels=ids, use_cache=False)
    out.loss.backward()
    got = [n for n, p in A32.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0]
    check(len(got) == len(list(A32.parameters())), f"增量全部 {len(got)} 个参数有非零梯度")
    check(all(p.grad is None for p in m32.parameters()), "基座参数无梯度")
    check(torch.isfinite(out.loss).item(), f"loss 有限 {float(out.loss):.3f}")
    s.detach()
    with tempfile.TemporaryDirectory() as d:
        save_increment(A32, Path(d) / "a.pt")
        A2 = load_increment(Path(d) / "a.pt", m32, arch)
    sd1, sd2 = A32.state_dict(), A2.state_dict()
    check(sd1.keys() == sd2.keys() and all(torch.equal(sd1[k], sd2[k]) for k in sd1), "存取往返逐位相同")

    # ---- 6：B3 LoRA 槽
    from moe_pact import LoRASet, load_slot, new_slot, save_slot
    s1 = new_slot(m, arch, "inc1", layers, rank=4, moe_rank=8).to(torch.bfloat16)
    s2 = new_slot(m, arch, "inc2", layers, rank=4, moe_rank=8, seed=1).to(torch.bfloat16)
    with torch.no_grad():
        for s_ in (s1, s2):
            for pair in list(s_.attn.values()) + list(s_.moe.values()):
                pair.B.weight.normal_(0, 0.05)
    ls = LoRASet(m, arch, [s1, s2])
    ls.set_mask(None)
    check(torch.equal(logits(m, ids), base), "B3 掩码 None ≡ 原模型（逐位）")
    ls.set_mask(torch.zeros(2, 12, 2, dtype=torch.bool))
    check(torch.equal(logits(m, ids), base), "B3 掩码全 0 ≡ 原模型（逐位）")
    ls.set_mask(torch.stack([mA, mB], -1))
    y_l = logits(m, ids)
    check(not torch.equal(y_l, base), "B3 开槽后输出变化")
    ls.detach()
    check(torch.equal(logits(m, ids), base), "B3 detach 后 ≡ 原模型（逐位）")
    n_slot = sum(p.numel() for p in s1.parameters())
    exp_n = sum(4 * (a + b) for a, b in shapes.values()) + len(layers) * 8 * 2 * cfg.hidden_size
    check(n_slot == exp_n, f"B3 槽参数 {n_slot} == {exp_n}")
    with tempfile.TemporaryDirectory() as d:
        save_slot(s1, Path(d) / "s.pt")
        s1b = load_slot(Path(d) / "s.pt", m, arch)
    check(all(torch.equal(x, y) for x, y in zip(s1.state_dict().values(), s1b.state_dict().values())),
          "B3 存取往返逐位相同")

    # 单臂变体：rank=0（只旁路）/ moe_rank=0（只注意力）
    for r, rm, tag in ((0, 8, "B3-FFN"), (4, 0, "B3-Attn")):
        sv = new_slot(m, arch, "inc1", layers, rank=r, moe_rank=rm).to(torch.bfloat16)
        with torch.no_grad():
            for pair in list(sv.attn.values()) + list(sv.moe.values()):
                pair.B.weight.normal_(0, 0.05)
        ls = LoRASet(m, arch, [sv])
        ls.set_mask(torch.zeros(2, 12, 1, dtype=torch.bool))
        same = torch.equal(logits(m, ids), base)
        ls.set_mask(mA[..., None])
        changed = not torch.equal(logits(m, ids), base)
        ls.detach()
        check(same and changed and (len(sv.attn) == 0) == (r == 0) and (len(sv.moe) == 0) == (rm == 0),
              f"{tag}：全关 ≡ 原模型、开启有变化、只含对应臂")

    # ---- 7：特征层输出形状（门控钩子要处理元组 / 张量两种返回）
    fl = feature_layer(m)
    got = {}
    hk = m.model.layers[fl].register_forward_hook(
        lambda mod, i, o: got.__setitem__("h", o[0] if isinstance(o, tuple) else o))
    logits(m, ids)
    hk.remove()
    check(tuple(got["h"].shape) == (2, 12, cfg.hidden_size), f"特征层 L{fl} 输出 {tuple(got['h'].shape)}")


def main():
    for mt, cfg in tiny_configs().items():
        try:
            run(mt, cfg)
        except Exception as e:
            import traceback
            traceback.print_exc()
            check(False, f"{mt} 抛出异常 {e!r}")
    print("全部通过" if check.failed == 0 else f"失败 {check.failed} 项")
    sys.exit(1 if check.failed else 0)


if __name__ == "__main__":
    main()
