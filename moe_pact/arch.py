"""exp13 多基座适配：把"增量 = 1 个专家 + 1 行路由"落到不同 MoE 实现上（transformers 4.57.1）。

  model_type   MoE 块                   位置                          路由                                   输出
  olmoe        OlmoeSparseMoeBlock      layers[i].mlp                 bf16 logits → fp32 softmax → top-k     (h, logits)
  qwen2_moe    Qwen2MoeSparseMoeBlock   layers[i].mlp                 同上；另加 sigmoid 门控的共享专家        (h, logits)
  deepseek_v2  DeepseekV2MoE            layers[i].mlp（首层稠密）      fp32 logits → softmax → top-k ×缩放；   h
                                                                      fp32 里按槽求和；另加共享专家
  granitemoe   GraniteMoeMoE            layers[i].block_sparse_moe    logits → top-k → 只在 k 个上 softmax；  (h, logits)
                                                                      专家权重堆叠存放 [E, 2I, H] / [E, H, I]

每个适配类只回答"原生路由怎么算、原生专家怎么调、有没有共享专家、输出长什么样"，
增量的插入与组合规则统一写在 increments.py。
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


class Arch:
    model_type = ""
    block_attr = "mlp"
    routing = "softmax_topk"          # softmax_topk：分母含全部原生专家；topk_softmax：分母只含选中的槽
    attn_linears = ("q_proj", "k_proj", "v_proj", "o_proj")
    returns_logits = True
    acc_fp32 = False                  # 专家输出的累加精度（DeepSeek 在 fp32 里求和）

    def __init__(self, config):
        self.config = config

    # ---- 结构
    def block(self, model, li):
        return getattr(model.model.layers[li], self.block_attr)

    def is_moe(self, blk) -> bool:
        return blk is not None and hasattr(blk, "experts") and hasattr(blk, "gate")

    def moe_layers(self, model) -> list[int]:
        return [i for i, layer in enumerate(model.model.layers)
                if self.is_moe(getattr(layer, self.block_attr, None))]

    def n_experts(self, blk) -> int:
        return blk.gate.out_features

    def top_k(self, blk) -> int:
        return blk.top_k

    def norm_topk(self, blk) -> bool:
        return bool(getattr(blk, "norm_topk_prob", False))

    def scale(self, blk) -> float:
        return 1.0

    def hidden_size(self) -> int:
        return self.config.hidden_size

    # ---- 路由
    def logits(self, blk, h):
        """返回 (原样返回给上层的 router_logits, fp32 logits)。"""
        raw = blk.gate(h)
        return raw, raw.float()

    def router_row(self, blk, e):
        return blk.gate.weight[e]

    def inc_logit(self, blk, h, row):
        """单个增量的路由 logit（单行矩阵乘，与其他增量是否存在无关）。返回 (N, 1) fp32。"""
        return F.linear(h, row[None].to(h.dtype)).float()

    def native_probs(self, raw):
        """softmax_topk 路由的原生概率，与原实现同一算子（选择的并列打破方式一致）。"""
        return F.softmax(raw, dim=1, dtype=torch.float)

    # ---- 专家
    def expert(self, blk, e, x):
        return blk.experts[e](x)

    def expert_weights(self, blk, e):
        """(gate W [I,H], up W [I,H], down W [H,I])，供增量从 donor 复制。"""
        ex = blk.experts[e]
        return ex.gate_proj.weight, ex.up_proj.weight, ex.down_proj.weight

    def act(self, blk):
        return blk.experts[0].act_fn

    def shared(self, blk, h):
        return None

    def wrap(self, final, raw):
        return (final, raw) if self.returns_logits else final

    def attn_module(self, model, li):
        return model.model.layers[li].self_attn

    def attn_names(self, model, li):
        a = self.attn_module(model, li)
        return [n for n in self.attn_linears if isinstance(getattr(a, n, None), torch.nn.Module)]


class OlmoeArch(Arch):
    model_type = "olmoe"


class Qwen2MoeArch(Arch):
    model_type = "qwen2_moe"

    def is_moe(self, blk):
        return super().is_moe(blk) and hasattr(blk, "shared_expert")

    def n_experts(self, blk):
        return blk.num_experts

    def shared(self, blk, h):
        return F.sigmoid(blk.shared_expert_gate(h)) * blk.shared_expert(h)


class DeepseekV2Arch(Arch):
    model_type = "deepseek_v2"
    returns_logits = False
    acc_fp32 = True
    attn_linears = ("q_proj", "q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj")

    def is_moe(self, blk):
        return blk is not None and hasattr(blk, "experts") and hasattr(blk, "shared_experts")

    def n_experts(self, blk):
        return blk.gate.num_experts

    def top_k(self, blk):
        if blk.gate.topk_method != "greedy":
            raise NotImplementedError(f"只支持 greedy top-k（V2-Lite），得到 {blk.gate.topk_method}")
        return blk.gate.top_k

    def norm_topk(self, blk):
        return False                     # 4.57.1 的实现不做归一化（norm_topk_prob 只存不用）

    def scale(self, blk):
        return float(blk.gate.routed_scaling_factor)

    def logits(self, blk, h):
        f = F.linear(h.type(torch.float32), blk.gate.weight.type(torch.float32), None)
        return f, f

    def inc_logit(self, blk, h, row):
        return F.linear(h.type(torch.float32), row[None].type(torch.float32), None)

    def native_probs(self, raw):
        return raw.softmax(dim=-1, dtype=torch.float32)

    def shared(self, blk, h):
        return blk.shared_experts(h)

    def attn_names(self, model, li):
        a = self.attn_module(model, li)
        names = [n for n in self.attn_linears if isinstance(getattr(a, n, None), torch.nn.Linear)
                 or hasattr(getattr(a, n, None), "base")]
        return names


class GraniteMoeArch(Arch):
    model_type = "granitemoe"
    block_attr = "block_sparse_moe"
    routing = "topk_softmax"

    def is_moe(self, blk):
        return blk is not None and hasattr(blk, "router") and hasattr(blk, "input_linear")

    def n_experts(self, blk):
        return blk.router.num_experts

    def top_k(self, blk):
        return blk.router.top_k

    def norm_topk(self, blk):
        return False                     # 只在选中的 k 个上 softmax，本身已归一

    def logits(self, blk, h):
        raw = blk.router.layer(h).float()
        return raw, raw

    def router_row(self, blk, e):
        return blk.router.layer.weight[e]

    def act(self, blk):
        return blk.activation

    def expert(self, blk, e, x):
        y = F.linear(x, blk.input_linear.weight[e])
        a, b = y.chunk(2, dim=-1)
        return F.linear(blk.activation(a) * b, blk.output_linear.weight[e])

    def expert_weights(self, blk, e):
        w1 = blk.input_linear.weight[e]
        inter = w1.shape[0] // 2
        return w1[:inter], w1[inter:], blk.output_linear.weight[e]


ARCHS = {a.model_type: a for a in (OlmoeArch, Qwen2MoeArch, DeepseekV2Arch, GraniteMoeArch)}


def get_arch(config) -> Arch:
    mt = config.model_type
    if mt not in ARCHS:
        raise NotImplementedError(f"不支持的 model_type: {mt}（支持 {sorted(ARCHS)}）")
    return ARCHS[mt](config)
