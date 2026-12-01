# MoE-Pact

Minimal reproduction code for **MoE-Pact: Independent, Withdrawable Extensions of a Shared Mixture-of-Experts Model** (CSCWD 2027 submission).

MoE-Pact extends a frozen sparse MoE language model with separately trained contributions. Each contribution adds one expert and one router row at a set of layers, and is invoked by its own token-level gate instead of competing in the shared router. An invoked contribution takes the slot of the lowest-ranked selected native expert, so the number of experts run per token is unchanged.

This repository contains the parts needed to check the paper's exactness guarantees and its per-question regression analysis. It does not include training data, trained modules, gates or base-model weights.

## Contents

| Path | What it is |
| --- | --- |
| `moe_pact/increments.py` | Composition rule (Eq. 2 of the paper): contribution experts, router rows, per-token masks, registration and withdrawal. |
| `moe_pact/arch.py` | Adapters for the four MoE families used in the paper (OLMoE, Qwen2-MoE, Granite-MoE, DeepSeek-V2). |
| `moe_pact/lora_slots.py` | The LoRA module variant used under the same gates. |
| `tests/test_guarantees.py` | CPU test on small random configurations of all four families. |
| `scripts/table2_flips.py` | Recomputes Table II from per-question results. |
| `results/per_question/qwen/` | Per-question pass/fail flags on Qwen1.5-MoE-A2.7B (second evaluation run) for every subset of the three contributions. |

## Requirements

Python 3.10 or later. The experiments used `torch==2.8.0` and `transformers==4.57.1`; the test also runs with the CPU build of torch.

```bash
pip install -r requirements.txt
```

## Checking the guarantees

```bash
python tests/test_guarantees.py
```

On small random configurations of each MoE family, the test checks:

1. **All-off identity (G1):** with contributions registered but every mask off, the logits equal the base model's, bit for bit (bfloat16).
2. **Withdrawal equivalence (G2):** registering {A, B} and switching B off gives the same logits as registering only A.
3. **Order invariance (G3):** registering [A, B] or [B, A] gives the same logits under the same masks.
4. **Composition rule:** the fast implementation matches an explicit per-token reference in fp32.
5. **Training isolation:** only the contribution's parameters receive gradients; saving and loading is exact.

The paper reports the same G1–G3 checks on the full pretrained backbones on GPU; those need the model weights and are not part of this test.

## Recomputing Table II

```bash
python scripts/table2_flips.py          # the six rows shown in the paper
python scripts/table2_flips.py --all    # all twelve additions
```

Each cell gives the number of questions that were correct before a contribution joined and incorrect after, followed by the reverse. `humaneval_strict` executes completions as generated; `humaneval_stop` truncates each completion at its first non-blank line starting at column 0.

Each file in `results/per_question/qwen/` holds the pass/fail flag per question for one subset of registered contributions (`m` mathematics, `c` code, `r` reading). `index.json` maps tasks and subsets to files.

## Citation

```bibtex
@inproceedings{chen2027moepact,
  author    = {Chen, Hao and Li, Hongru and Shi, Yuntian and Chen, Long and Song, Liang},
  title     = {{MoE-Pact}: Independent, Withdrawable Extensions of a Shared Mixture-of-Experts Model},
  booktitle = {Proc. IEEE International Conference on Computer Supported Cooperative Work in Design (CSCWD)},
  year      = {2027},
  note      = {Under review}
}
```

## License

MIT. See [LICENSE](LICENSE).
