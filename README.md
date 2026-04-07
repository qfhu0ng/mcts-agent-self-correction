# MCTS-Guided Self-Correction for LLM Agents

End-to-end pipeline for training LLM agents to **reflect and self-correct mid-task**, based on the [Agent-R](https://arxiv.org/abs/2501.11425) framework (ByteDance Seed, 2025).

The pipeline uses **Monte Carlo Tree Search** to explore action trajectories in an interactive environment, an **LLM-as-verifier** to localize the first error step, and **path splicing** to construct revision training data that interleaves reflection with corrected actions.

## Key Findings

### Self-correction surface form vs. substance

After LoRA fine-tuning Llama-3.1-8B-Instruct on 920 revision trajectories collected from WebShop, behavioral analysis of 200 test episodes reveals:

| | Episodes | Avg Score | Zero-score Rate |
|--|----------|-----------|-----------------|
| Triggered revision language | 58 (29%) | **0.059** | 89.7% |
| No revision language | 142 (71%) | **0.302** | 56.2% |

The model learns to **produce** reflection language ("I realize my approach was wrong...") but revision-triggered episodes score **5.1x worse**. Under limited data + LoRA, the **surface form of self-correction** (pattern-matching when to say "I made a mistake") is far easier to learn than the **substance** (knowing what to fix and how).

> **Note:** The correlation between revision behavior and low scores does not establish causation — the model may tend to trigger revision on inherently harder tasks. A controlled experiment (forcing revision on/off for the same episodes) would be needed to isolate the causal effect.

### Process-level verification is the scalability bottleneck

| Pipeline Stage | Wall-clock Time | Per-sample |
|---|---|---|
| MCTS rollout collection | 75 min | ~1.1 min |
| Revision trajectory generation (LLM-as-verifier) | 330 min | ~5.0 min |
| LoRA training (3 epochs) | 73 min | — |

Per-node LLM verification costs **4.5x more than MCTS rollouts**, making it the dominant cost in the pipeline — not search, not training. This provides direct motivation for **learned process reward models** as a more scalable alternative to LLM-as-judge.

### Overall results

| Model | WebShop Score |
|---|---|
| Raw Llama-3.1-8B-Instruct | 0.2034 |
| + Agent-R (ours, 1 round LoRA) | **0.2316 (+13.9%)** |
| + Agent-R (paper, 3 rounds full-FT) | 0.6391 |

The gap to the paper's result is expected: we use 920 training samples (vs. ~5000), LoRA (vs. full fine-tuning), and 1 iteration (vs. 3).

## Pipeline Overview

```
MCTS Exploration  →  Revision Trajectory  →  LoRA Fine-tuning  →  Evaluation
(mcts_collection.py)  (path_collection.py)    (XTuner + ZeRO-2)    (eval.py)
     vLLM + WebShop     LLM-as-verifier        Llama-3.1-8B        vLLM + WebShop
     66 trees            920 samples            loss 1.09→0.10      200 test episodes
     ~75 min             ~330 min               ~73 min             ~90 min
```

## Repository Structure

```
├── README.md
├── configs/
│   └── llama3_lora_webshop.py       # XTuner training config (LoRA + DeepSpeed ZeRO-2)
├── fixes/
│   └── path_collection.patch        # Bug fix: float() cast for ALPHA/BETA env vars
├── analysis/
│   └── revision_behavior.py         # Behavioral probe: partition episodes by revision trigger
└── results/
    └── eval_summary.json            # Final numbers for all comparisons
```

The training and evaluation code lives in the original [Agent-R](https://github.com/ByteDance-Seed/Agent-R) repository. This repo contains only our **configuration, bug fixes, analysis scripts, and findings**.

## Bugs Found in Original Repo

| Bug | Location | Fix |
|---|---|---|
| `os.environ["BETA"]` compared to float without cast | `path_collection.py:134,202,219` | Wrap with `float()` — see `fixes/` |
| `requirements.txt` lists `fastchat` (import name, not pip name) | `requirements.txt` | Install as `fschat[model_worker,webui]` |
| `test_id/` directory missing | `eval.py:65` | Copy from `mcts_utils/webshop/webshop_test.json` |
| `xtuner_config/` directory missing | README | Generate via `xtuner copy-cfg` and customize |

## Training Adaptation (Single-GPU)

The paper uses multi-GPU full fine-tuning. On a single RTX 4090 (49GB):

| Attempt | Method | Result |
|---|---|---|
| 1 | Full fine-tuning + ZeRO-2 | OOM (~64GB needed) |
| 2 | QLoRA (4-bit) + ZeRO-2 | `bitsandbytes` incompatible with triton 3.6 |
| 3 | **LoRA (fp16) + ZeRO-2** | **31GB VRAM, converged** |

## Environment

- **Hardware:** AutoDL cloud, RTX 4090 (49GB), 92GB RAM
- **Model:** Llama-3.1-8B-Instruct via vLLM 0.6.3
- **Environment:** WebShop (1000-item dataset)
- **Training:** XTuner 0.2.0, DeepSpeed ZeRO-2, LoRA r=64
- **Total time:** ~11.5 hours (single GPU)

## References

- [Agent-R: Training Language Model Agents to Reflect via Iterative Self-Training](https://arxiv.org/abs/2501.11425) (Yuan et al., 2025)
- [AgentGym](https://github.com/WooooDyy/AgentGym) (Environment server)
- [XTuner](https://github.com/InternLM/xtuner) (Training framework)
