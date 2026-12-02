# StaticCap-ACE-Head

**100% weight-tied, exact 2-level Adaptive/Clustered Softmax in pure JAX/XLA.**

`StaticCap-ACE-Head` eliminates the dense vocabulary softmax bottleneck on TPUs, GPUs, and CPUs without untied projection matrices, bottleneck projections, dynamic shapes, or XLA graph recompilations. It partitions a strictly train-only Zipfian-ordered vocabulary into a direct high-frequency root head and $K$ power-of-two tail clusters, using zero-copy `lax.dynamic_slice` over the tied embedding matrix `tok_emb` and static capacity buffers `(C_k + 1)` for every cluster.

---

## Mathematical Formulation

Given a hidden state $h \in \mathbb{R}^D$, a Zipfian-ordered tied embedding table $W_{\text{emb}} \in \mathbb{R}^{V \times D}$, and a lightweight cluster router $W_{\text{router}} \in \mathbb{R}^{K \times D}$, the vocabulary $[0, V)$ is partitioned into:

- **Root head** $\mathcal{H} = [0, H)$ containing the $H$ most frequent tokens, and
- **$K$ contiguous tail clusters** $\mathcal{C}_k = [s_k, e_k)$ for $k \in \{0, \dots, K-1\}$ with $s_0 = H$, $e_{K-1} = V$, and power-of-two widths (e.g. for $V=16{,}384, H=1{,}024, K=4$: $[1024, 2048), [2048, 4096), [4096, 8192), [8192, 16384)$).

The root matrix $W_{\text{root}} = [W_{\text{emb}}[0:H];\, W_{\text{router}}] \in \mathbb{R}^{(H+K) \times D}$ defines a normalized $(H+K)$-way distribution:

```math
P_{\text{root}}(c \mid h) = \frac{\exp(h^\top w_{\text{root}, c})}{\sum_{j=0}^{H+K-1} \exp(h^\top w_{\text{root}, j})}
```

Within each tail cluster $k$, conditional probabilities use only the zero-copy embedding slice $W_{\text{emb}}[s_k:e_k]$:

```math
P_{\text{cluster}}(v \mid h, k) = \frac{\exp(h^\top W_{\text{emb}}[v])}{\sum_{u=s_k}^{e_k - 1} \exp(h^\top W_{\text{emb}}[u])}, \quad v \in [s_k, e_k)
```

By the chain rule of probability, the exact probability over the full vocabulary is:

```math
P(v \mid h) = \begin{cases} P_{\text{root}}(v \mid h), & v \in [0, H) \\ P_{\text{root}}(H + k \mid h) \cdot P_{\text{cluster}}(v \mid h, k), & v \in [s_k, e_k) \end{cases}
```

Summing across all $v \in [0, V)$ yields $\sum_{v=0}^{V-1} P(v \mid h) = 1$ identically (verified to $\max |\sum P - 1| \le 1.2 \times 10^{-7}$ in FP32).

---

## Why Pure XLA Static Capacity + `lax.dynamic_slice` Matters

1. **100% Weight-Tied & Zero-Copy:** No untied `lm_head` parameters and no `gather`/`index_select` copies of embedding rows. Only $W_{\text{router}} \in \mathbb{R}^{K \times D}$ is added ($K=4, D=512 \implies +2{,}048$ parameters, or $+0.01\%$ on a 20M model).
2. **Zero XLA Recompiles:** Dynamic boolean-mask compaction (`h[mask]`) produces data-dependent shapes that break `jax.jit` static compilation on TPU/XLA. Instead, each cluster $k$ computes `pos = cumsum(in_k) - 1`, packs kept tokens into a static buffer of shape `(C_k + 1, D)` (routing non-cluster tokens to sentinel slot `C_k`), and executes `lax.dot_general(..., preferred_element_type=jnp.float32)` on the fixed slice `[:C_k]`.
3. **Exact FP32 Loss & Eval Parity:** Matmuls can execute in `bfloat16`/`float16`, while accumulation, `logsumexp`, and cross-entropy remain in FP32. Evaluation (`ace_exact_eval_nll`) is 100% dropless FP32.
4. **5.48x LM-Head FLOP Reduction ($V=16{,}384, D=512, H=1{,}024, K=4$):** Training LM-head FLOPs drop from $6VD = 50.33\text{ MFLOPs/tok}$ to **$9.18\text{ MFLOPs/tok}$** (with Zipf-calibrated static capacities).

---

## Measured Results

All experiments below use $V=16{,}384$, $D=512$, $T=512$, $H=1{,}024$, $K=4$ on a 1-epoch multilingual EN/ES/Python corpus with strictly train-only frequency bijections and 100% dropless FP32 validation.

| Platform | Configuration | Head FLOPs/tok | Speed / Throughput | Validation BPB | Norm Error / Overflows |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **NVIDIA Tesla T4** | LoopSparse v1 (Dense Tied Head) | 50.33 M | 42,701 tok/s | 1.8201 BPB | Exact dense baseline |
| **NVIDIA Tesla T4** | LoopSparse + **StaticCap-ACE-Head** | **9.18 M (5.48x less)** | **92,007 tok/s (2.155x)** | **1.7153 BPB (-0.1048)** | `1.19e-7` / `0` ovf (`12.21M` tok) |
| **Google Cloud TPU v5e-1** | Anchor-25M (AdamW, Dense Tied Head) | 50.33 M | — | 1.2705 BPB (`23.11 PF`) | Dense baseline (`125.04M` tok) |
| **Google Cloud TPU v5e-1** | Dense-25M + QK-Norm + **ACE** + TurboMuon | **~9.6 M** | — | **1.2381 BPB (-0.0324)** | `<= 1.2e-7` / `0` ovf (`22.70 PF`) |

On Tesla T4 iso-FLOP (`0.954 PFLOPs`), `StaticCap-ACE-Head` achieved $R_{\text{FLOP}} = 1.640\times$ and wall-clock $R_{\text{phys}} = 2.307\times$ over the dense tied head baseline while cutting peak VRAM from `1.58 GB` to `1.34 GB`.

---

## Quickstart

### Installation

```bash
pip install -e .
```

Or install directly with JAX and NumPy (`Python >= 3.10`, `jax >= 0.4.30`, `numpy >= 1.24`).

### Minimal Usage

```python
import jax
import jax.numpy as jnp
import numpy as np
from staticcap_ace_head import (
    ACEHeadConfig,
    ace_exact_eval_nll,
    ace_static_cap_train_loss,
    fit_train_only_bijection,
    init_ace_router,
)

# 1. Fit Zipfian bijection & static capacities strictly on training target IDs
vocab_size, d_model, head_size, n_clusters = 16384, 512, 1024, 4
batch_size, seq_len = 16, 512
micro_tokens = batch_size * seq_len

bio = fit_train_only_bijection(
    train_target_ids,  # 1D/ND integer array from training split ONLY
    vocab_size=vocab_size,
    head_size=head_size,
    n_clusters=n_clusters,
    micro_tokens=micro_tokens,
)
old_to_new = bio["old_to_new"]  # Apply to both train & val token IDs before embedding lookup

cfg = ACEHeadConfig(
    vocab_size=vocab_size,
    d_model=d_model,
    head_size=head_size,
    n_clusters=n_clusters,
    bounds=bio["bounds"],
    caps=bio["caps"],
    compute_dtype="bfloat16",
)

# 2. Initialize lightweight router [K, D] in FP32
key = jax.random.PRNGKey(0)
router_params = init_ace_router(key, cfg)  # {"cluster_router": [K, D]}

# 3. Inside jitted training step (static shapes, zero recompiles):
loss_ce, overflow_count = ace_static_cap_train_loss(
    h,               # [B, T, D] hidden states
    tok_emb,         # [V, D] Zipf-ordered tied embeddings
    router_params["cluster_router"],
    y_ids_permuted,  # [B, T] mapped via old_to_new
    valid_mask,      # [B, T] bool
    cfg,
    micro_tokens=micro_tokens,
)

# 4. Exact 100% dropless FP32 evaluation:
per_token_nll, max_prob_norm_err = ace_exact_eval_nll(
    h, tok_emb, router_params["cluster_router"], y_ids_permuted, cfg
)
```

### Run Unit Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

### Run Reproducible Benchmark

CPU smoke benchmark (`V=4096, D=256, B=4, T=128`, FP32, `block_until_ready()` synchronized):

```bash
python benchmarks/bench_ace_head.py --smoke-cpu
```

Full TPU/GPU benchmark (`V=16384, D=512, H=1024, B=16, T=512`, BF16):

```bash
python benchmarks/bench_ace_head.py --tpu
```

---

## Honest Limitations

- **Scaling with $V/D$:** The LM-head compute fraction scales as $O(V/D)$ relative to transformer block width. Speedups are largest for small/medium models and/or large vocabularies (e.g., $V \in [16\text{k}, 128\text{k}]$, $D \in [512, 2048]$) and diminish at $70\text{B}+$ scale where $D \gg V/16$ and the LM head is already a small fraction of total FLOPs.
- **Train-Only Frequency Bijection:** `fit_train_only_bijection` must be computed strictly on the training split (or tokenizer merge order) and never on validation/test data. Validation tokens with unseen frequencies still evaluate cleanly via `ace_exact_eval_nll` (which is 100% dropless), though severe domain shift can shift head mass.
- **Optimizer Assignment for `cluster_router`:** `cluster_router` ($[K, D]$) acts as a class-prototype projection paired with Zipfian embeddings. Keep `cluster_router` (alongside `tok_emb`) under standard AdamW rather than orthogonalized/spectral matrix optimizers such as Muon or TurboMuon.
- **Static Capacity Overflow Monitoring:** If a microbatch has an extreme burst of tail tokens exceeding `caps[k]`, excess tokens beyond `caps[k]` in cluster $k$ are dropped from that cluster's conditional CE term (while still receiving root-level routing supervision). Always monitor `overflow_count` and set `cap_multiplier >= 1.75` so overflows remain at `0`.

---

## License

Apache License 2.0 — Copyright 2026 Musil Research. See [LICENSE](LICENSE).
