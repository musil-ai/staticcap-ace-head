# Copyright 2026 Musil Research
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""100% weight-tied, exact 2-level StaticCap-ACE-Head in pure JAX/XLA."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Sequence, Tuple

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

_COMPUTE_DTYPES: Dict[str, jnp.dtype] = {
    "bfloat16": jnp.bfloat16,
    "float16": jnp.float16,
    "float32": jnp.float32,
}


def build_power_of_two_bounds(
    vocab_size: int,
    head_size: int,
    n_clusters: int = 4,
) -> Tuple[Tuple[int, int], ...]:
    """Build contiguous power-of-two tail cluster bounds ``[head_size, vocab_size)``.

    Args:
        vocab_size: Total vocabulary size ``V``.
        head_size: Number of high-frequency tokens placed directly in the root head ``H``.
        n_clusters: Number of tail clusters ``K >= 1``.

    Returns:
        Tuple of ``K`` half-open index intervals ``(start, end)`` partitioning ``[H, V)``.
    """
    vocab_size = int(vocab_size)
    head_size = int(head_size)
    n_clusters = int(n_clusters)
    if head_size <= 0:
        raise ValueError(f"head_size must be positive, got {head_size}")
    if n_clusters < 1:
        raise ValueError(f"n_clusters must be >= 1, got {n_clusters}")
    if vocab_size - head_size < n_clusters:
        raise ValueError(
            f"vocab_size - head_size ({vocab_size - head_size}) must be >= n_clusters ({n_clusters})"
        )

    if vocab_size == 16384 and head_size == 1024 and n_clusters == 4:
        return ((1024, 2048), (2048, 4096), (4096, 8192), (8192, 16384))

    tail = vocab_size - head_size
    if n_clusters == 1:
        return ((head_size, vocab_size),)

    weights = [2.0 ** k for k in range(n_clusters)]
    w_sum = sum(weights)
    bounds = []
    cur = head_size
    for k in range(n_clusters):
        if k == n_clusters - 1:
            nxt = vocab_size
        else:
            sz = max(1, int(round(tail * (weights[k] / w_sum))))
            if tail >= 64 * n_clusters:
                sz = max(16, (sz // 16) * 16)
            nxt = min(vocab_size - (n_clusters - 1 - k), cur + sz)
        bounds.append((cur, nxt))
        cur = nxt
    return tuple(bounds)


@dataclass(frozen=True)
class ACEHeadConfig:
    """Configuration for 100% weight-tied 2-level StaticCap-ACE-Head.

    Attributes:
        vocab_size: Vocabulary size ``V``.
        d_model: Hidden / embedding dimension ``D``.
        head_size: Root head vocabulary size ``H`` (most-frequent tokens ``[0, H)``).
        n_clusters: Number of tail clusters ``K`` when ``bounds`` is not explicitly given.
        bounds: Optional explicit contiguous ``(start, end)`` intervals covering ``[H, V)``.
        caps: Optional explicit static token capacities ``(C_0, ..., C_{K-1})`` per cluster.
        compute_dtype: Matmul input dtype (``"bfloat16"``, ``"float16"``, or ``"float32"``).
            All reductions, ``logsumexp``, and loss accumulations remain in FP32.
    """

    vocab_size: int
    d_model: int
    head_size: int = 1024
    n_clusters: int = 4
    bounds: Tuple[Tuple[int, int], ...] = ()
    caps: Tuple[int, ...] = ()
    compute_dtype: str = "bfloat16"

    def __post_init__(self) -> None:
        if self.vocab_size <= 0 or self.d_model <= 0 or self.head_size <= 0:
            raise ValueError(
                f"vocab_size, d_model, head_size must be positive; got "
                f"({self.vocab_size}, {self.d_model}, {self.head_size})"
            )
        if self.compute_dtype not in _COMPUTE_DTYPES:
            raise ValueError(
                f"Unsupported compute_dtype={self.compute_dtype!r}; "
                f"expected one of {tuple(_COMPUTE_DTYPES)}"
            )
        bounds = self.resolved_bounds()
        if not bounds:
            raise ValueError("bounds must be non-empty")
        expected_st = self.head_size
        for st, en in bounds:
            if st != expected_st or en <= st:
                raise ValueError(
                    f"bounds must contiguously partition [{self.head_size}, {self.vocab_size}), "
                    f"got {bounds}"
                )
            expected_st = en
        if expected_st != self.vocab_size:
            raise ValueError(
                f"bounds must end at vocab_size={self.vocab_size}, got {expected_st}"
            )
        if self.caps:
            if len(self.caps) != len(bounds):
                raise ValueError(
                    f"caps length ({len(self.caps)}) must match number of clusters ({len(bounds)})"
                )
            if any(int(c) <= 0 for c in self.caps):
                raise ValueError(f"all static caps must be positive, got {self.caps}")

    @property
    def jnp_dtype(self) -> jnp.dtype:
        """JAX compute dtype for input activations and weight slices."""
        return _COMPUTE_DTYPES[self.compute_dtype]

    def resolved_bounds(self) -> Tuple[Tuple[int, int], ...]:
        """Return explicit ``bounds`` or power-of-two bounds for ``[head_size, vocab_size)``."""
        if self.bounds:
            return tuple((int(st), int(en)) for st, en in self.bounds)
        return build_power_of_two_bounds(self.vocab_size, self.head_size, self.n_clusters)

    def resolved_caps(self, micro_tokens: int) -> Tuple[int, ...]:
        """Return static per-cluster buffer capacities for a microbatch of ``micro_tokens``."""
        micro_tokens = int(micro_tokens)
        if micro_tokens <= 0:
            raise ValueError(f"micro_tokens must be positive, got {micro_tokens}")
        bounds = self.resolved_bounds()
        if self.caps:
            return tuple(int(c) for c in self.caps)
        min_c = 512 if micro_tokens >= 2048 else max(1, min(micro_tokens, max(32, micro_tokens // 4)))
        al = 128 if micro_tokens >= 2048 else (16 if micro_tokens >= 16 else 1)
        return tuple(
            min(micro_tokens, max(min_c, ((int(0.15 * micro_tokens) + al - 1) // al) * al))
            for _ in bounds
        )


def fit_train_only_bijection(
    train_target_ids: Any,
    vocab_size: int,
    head_size: int = 1024,
    n_clusters: int = 4,
    micro_tokens: int = 8192,
    cap_multiplier: float = 1.75,
    min_cap: int = 512,
    align: int = 128,
) -> Dict[str, Any]:
    """Fit a Zipfian frequency bijection and static cluster capacities strictly on train targets.

    Args:
        train_target_ids: Integer array-like of target token IDs from the training split only.
        vocab_size: Vocabulary size ``V``.
        head_size: Root head size ``H``.
        n_clusters: Number of tail clusters ``K``.
        micro_tokens: Static microbatch token count ``M = B * T`` used to size capacities.
        cap_multiplier: Safety factor over empirical cluster probability mass (default ``1.75``).
        min_cap: Minimum capacity per cluster before clamping to ``micro_tokens``.
        align: Alignment multiple for static buffer shapes (``128`` recommended for TPU MXU).

    Returns:
        Dictionary containing:
            - ``old_to_new``: ``int64[V]`` permutation mapping original IDs to Zipf-ranked IDs.
            - ``new_to_old``: ``int64[V]`` inverse permutation mapping Zipf-ranked IDs to original IDs.
            - ``bounds``: Contiguous cluster bounds ``Tuple[Tuple[int, int], ...]``.
            - ``caps``: Static per-cluster buffer capacities ``Tuple[int, ...]``.
            - ``head_mass_frac``: Fraction of training tokens falling in the root head ``[0, H)``.
            - ``cluster_mass_fracs``: Empirical fraction of training tokens in each tail cluster.
    """
    vocab_size = int(vocab_size)
    micro_tokens = int(micro_tokens)
    min_cap = int(min_cap)
    align = int(align)
    if micro_tokens <= 0:
        raise ValueError(f"micro_tokens must be positive, got {micro_tokens}")
    if cap_multiplier <= 0.0:
        raise ValueError(f"cap_multiplier must be positive, got {cap_multiplier}")
    if align <= 0:
        raise ValueError(f"align must be positive, got {align}")

    flat_ids = np.asarray(train_target_ids, dtype=np.int64).reshape(-1)
    if flat_ids.size == 0:
        raise ValueError("train_target_ids must be non-empty")
    if int(flat_ids.min()) < 0 or int(flat_ids.max()) >= vocab_size:
        raise ValueError(
            f"train_target_ids must lie in [0, {vocab_size}), "
            f"got [{int(flat_ids.min())}, {int(flat_ids.max())}]"
        )

    counts = np.bincount(flat_ids, minlength=vocab_size).astype(np.float64)
    new_to_old = np.argsort(-counts, kind="stable").astype(np.int64)
    old_to_new = np.empty_like(new_to_old)
    old_to_new[new_to_old] = np.arange(vocab_size, dtype=np.int64)
    sorted_probs = counts[new_to_old] / max(float(counts.sum()), 1.0)

    bounds = build_power_of_two_bounds(vocab_size, head_size, n_clusters)
    caps = []
    cluster_masses = []
    for st, en in bounds:
        mass = float(sorted_probs[st:en].sum())
        cluster_masses.append(mass)
        raw = int(math.ceil(float(micro_tokens) * mass * float(cap_multiplier)))
        cap = max(min_cap, ((raw + align - 1) // align) * align)
        caps.append(min(micro_tokens, cap))

    return {
        "old_to_new": old_to_new,
        "new_to_old": new_to_old,
        "bounds": bounds,
        "caps": tuple(caps),
        "head_mass_frac": float(sorted_probs[:head_size].sum()),
        "cluster_mass_fracs": tuple(cluster_masses),
    }


def init_ace_router(key: jax.Array, cfg: ACEHeadConfig) -> Dict[str, jax.Array]:
    """Initialize the lightweight FP32 cluster router ``[K, D]`` for StaticCap-ACE-Head."""
    n_clusters = len(cfg.resolved_bounds())
    router = jax.random.normal(key, (n_clusters, cfg.d_model), dtype=jnp.float32) * 0.02
    return {"cluster_router": router}


def _validate_head_inputs(
    h: jax.Array,
    tok_emb: jax.Array,
    cluster_router: jax.Array,
    y_ids: jax.Array,
    cfg: ACEHeadConfig,
    valid_mask: jax.Array | None = None,
) -> Tuple[Tuple[int, ...], int, int]:
    if h.ndim not in (2, 3):
        raise ValueError(f"h must have shape [B, T, D] or [M, D], got {h.shape}")
    batch_shape = tuple(int(s) for s in h.shape[:-1])
    d_model = int(h.shape[-1])
    if d_model != cfg.d_model:
        raise ValueError(f"h last dim ({d_model}) != cfg.d_model ({cfg.d_model})")
    if tok_emb.shape != (cfg.vocab_size, cfg.d_model):
        raise ValueError(
            f"tok_emb must have shape {(cfg.vocab_size, cfg.d_model)}, got {tok_emb.shape}"
        )
    n_clusters = len(cfg.resolved_bounds())
    if cluster_router.shape != (n_clusters, cfg.d_model):
        raise ValueError(
            f"cluster_router must have shape {(n_clusters, cfg.d_model)}, got {cluster_router.shape}"
        )
    if tuple(int(s) for s in y_ids.shape) != batch_shape:
        raise ValueError(f"y_ids shape {y_ids.shape} must match h batch shape {batch_shape}")
    if valid_mask is not None and tuple(int(s) for s in valid_mask.shape) != batch_shape:
        raise ValueError(
            f"valid_mask shape {valid_mask.shape} must match h batch shape {batch_shape}"
        )
    m_tokens = 1
    for dim in batch_shape:
        m_tokens *= dim
    return batch_shape, m_tokens, d_model


def ace_static_cap_train_loss(
    h: jax.Array,
    tok_emb: jax.Array,
    cluster_router: jax.Array,
    y_ids: jax.Array,
    valid_mask: jax.Array,
    cfg: ACEHeadConfig,
    micro_tokens: int,
) -> Tuple[jax.Array, jax.Array]:
    """Compute exact 2-level StaticCap-ACE-Head training cross-entropy loss in pure XLA.

    Uses zero-copy ``lax.dynamic_slice`` over ``tok_emb``, ``lax.dot_general`` with
    ``preferred_element_type=jnp.float32`` accumulation, and static per-cluster buffer
    capacities ``(C_k + 1)`` so XLA compiles a single static graph with zero recompiles.

    Args:
        h: Final hidden states of shape ``[B, T, D]`` or ``[M, D]``.
        tok_emb: Tied token embedding table of shape ``[V, D]`` (Zipf-ordered).
        cluster_router: Cluster router weights of shape ``[K, D]``.
        y_ids: Target token IDs of shape ``[B, T]`` or ``[M]``.
        valid_mask: Boolean mask of shape ``[B, T]`` or ``[M]`` (``False`` positions are masked).
        cfg: ``ACEHeadConfig`` instance.
        micro_tokens: Static number of tokens ``M`` in ``h`` (must match ``B * T`` or ``M``).

    Returns:
        ``(loss_ce, overflow_count)`` as scalar ``jnp.float32`` arrays.
    """
    _, m_tokens, d_model = _validate_head_inputs(
        h, tok_emb, cluster_router, y_ids, cfg, valid_mask=valid_mask
    )
    if m_tokens != int(micro_tokens):
        raise ValueError(
            f"Flattened token count M={m_tokens} must equal static micro_tokens={micro_tokens}"
        )

    head_size = cfg.head_size
    bounds = cfg.resolved_bounds()
    caps = cfg.resolved_caps(micro_tokens)
    dtype = cfg.jnp_dtype

    hf = h.reshape(m_tokens, d_model).astype(dtype)
    yf = y_ids.reshape(m_tokens).astype(jnp.int32)
    vm = valid_mask.reshape(m_tokens).astype(jnp.bool_)
    # Neutralize masked targets so invalid/padding IDs have 0.00e+00 loss & gradient impact.
    yf_safe = jnp.where(vm, yf, 0)

    # 1. Root logits [M, H + K] via zero-copy slice of tok_emb[:H]
    w_head = lax.dynamic_slice(tok_emb, (0, 0), (head_size, d_model)).astype(dtype)
    w_root = jnp.concatenate([w_head, cluster_router.astype(dtype)], axis=0)
    root_logits = lax.dot_general(
        hf,
        w_root,
        dimension_numbers=(((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    root_lse = jax.scipy.special.logsumexp(root_logits, axis=-1)

    root_tgt = yf_safe
    for k, (st, en) in enumerate(bounds):
        in_k = (yf_safe >= st) & (yf_safe < en)
        root_tgt = jnp.where(in_k, head_size + k, root_tgt)
    root_nll = root_lse - jnp.take_along_axis(root_logits, root_tgt[:, None], axis=-1).squeeze(-1)

    # 2. Tail cluster static-capacity packed cross-entropy
    tail_nll_sum = jnp.asarray(0.0, dtype=jnp.float32)
    ovf_tot = jnp.asarray(0.0, dtype=jnp.float32)
    for (st, en), cap_k in zip(bounds, caps):
        in_k = vm & (yf_safe >= st) & (yf_safe < en)
        pos = jnp.cumsum(in_k.astype(jnp.int32)) - 1
        kept = in_k & (pos < cap_k)
        ovf_tot = ovf_tot + jnp.sum((in_k & (pos >= cap_k)).astype(jnp.float32))

        slot = jnp.where(kept, pos, cap_k)
        h_buf = jnp.zeros((cap_k + 1, d_model), dtype=dtype).at[slot].set(hf)
        y_local = jnp.where(kept, yf_safe - st, 0)
        y_buf = jnp.zeros((cap_k + 1,), dtype=jnp.int32).at[slot].set(y_local)
        m_buf = jnp.zeros((cap_k + 1,), dtype=jnp.float32).at[slot].set(kept.astype(jnp.float32))

        wk = lax.dynamic_slice(tok_emb, (st, 0), (en - st, d_model)).astype(dtype)
        logits_k = lax.dot_general(
            h_buf[:cap_k],
            wk,
            dimension_numbers=(((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        lse_k = jax.scipy.special.logsumexp(logits_k, axis=-1)
        tgt_k = jnp.take_along_axis(logits_k, y_buf[:cap_k, None], axis=-1).squeeze(-1)
        tail_nll_sum = tail_nll_sum + jnp.sum((lse_k - tgt_k) * m_buf[:cap_k])

    vm_f = vm.astype(jnp.float32)
    denom = jnp.maximum(jnp.sum(vm_f), 1.0)
    loss_ce = (jnp.sum(root_nll * vm_f) + tail_nll_sum) / denom
    return loss_ce, ovf_tot


def ace_exact_eval_nll(
    h: jax.Array,
    tok_emb: jax.Array,
    cluster_router: jax.Array,
    y_ids: jax.Array,
    cfg: ACEHeadConfig,
) -> Tuple[jax.Array, jax.Array]:
    """Compute 100% dropless FP32 per-token NLL and exact probability normalization error.

    Args:
        h: Hidden states of shape ``[B, T, D]`` or ``[M, D]``.
        tok_emb: Tied token embedding table of shape ``[V, D]``.
        cluster_router: Cluster router weights of shape ``[K, D]``.
        y_ids: Target token IDs of shape ``[B, T]`` or ``[M]``.
        cfg: ``ACEHeadConfig`` instance.

    Returns:
        ``(per_token_nll, max_prob_norm_err)`` where ``per_token_nll`` has shape ``y_ids.shape``
        in ``jnp.float32`` and ``max_prob_norm_err`` is ``max_i |sum_{v=0}^{V-1} P(v|h_i) - 1|``.
    """
    batch_shape, m_tokens, d_model = _validate_head_inputs(h, tok_emb, cluster_router, y_ids, cfg)

    head_size = cfg.head_size
    bounds = cfg.resolved_bounds()

    hf = h.reshape(m_tokens, d_model).astype(jnp.float32)
    yf = y_ids.reshape(m_tokens).astype(jnp.int32)
    w_emb = tok_emb.astype(jnp.float32)

    w_head = lax.dynamic_slice(w_emb, (0, 0), (head_size, d_model))
    w_root = jnp.concatenate([w_head, cluster_router.astype(jnp.float32)], axis=0)
    root_logits = lax.dot_general(
        hf,
        w_root,
        dimension_numbers=(((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    root_lse = jax.scipy.special.logsumexp(root_logits, axis=-1)

    root_tgt = yf
    for k, (st, en) in enumerate(bounds):
        root_tgt = jnp.where((yf >= st) & (yf < en), head_size + k, root_tgt)
    nll = root_lse - jnp.take_along_axis(root_logits, root_tgt[:, None], axis=-1).squeeze(-1)

    p_root = jnp.exp(root_logits - root_lse[:, None])
    p_sum = jnp.sum(p_root[:, :head_size], axis=-1)

    for k, (st, en) in enumerate(bounds):
        in_k = (yf >= st) & (yf < en)
        wk = lax.dynamic_slice(w_emb, (st, 0), (en - st, d_model))
        logits_k = lax.dot_general(
            hf,
            wk,
            dimension_numbers=(((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        lse_k = jax.scipy.special.logsumexp(logits_k, axis=-1)
        y_loc = jnp.where(in_k, yf - st, 0)
        tgt_k = jnp.take_along_axis(logits_k, y_loc[:, None], axis=-1).squeeze(-1)
        nll = jnp.where(in_k, nll + (lse_k - tgt_k), nll)

        pk_sum = jnp.sum(jnp.exp(logits_k - lse_k[:, None]), axis=-1)
        p_sum = p_sum + p_root[:, head_size + k] * pk_sum

    max_prob_norm_err = jnp.max(jnp.abs(p_sum - 1.0))
    return nll.reshape(batch_shape), max_prob_norm_err


def dense_lm_head_flops_per_token(vocab_size: int, d_model: int) -> float:
    """Exact training FLOPs/token (forward + backward = 6*V*D) for a standard dense LM head."""
    return float(6.0 * int(vocab_size) * int(d_model))


def ace_flops_per_token(cfg: ACEHeadConfig, micro_tokens: int) -> float:
    """Exact training FLOPs/token for StaticCap-ACE-Head given static capacities."""
    micro_tokens = int(micro_tokens)
    bounds = cfg.resolved_bounds()
    caps = cfg.resolved_caps(micro_tokens)
    n_clusters = len(bounds)
    head_macs = (cfg.head_size + n_clusters) * cfg.d_model + sum(
        (float(cap_k) / float(micro_tokens)) * (en - st) * cfg.d_model
        for (st, en), cap_k in zip(bounds, caps)
    )
    return float(6.0 * head_macs)
