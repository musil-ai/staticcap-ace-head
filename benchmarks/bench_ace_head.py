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

"""Reproducible benchmark comparing Dense Tied Softmax vs StaticCap-ACE-Head in pure JAX/XLA."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Tuple

# Allow running directly without `pip install -e .`
_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

from staticcap_ace_head import (
    ACEHeadConfig,
    ace_exact_eval_nll,
    ace_flops_per_token,
    ace_static_cap_train_loss,
    dense_lm_head_flops_per_token,
    fit_train_only_bijection,
    init_ace_router,
)


def _sample_zipf_stream(seed: int, vocab_size: int, n_tokens: int, s: float = 1.10) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, vocab_size + 1, dtype=np.float64)
    probs = ranks ** (-s)
    probs /= probs.sum()
    return rng.choice(vocab_size, size=n_tokens, replace=True, p=probs).astype(np.int32)


def _dense_tied_train_loss(
    h: jax.Array,
    tok_emb: jax.Array,
    y_ids: jax.Array,
    valid_mask: jax.Array,
    compute_dtype: jnp.dtype,
) -> jax.Array:
    b_dim, t_dim, d_dim = h.shape
    m_tokens = b_dim * t_dim
    hf = h.reshape(m_tokens, d_dim).astype(compute_dtype)
    yf = y_ids.reshape(m_tokens).astype(jnp.int32)
    vm = valid_mask.reshape(m_tokens).astype(jnp.bool_)
    yf_safe = jnp.where(vm, yf, 0)

    logits = lax.dot_general(
        hf,
        tok_emb.astype(compute_dtype),
        dimension_numbers=(((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    lse = jax.scipy.special.logsumexp(logits, axis=-1)
    tgt = jnp.take_along_axis(logits, yf_safe[:, None], axis=-1).squeeze(-1)
    vm_f = vm.astype(jnp.float32)
    return jnp.sum((lse - tgt) * vm_f) / jnp.maximum(jnp.sum(vm_f), 1.0)


def _bench_fn(fn, args: Tuple[jax.Array, ...], warmup: int, iters: int) -> float:
    for _ in range(warmup):
        out = fn(*args)
        jax.block_until_ready(out)
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn(*args)
        jax.block_until_ready(out)
    t1 = time.perf_counter()
    return (t1 - t0) * 1000.0 / float(iters)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Dense Tied Softmax vs StaticCap-ACE-Head.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--smoke-cpu",
        action="store_true",
        help="Compact CPU smoke benchmark (V=4096, d=256, H=256, B=4, T=128, FP32).",
    )
    mode.add_argument(
        "--tpu",
        action="store_true",
        help="Full TPU/GPU scale benchmark (V=16384, d=512, H=1024, B=16, T=512, BF16).",
    )
    parser.add_argument("--steps", type=int, default=20, help="Timed iterations per measurement.")
    parser.add_argument("--warmup", type=int, default=3, help="Warmup iterations per measurement.")
    parser.add_argument("--seed", type=int, default=17, help="PRNG seed.")
    args = parser.parse_args()

    use_tpu = bool(args.tpu)
    if not args.smoke_cpu and not args.tpu:
        # Default to --smoke-cpu when no mode flag is passed.
        use_tpu = False

    if use_tpu:
        vocab_size, d_model, head_size, n_clusters = 16384, 512, 1024, 4
        batch_size, seq_len = 16, 512
        compute_dtype = "bfloat16"
        min_cap, align = 512, 128
    else:
        vocab_size, d_model, head_size, n_clusters = 4096, 256, 256, 4
        batch_size, seq_len = 4, 128
        compute_dtype = "float32"
        min_cap, align = 64, 16

    micro_tokens = batch_size * seq_len
    train_sample = _sample_zipf_stream(args.seed, vocab_size, max(32768, micro_tokens * 8))
    bio = fit_train_only_bijection(
        train_sample,
        vocab_size=vocab_size,
        head_size=head_size,
        n_clusters=n_clusters,
        micro_tokens=micro_tokens,
        cap_multiplier=1.75,
        min_cap=min_cap,
        align=align,
    )

    cfg_train = ACEHeadConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        head_size=head_size,
        n_clusters=n_clusters,
        bounds=bio["bounds"],
        caps=bio["caps"],
        compute_dtype=compute_dtype,
    )
    cfg_fp32 = ACEHeadConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        head_size=head_size,
        n_clusters=n_clusters,
        bounds=bio["bounds"],
        caps=bio["caps"],
        compute_dtype="float32",
    )

    key = jax.random.PRNGKey(args.seed)
    k_h, k_emb, k_router = jax.random.split(key, 3)
    h = jax.random.normal(k_h, (batch_size, seq_len, d_model), dtype=cfg_train.jnp_dtype) * 0.5
    tok_emb = jax.random.normal(k_emb, (vocab_size, d_model), dtype=cfg_train.jnp_dtype) * 0.1
    router = init_ace_router(k_router, cfg_train)["cluster_router"]

    raw_batch = _sample_zipf_stream(args.seed + 1, vocab_size, micro_tokens)
    y_ids = jnp.asarray(bio["old_to_new"][raw_batch].reshape(batch_size, seq_len), dtype=jnp.int32)
    valid_mask = jnp.ones((batch_size, seq_len), dtype=jnp.bool_)

    # Compile & verify correctness (parity + probability normalization)
    dense_step = jax.jit(
        jax.value_and_grad(
            lambda h_, w_: _dense_tied_train_loss(h_, w_, y_ids, valid_mask, cfg_train.jnp_dtype),
            argnums=(0, 1),
        )
    )
    ace_step = jax.jit(
        jax.value_and_grad(
            lambda h_, w_, r_: ace_static_cap_train_loss(
                h_, w_, r_, y_ids, valid_mask, cfg_train, micro_tokens=micro_tokens
            ),
            argnums=(0, 1, 2),
            has_aux=True,
        )
    )

    ace_train_fp32, ovf_fp32 = jax.jit(
        lambda h_, w_, r_: ace_static_cap_train_loss(
            h_, w_, r_, y_ids, valid_mask, cfg_fp32, micro_tokens=micro_tokens
        )
    )(h.astype(jnp.float32), tok_emb.astype(jnp.float32), router)
    eval_nll, max_prob_err = jax.jit(
        lambda h_, w_, r_: ace_exact_eval_nll(h_, w_, r_, y_ids, cfg_fp32)
    )(h.astype(jnp.float32), tok_emb.astype(jnp.float32), router)
    jax.block_until_ready((ace_train_fp32, ovf_fp32, eval_nll, max_prob_err))

    dense_ms = _bench_fn(dense_step, (h, tok_emb), warmup=args.warmup, iters=args.steps)
    ace_ms = _bench_fn(ace_step, (h, tok_emb, router), warmup=args.warmup, iters=args.steps)

    dense_flops = dense_lm_head_flops_per_token(vocab_size, d_model)
    ace_flops = ace_flops_per_token(cfg_train, micro_tokens)
    flop_reduction = dense_flops / ace_flops
    speedup = dense_ms / ace_ms
    parity_abs_err = abs(float(ace_train_fp32) - float(jnp.mean(eval_nll)))

    print(f"Backend: {jax.default_backend()} | Devices: {jax.devices()}")
    print(
        f"Config: V={vocab_size}, D={d_model}, H={head_size}, K={n_clusters}, "
        f"B={batch_size}, T={seq_len} (M={micro_tokens}), dtype={compute_dtype}"
    )
    print(f"Bounds: {bio['bounds']} | Caps: {bio['caps']} | Head mass: {bio['head_mass_frac']:.4f}")
    print("-" * 78)
    print(
        f"Dense Tied Softmax  : {dense_flops / 1e6:7.2f} MFLOPs/tok | "
        f"fwd+bwd = {dense_ms:7.3f} ms/step ({micro_tokens / (dense_ms / 1000.0):,.0f} tok/s)"
    )
    print(
        f"StaticCap-ACE-Head  : {ace_flops / 1e6:7.2f} MFLOPs/tok | "
        f"fwd+bwd = {ace_ms:7.3f} ms/step ({micro_tokens / (ace_ms / 1000.0):,.0f} tok/s)"
    )
    print("-" * 78)
    print(
        f"FLOP reduction: {flop_reduction:.2f}x | Wall-clock speedup: {speedup:.2f}x | "
        f"Overflows: {int(ovf_fp32)} | max|sum P - 1|: {float(max_prob_err):.3e} | "
        f"Train/Eval NLL diff (FP32): {parity_abs_err:.3e}"
    )


if __name__ == "__main__":
    main()
