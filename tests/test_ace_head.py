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

"""Unit tests for StaticCap-ACE-Head."""

from __future__ import annotations

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from staticcap_ace_head import (
    ACEHeadConfig,
    ace_exact_eval_nll,
    ace_flops_per_token,
    ace_static_cap_train_loss,
    build_power_of_two_bounds,
    dense_lm_head_flops_per_token,
    fit_train_only_bijection,
    init_ace_router,
)


def _sample_zipf_tokens(rng: np.random.Generator, vocab_size: int, n_tokens: int, s: float = 1.08) -> np.ndarray:
    ranks = np.arange(1, vocab_size + 1, dtype=np.float64)
    probs = ranks ** (-s)
    probs /= probs.sum()
    return rng.choice(vocab_size, size=n_tokens, replace=True, p=probs).astype(np.int32)


class TestStaticCapACEHead(unittest.TestCase):
    def test_exact_probability_normalization(self) -> None:
        vocab_size = 2048
        d_model = 64
        head_size = 128
        n_clusters = 4
        cfg = ACEHeadConfig(
            vocab_size=vocab_size,
            d_model=d_model,
            head_size=head_size,
            n_clusters=n_clusters,
            compute_dtype="float32",
        )

        key = jax.random.PRNGKey(17)
        k_h, k_emb, k_router, k_y = jax.random.split(key, 4)
        h = jax.random.normal(k_h, (4, 16, d_model), dtype=jnp.float32) * 1.5
        tok_emb = jax.random.normal(k_emb, (vocab_size, d_model), dtype=jnp.float32) * 0.25
        router = init_ace_router(k_router, cfg)["cluster_router"]
        y_ids = jax.random.randint(k_y, (4, 16), 0, vocab_size, dtype=jnp.int32)

        nll, max_prob_norm_err = ace_exact_eval_nll(h, tok_emb, router, y_ids, cfg)
        self.assertEqual(nll.shape, (4, 16))
        self.assertTrue(bool(jnp.all(jnp.isfinite(nll))))
        self.assertLessEqual(float(max_prob_norm_err), 1e-6)

    def test_train_eval_exact_nll_parity(self) -> None:
        rng = np.random.default_rng(29)
        vocab_size = 2048
        d_model = 64
        head_size = 128
        n_clusters = 4
        batch_size = 4
        seq_len = 64
        micro_tokens = batch_size * seq_len

        raw_train = _sample_zipf_tokens(rng, vocab_size, 32768)
        # Shuffle token IDs before fitting to test bijection reordering.
        perm = rng.permutation(vocab_size)
        raw_train_shuffled = perm[raw_train]
        bio = fit_train_only_bijection(
            raw_train_shuffled,
            vocab_size=vocab_size,
            head_size=head_size,
            n_clusters=n_clusters,
            micro_tokens=micro_tokens,
            cap_multiplier=2.0,
            min_cap=64,
            align=16,
        )

        cfg = ACEHeadConfig(
            vocab_size=vocab_size,
            d_model=d_model,
            head_size=head_size,
            n_clusters=n_clusters,
            bounds=bio["bounds"],
            caps=bio["caps"],
            compute_dtype="float32",
        )

        key = jax.random.PRNGKey(29)
        k_h, k_emb, k_router = jax.random.split(key, 3)
        h = jax.random.normal(k_h, (batch_size, seq_len, d_model), dtype=jnp.float32) * 0.5
        tok_emb = jax.random.normal(k_emb, (vocab_size, d_model), dtype=jnp.float32) * 0.1
        router = init_ace_router(k_router, cfg)["cluster_router"]

        batch_raw = perm[_sample_zipf_tokens(rng, vocab_size, micro_tokens)]
        y_perm = jnp.asarray(bio["old_to_new"][batch_raw].reshape(batch_size, seq_len), dtype=jnp.int32)
        valid_mask = jnp.ones((batch_size, seq_len), dtype=jnp.bool_)

        train_loss, overflow = jax.jit(
            lambda h_, w_, r_, y_, m_: ace_static_cap_train_loss(
                h_, w_, r_, y_, m_, cfg, micro_tokens=micro_tokens
            )
        )(h, tok_emb, router, y_perm, valid_mask)
        eval_nll, max_err = jax.jit(
            lambda h_, w_, r_, y_: ace_exact_eval_nll(h_, w_, r_, y_, cfg)
        )(h, tok_emb, router, y_perm)

        self.assertTrue(bool(jnp.isfinite(train_loss)))
        self.assertEqual(float(overflow), 0.0)
        self.assertAlmostEqual(float(train_loss), float(jnp.mean(eval_nll)), places=5)
        self.assertLessEqual(float(max_err), 1e-6)

    def test_bijection_roundtrip_and_zero_leak(self) -> None:
        rng = np.random.default_rng(42)
        vocab_size = 1024
        d_model = 32
        head_size = 64
        n_clusters = 4
        batch_size = 2
        seq_len = 32
        micro_tokens = batch_size * seq_len

        raw_train = _sample_zipf_tokens(rng, vocab_size, 8192)
        bio = fit_train_only_bijection(
            raw_train,
            vocab_size=vocab_size,
            head_size=head_size,
            n_clusters=n_clusters,
            micro_tokens=micro_tokens,
            min_cap=32,
            align=16,
        )
        o2n = bio["old_to_new"]
        n2o = bio["new_to_old"]
        np.testing.assert_array_equal(o2n[n2o], np.arange(vocab_size, dtype=np.int64))
        np.testing.assert_array_equal(n2o[o2n], np.arange(vocab_size, dtype=np.int64))

        cfg = ACEHeadConfig(
            vocab_size=vocab_size,
            d_model=d_model,
            head_size=head_size,
            n_clusters=n_clusters,
            bounds=bio["bounds"],
            caps=(micro_tokens,) * n_clusters,
            compute_dtype="float32",
        )

        key = jax.random.PRNGKey(7)
        k_h, k_emb, k_router = jax.random.split(key, 3)
        h = jax.random.normal(k_h, (batch_size, seq_len, d_model), dtype=jnp.float32)
        tok_emb = jax.random.normal(k_emb, (vocab_size, d_model), dtype=jnp.float32) * 0.1
        router = init_ace_router(k_router, cfg)["cluster_router"]

        y_a = jnp.asarray(rng.integers(0, vocab_size, size=(batch_size, seq_len)), dtype=jnp.int32)
        valid_mask = jnp.asarray(
            np.tile(np.arange(seq_len) < (seq_len // 2), (batch_size, 1)), dtype=jnp.bool_
        )
        # Mutate every masked target ID to arbitrary values (including -100 padding sentinel).
        y_b = jnp.where(valid_mask, y_a, -100)
        y_c = jnp.where(valid_mask, y_a, vocab_size - 1)

        def loss_and_grads(y_arr: jax.Array):
            return jax.value_and_grad(
                lambda h_, w_, r_: ace_static_cap_train_loss(
                    h_, w_, r_, y_arr, valid_mask, cfg, micro_tokens=micro_tokens
                )[0],
                argnums=(0, 1, 2),
            )(h, tok_emb, router)

        loss_a, grads_a = loss_and_grads(y_a)
        loss_b, grads_b = loss_and_grads(y_b)
        loss_c, grads_c = loss_and_grads(y_c)

        self.assertEqual(float(jnp.abs(loss_a - loss_b)), 0.0)
        self.assertEqual(float(jnp.abs(loss_a - loss_c)), 0.0)
        for ga, gb, gc in zip(grads_a, grads_b, grads_c):
            self.assertEqual(float(jnp.max(jnp.abs(ga - gb))), 0.0)
            self.assertEqual(float(jnp.max(jnp.abs(ga - gc))), 0.0)

    def test_gradient_finiteness_and_flop_reduction(self) -> None:
        vocab_size = 16384
        d_model = 512
        head_size = 1024
        n_clusters = 4
        micro_tokens = 8192

        bounds = build_power_of_two_bounds(vocab_size, head_size, n_clusters)
        self.assertEqual(
            bounds, ((1024, 2048), (2048, 4096), (4096, 8192), (8192, 16384))
        )

        cfg = ACEHeadConfig(
            vocab_size=vocab_size,
            d_model=d_model,
            head_size=head_size,
            n_clusters=n_clusters,
            compute_dtype="bfloat16",
        )
        dense_flops = dense_lm_head_flops_per_token(vocab_size, d_model)
        ace_flops = ace_flops_per_token(cfg, micro_tokens)
        reduction = dense_flops / ace_flops
        self.assertGreater(reduction, 4.5)

        # Also test finite gradients in BF16 on a compact shape.
        small_cfg = ACEHeadConfig(
            vocab_size=2048,
            d_model=64,
            head_size=128,
            n_clusters=4,
            caps=(64, 64, 64, 64),
            compute_dtype="bfloat16",
        )
        key = jax.random.PRNGKey(99)
        k_h, k_emb, k_router, k_y = jax.random.split(key, 4)
        h = jax.random.normal(k_h, (2, 32, 64), dtype=jnp.bfloat16)
        tok_emb = jax.random.normal(k_emb, (2048, 64), dtype=jnp.bfloat16) * 0.1
        router = init_ace_router(k_router, small_cfg)["cluster_router"]
        y_ids = jax.random.randint(k_y, (2, 32), 0, 2048, dtype=jnp.int32)
        valid_mask = jnp.ones((2, 32), dtype=jnp.bool_)

        def loss_fn(h_, w_, r_):
            loss, _ = ace_static_cap_train_loss(
                h_, w_, r_, y_ids, valid_mask, small_cfg, micro_tokens=64
            )
            return loss

        loss, grads = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1, 2)))(
            h, tok_emb, router
        )
        self.assertTrue(bool(jnp.isfinite(loss)))
        for g in grads:
            self.assertTrue(bool(jnp.all(jnp.isfinite(g))))
            self.assertGreater(float(jnp.max(jnp.abs(g.astype(jnp.float32)))), 0.0)


if __name__ == "__main__":
    unittest.main()
