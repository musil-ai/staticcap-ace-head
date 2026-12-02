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

"""Public API for StaticCap-ACE-Head."""

from .ace_head import (
    ACEHeadConfig,
    ace_exact_eval_nll,
    ace_flops_per_token,
    ace_static_cap_train_loss,
    build_power_of_two_bounds,
    dense_lm_head_flops_per_token,
    fit_train_only_bijection,
    init_ace_router,
)

__all__ = [
    "ACEHeadConfig",
    "ace_exact_eval_nll",
    "ace_flops_per_token",
    "ace_static_cap_train_loss",
    "build_power_of_two_bounds",
    "dense_lm_head_flops_per_token",
    "fit_train_only_bijection",
    "init_ace_router",
]

__version__ = "0.1.0"
