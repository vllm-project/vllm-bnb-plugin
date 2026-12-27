# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import Mock

import pytest
import torch
from bitsandbytes.functional import dequantize_4bit, quantize_4bit
from vllm.config.load import LoadConfig
from vllm.model_executor.layers.fused_moe import RoutedExperts

from vllm_bnb_plugin.bitsandbytes_loader import BitsAndBytesModelLoader


@pytest.fixture
def moe():
    model = Mock(spec=torch.nn.Module)
    model.named_modules.return_value = [("experts", Mock(spec=RoutedExperts))]
    loader = BitsAndBytesModelLoader(LoadConfig(load_format="bitsandbytes"))
    for i in range(2):
        loader.expert_params_mapping.extend(
            [
                ("experts.w13_", f"experts.{i}.gate_proj.", i, "w1"),
                ("experts.w2_", f"experts.{i}.down_proj.", i, "w2"),
                ("experts.w13_", f"experts.{i}.up_proj.", i, "w3"),
            ]
        )
    return model, loader


@pytest.mark.parametrize("w13_type", ["fp4", "nf4"])
@pytest.mark.parametrize("w2_type", ["fp4", "nf4"])
def test_fused_moe_dequantization(moe, w13_type: str, w2_type: str) -> None:
    model, loader = moe
    states = {}
    shards = {"experts.w13_weight": [], "experts.w2_weight": []}
    for i, (param, name, _, shard) in enumerate(loader.expert_params_mapping):
        shape = (8, 16) if shard == "w2" else (16, 8)
        # Distinct scales make the order of the interleaved w1/w3 shards observable.
        weight = torch.linspace(-1, 1, 128).reshape(shape) * (i + 1)
        packed, state = quantize_4bit(
            weight, blocksize=64, quant_type=w2_type if shard == "w2" else w13_type
        )
        states[name + "weight"] = state
        shards[param + "weight"].append((packed, state))

    fused = loader._fuse_moe_quant_states(model, states)

    for param, parts in shards.items():
        state = fused[param]
        assert state.quant_type == parts[0][1].quant_type
        torch.testing.assert_close(state.code, parts[0][1].code)
        expected = torch.cat([dequantize_4bit(p, s) for p, s in parts])
        actual = dequantize_4bit(torch.cat([p for p, _ in parts]), state)
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    "mixed_shard, param",
    [
        ("experts.0.up_proj.", "w13_weight"),
        ("experts.1.gate_proj.", "w13_weight"),
        ("experts.1.down_proj.", "w2_weight"),
    ],
)
def test_fused_moe_rejects_mixed_quant_types(moe, mixed_shard: str, param: str) -> None:
    model, loader = moe
    states = {}
    for _, name, _, _ in loader.expert_params_mapping:
        quant_type = "fp4" if name == mixed_shard else "nf4"
        _, states[name + "weight"] = quantize_4bit(
            torch.ones(8, 8), blocksize=64, quant_type=quant_type
        )

    with pytest.raises(ValueError, match=param):
        loader._fuse_moe_quant_states(model, states)


@pytest.mark.parametrize(
    "dtype, blocksize", [(torch.float16, 64), (torch.float32, 128)]
)
def test_fused_moe_rejects_incompatible_experts(moe, dtype, blocksize: int) -> None:
    model, loader = moe
    states = {}
    for _, name, expert_id, _ in loader.expert_params_mapping:
        weight = torch.ones(8, 16, dtype=dtype if expert_id else torch.float32)
        _, states[name + "weight"] = quantize_4bit(
            weight, blocksize=blocksize if expert_id else 64, quant_type="nf4"
        )

    with pytest.raises(ValueError, match="blocksize and dtype"):
        loader._fuse_moe_quant_states(model, states)
