# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.config.load import LoadConfig
from vllm.model_executor import parameter as parameter_module
from vllm.model_executor.layers import linear as linear_module
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)

from vllm_bnb_plugin import bitsandbytes_loader as bnb_loader_module
from vllm_bnb_plugin.bitsandbytes import (
    BitsAndBytes4bitParameter,
    BitsAndBytes8bitParameter,
    BitsAndBytesConfig,
)
from vllm_bnb_plugin.bitsandbytes_loader import BitsAndBytesModelLoader


@pytest.fixture(autouse=True)
def _mock_single_rank_tp(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parameter_module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        parameter_module, "get_tensor_model_parallel_world_size", lambda: 1
    )


def _assert_uses_weight_loader_v2(weight, layer) -> None:
    assert weight.weight_loader.__self__ is layer
    assert weight.weight_loader.__func__ is layer.weight_loader_v2.__func__


def test_bitsandbytes_4bit_row_parallel_uses_weight_loader_v2() -> None:
    layer = RowParallelLinear(
        input_size=4,
        output_size=8,
        bias=False,
        params_dtype=torch.float16,
        quant_config=BitsAndBytesConfig(),
        disable_tp=True,
    )

    assert isinstance(layer.weight, BitsAndBytes4bitParameter)
    _assert_uses_weight_loader_v2(layer.weight, layer)

    loaded_weight = torch.arange(16, dtype=torch.uint8).reshape(16, 1)
    layer.weight.weight_loader(layer.weight, loaded_weight)

    assert torch.equal(layer.weight.data, loaded_weight)


def test_bitsandbytes_4bit_merged_column_loading_v2() -> None:
    layer = MergedColumnParallelLinear(
        input_size=4,
        output_sizes=[4, 4],
        bias=False,
        params_dtype=torch.float16,
        quant_config=BitsAndBytesConfig(),
        disable_tp=True,
    )

    assert isinstance(layer.weight, BitsAndBytes4bitParameter)
    _assert_uses_weight_loader_v2(layer.weight, layer)

    shard_0 = torch.arange(8, dtype=torch.uint8).reshape(8, 1)
    shard_1 = torch.arange(8, 16, dtype=torch.uint8).reshape(8, 1)

    layer.weight.weight_loader(layer.weight, shard_0, 0)
    layer.weight.weight_loader(layer.weight, shard_1, 1)

    expected = torch.cat([shard_0, shard_1], dim=0)
    assert torch.equal(layer.weight.data, expected)


def test_bitsandbytes_4bit_qkv_loading_v2() -> None:
    layer = QKVParallelLinear(
        hidden_size=8,
        head_size=2,
        total_num_heads=2,
        total_num_kv_heads=1,
        bias=False,
        params_dtype=torch.float16,
        quant_config=BitsAndBytesConfig(),
        disable_tp=True,
    )

    assert isinstance(layer.weight, BitsAndBytes4bitParameter)
    _assert_uses_weight_loader_v2(layer.weight, layer)

    q = torch.arange(16, dtype=torch.uint8).reshape(16, 1)
    k = torch.arange(16, 24, dtype=torch.uint8).reshape(8, 1)
    v = torch.arange(24, 32, dtype=torch.uint8).reshape(8, 1)

    layer.weight.weight_loader(layer.weight, q, "q")
    layer.weight.weight_loader(layer.weight, k, "k")
    layer.weight.weight_loader(layer.weight, v, "v")

    expected = torch.cat([q, k, v], dim=0)
    assert torch.equal(layer.weight.data, expected)


def test_bitsandbytes_8bit_merged_column_loading_v2() -> None:
    layer = MergedColumnParallelLinear(
        input_size=4,
        output_sizes=[4, 4],
        bias=False,
        params_dtype=torch.float16,
        quant_config=BitsAndBytesConfig(load_in_8bit=True, load_in_4bit=False),
        disable_tp=True,
    )

    assert isinstance(layer.weight, BitsAndBytes8bitParameter)
    _assert_uses_weight_loader_v2(layer.weight, layer)

    shard_0 = torch.arange(16, dtype=torch.int8).reshape(4, 4)
    shard_1 = torch.arange(16, 32, dtype=torch.int8).reshape(4, 4)

    layer.weight.weight_loader(layer.weight, shard_0, 0)
    layer.weight.weight_loader(layer.weight, shard_1, 1)

    expected = torch.cat([shard_0, shard_1], dim=0)
    assert torch.equal(layer.weight.data, expected)


def _mock_tp(monkeypatch: pytest.MonkeyPatch, tp_size: int, tp_rank: int) -> None:
    for mod in (linear_module, parameter_module, bnb_loader_module):
        monkeypatch.setattr(
            mod, "get_tensor_model_parallel_world_size", lambda: tp_size
        )
        monkeypatch.setattr(mod, "get_tensor_model_parallel_rank", lambda: tp_rank)


def _fake_quantize_4bit(
    tensor: torch.Tensor,
    compress_statistics: bool = True,
    quant_type: str = "nf4",
) -> tuple[torch.Tensor, SimpleNamespace]:
    del compress_statistics, quant_type
    flat = tensor.detach().cpu().to(torch.int64).reshape(-1)
    packed = ((flat[0::2] & 0x0F) | ((flat[1::2] & 0x0F) << 4)).to(torch.uint8)
    quant_state = SimpleNamespace(shape=tuple(tensor.shape), nested=False)
    return packed.reshape(-1, 1).to(tensor.device), quant_state


class _TinyQKVModel(nn.Module):
    packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}

    def __init__(
        self,
        hidden_size: int,
        head_size: int,
        total_num_heads: int,
        total_num_kv_heads: int,
    ) -> None:
        super().__init__()
        self.attn = nn.Module()
        self.attn.qkv_proj = QKVParallelLinear(
            hidden_size=hidden_size,
            head_size=head_size,
            total_num_heads=total_num_heads,
            total_num_kv_heads=total_num_kv_heads,
            bias=False,
            params_dtype=torch.float16,
            quant_config=BitsAndBytesConfig(),
            prefix="attn.qkv_proj",
        )

    def load_weights(self, weights) -> set[str]:
        shard_map = {
            "attn.q_proj.weight": "q",
            "attn.k_proj.weight": "k",
            "attn.v_proj.weight": "v",
        }
        param = self.attn.qkv_proj.weight
        for name, weight in weights:
            param.weight_loader(param, weight, shard_map[name])
        return {"attn.qkv_proj.weight"}


@pytest.mark.parametrize(
    ("tp_size", "total_num_heads", "total_num_kv_heads"),
    [(2, 2, 1), (4, 4, 2)],
)
def test_bitsandbytes_inflight_qkv_kv_head_replication(
    monkeypatch: pytest.MonkeyPatch,
    tp_size: int,
    total_num_heads: int,
    total_num_kv_heads: int,
) -> None:
    import bitsandbytes.functional as bnb_functional

    monkeypatch.setattr(bnb_functional, "quantize_4bit", _fake_quantize_4bit)

    hidden_size = 64
    head_size = 32
    q_full = (
        torch.arange(total_num_heads, dtype=torch.float16)
        .repeat_interleave(head_size)
        .unsqueeze(1)
        .expand(-1, hidden_size)
        .contiguous()
    )
    k_full = (
        (torch.arange(total_num_kv_heads, dtype=torch.float16) + 4)
        .repeat_interleave(head_size)
        .unsqueeze(1)
        .expand(-1, hidden_size)
        .contiguous()
    )
    v_full = (
        (torch.arange(total_num_kv_heads, dtype=torch.float16) + 8)
        .repeat_interleave(head_size)
        .unsqueeze(1)
        .expand(-1, hidden_size)
        .contiguous()
    )

    raw_weights = [
        ("attn.q_proj.weight", "attn.q_proj.weight", q_full),
        ("attn.k_proj.weight", "attn.k_proj.weight", k_full),
        ("attn.v_proj.weight", "attn.v_proj.weight", v_full),
    ]

    replicas = tp_size // total_num_kv_heads
    q_shard_rows = (total_num_heads // tp_size) * head_size
    kv_shard_rows = head_size
    q_bytes = q_shard_rows * hidden_size // 2
    kv_bytes = kv_shard_rows * hidden_size // 2

    loaded_per_rank: list[torch.Tensor] = []
    for tp_rank in range(tp_size):
        _mock_tp(monkeypatch, tp_size, tp_rank)
        model = _TinyQKVModel(
            hidden_size=hidden_size,
            head_size=head_size,
            total_num_heads=total_num_heads,
            total_num_kv_heads=total_num_kv_heads,
        )
        loader = BitsAndBytesModelLoader(LoadConfig())
        loader._initialize_loader_state(model, None)
        monkeypatch.setattr(
            loader,
            "_hf_weight_iter",
            lambda _files, _use_st, w=raw_weights: iter(w),
        )

        quant_state_dict: dict = {}
        qweight_iter = loader._unquantized_generator([], True, quant_state_dict)
        model.load_weights(qweight_iter)
        stacked = loader._stack_quantization_states(model, quant_state_dict)
        loader._bind_quant_states_to_params(model, stacked)

        weight = model.attn.qkv_proj.weight
        assert weight.bnb_shard_offsets.tolist() == [
            0,
            q_bytes,
            q_bytes + kv_bytes,
            q_bytes + 2 * kv_bytes,
        ]

        q_expected, _ = _fake_quantize_4bit(
            q_full[tp_rank * q_shard_rows : (tp_rank + 1) * q_shard_rows]
        )
        kv_rank = tp_rank // replicas
        k_expected, _ = _fake_quantize_4bit(
            k_full[kv_rank * kv_shard_rows : (kv_rank + 1) * kv_shard_rows]
        )
        v_expected, _ = _fake_quantize_4bit(
            v_full[kv_rank * kv_shard_rows : (kv_rank + 1) * kv_shard_rows]
        )
        expected = torch.cat([q_expected, k_expected, v_expected], dim=0).to(
            weight.device
        )
        assert torch.equal(weight.data, expected)
        loaded_per_rank.append(weight.data.cpu())

    for group_idx in range(total_num_kv_heads):
        first = loaded_per_rank[group_idx * replicas][q_bytes:]
        for offset in range(1, replicas):
            other = loaded_per_rank[group_idx * replicas + offset][q_bytes:]
            assert torch.equal(first, other)


def test_bitsandbytes_inflight_fused_qkv_kv_head_replication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import bitsandbytes.functional as bnb_functional

    monkeypatch.setattr(bnb_functional, "quantize_4bit", _fake_quantize_4bit)

    tp_size = 4
    total_num_heads = 4
    total_num_kv_heads = 2
    replicas = tp_size // total_num_kv_heads
    hidden_size = 64
    head_size = 16

    q_full = (
        torch.arange(total_num_heads, dtype=torch.float16)
        .repeat_interleave(head_size)
        .unsqueeze(1)
        .expand(-1, hidden_size)
        .contiguous()
    )
    k_full = (
        (torch.arange(total_num_kv_heads, dtype=torch.float16) + 4)
        .repeat_interleave(head_size)
        .unsqueeze(1)
        .expand(-1, hidden_size)
        .contiguous()
    )
    v_full = (
        (torch.arange(total_num_kv_heads, dtype=torch.float16) + 8)
        .repeat_interleave(head_size)
        .unsqueeze(1)
        .expand(-1, hidden_size)
        .contiguous()
    )
    fused_qkv = torch.cat([q_full, k_full, v_full], dim=0)

    for tp_rank in range(tp_size):
        _mock_tp(monkeypatch, tp_size, tp_rank)
        model = _TinyQKVModel(
            hidden_size=hidden_size,
            head_size=head_size,
            total_num_heads=total_num_heads,
            total_num_kv_heads=total_num_kv_heads,
        )
        loader = BitsAndBytesModelLoader(LoadConfig())
        loader._initialize_loader_state(model, None)
        monkeypatch.setattr(
            loader,
            "_hf_weight_iter",
            lambda _files, _use_st: iter(
                [("attn.qkv_proj.weight", "attn.qkv_proj.weight", fused_qkv)]
            ),
        )

        quant_state_dict: dict = {}
        ((_, packed),) = list(loader._unquantized_generator([], True, quant_state_dict))

        kv_rank = tp_rank // replicas
        expected_unquant = torch.cat(
            [
                q_full[tp_rank * head_size : (tp_rank + 1) * head_size],
                k_full[kv_rank * head_size : (kv_rank + 1) * head_size],
                v_full[kv_rank * head_size : (kv_rank + 1) * head_size],
            ],
            dim=0,
        )
        expected_packed, _ = _fake_quantize_4bit(expected_unquant)
        assert quant_state_dict["attn.qkv_proj.weight"].shape == expected_unquant.shape
        assert torch.equal(packed.cpu(), expected_packed.cpu())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_bitsandbytes_inflight_qkv_kv_head_replication_cuda_nf4(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from bitsandbytes.functional import dequantize_4bit

    tp_size = 2
    total_num_heads = 2
    total_num_kv_heads = 1
    hidden_size = 64
    head_size = 32

    gen = torch.Generator().manual_seed(0)
    q_full = torch.randn(
        total_num_heads * head_size, hidden_size, generator=gen, dtype=torch.float16
    )
    k_full = torch.randn(
        total_num_kv_heads * head_size, hidden_size, generator=gen, dtype=torch.float16
    )
    v_full = torch.randn(
        total_num_kv_heads * head_size, hidden_size, generator=gen, dtype=torch.float16
    )
    raw_weights = [
        ("attn.q_proj.weight", "attn.q_proj.weight", q_full),
        ("attn.k_proj.weight", "attn.k_proj.weight", k_full),
        ("attn.v_proj.weight", "attn.v_proj.weight", v_full),
    ]

    for tp_rank in range(tp_size):
        _mock_tp(monkeypatch, tp_size, tp_rank)
        model = _TinyQKVModel(
            hidden_size=hidden_size,
            head_size=head_size,
            total_num_heads=total_num_heads,
            total_num_kv_heads=total_num_kv_heads,
        ).cuda()
        loader = BitsAndBytesModelLoader(LoadConfig())
        loader._initialize_loader_state(model, None)
        monkeypatch.setattr(
            loader,
            "_hf_weight_iter",
            lambda _files, _use_st, w=raw_weights: iter(w),
        )

        quant_state_dict: dict = {}
        qweight_iter = loader._unquantized_generator([], True, quant_state_dict)
        model.load_weights(qweight_iter)
        stacked = loader._stack_quantization_states(model, quant_state_dict)
        loader._bind_quant_states_to_params(model, stacked)

        weight = model.attn.qkv_proj.weight
        offsets = weight.bnb_shard_offsets
        states = weight.bnb_quant_state
        expected_slices = [
            q_full[tp_rank * head_size : (tp_rank + 1) * head_size],
            k_full,
            v_full,
        ]
        for idx, expected in enumerate(expected_slices):
            deq = dequantize_4bit(
                weight.data[offsets[idx] : offsets[idx + 1]], states[idx]
            ).cpu()
            rel_err = (deq.float() - expected.float()).abs().mean() / (
                expected.float().abs().mean()
            )
            assert rel_err < 0.15
