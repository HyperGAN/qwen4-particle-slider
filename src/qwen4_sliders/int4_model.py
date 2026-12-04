"""GPU-resident packed weights for the native Qwen4 text tower."""

import torch
from torch import nn
import triton
import triton.language as tl
from transformers import Qwen4MoeForConditionalGeneration

from .quantize import GROUP_SIZE, packed_shape


@triton.jit
def _unpack(weight, scale, rows, output, count, row_size: tl.constexpr,
            group_size: tl.constexpr, block: tl.constexpr):
    offset = tl.program_id(0) * block + tl.arange(0, block)
    valid = offset < count
    row = tl.load(rows + offset // row_size, valid, other=0).to(tl.int64)
    position = row * row_size + offset % row_size
    packed = tl.load(weight + position // 2, valid, other=0).to(tl.int32)
    code = ((packed >> ((position % 2) * 4)) & 15) - 8
    factor = tl.load(scale + position // group_size, valid, other=0).to(tl.float32)
    tl.store(output + offset, code.to(tl.float32) * factor, valid)


class Int4Weight(nn.Module):
    def __init__(self, original):
        super().__init__()
        weights, scales = packed_shape(original.shape)
        self.weight = nn.Parameter(torch.empty(weights, dtype=torch.uint8, device=original.device),
                                   requires_grad=False)
        self.scale = nn.Parameter(torch.empty(scales, dtype=torch.bfloat16, device=original.device),
                                  requires_grad=False)
        self.width = original.shape[-1]

    def forward(self, indices):
        # Each index selects one n-gram row or the complete matrix for one routed expert.
        row_shape = (*self.weight.shape[1:-1], self.weight.shape[-1] * 2)
        unpacked = self.scale.new_empty((*indices.shape, *row_shape))
        count = unpacked.numel()
        if count:
            _unpack[(triton.cdiv(count, 1024),)](
                self.weight, self.scale, indices.contiguous(), unpacked, count,
                self.weight[0].numel() * 2, GROUP_SIZE, 1024,
            )
        return unpacked[..., :self.width]


class _FrozenGroupedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, indices, offsets, packed_weight):
        ctx.packed_weight = packed_weight
        ctx.save_for_backward(indices, offsets)
        return nn.functional.grouped_mm(inputs, packed_weight(indices).transpose(1, 2), offs=offsets)

    @staticmethod
    def backward(ctx, gradient):
        # Recreate the selected matrices on CUDA. The graph only holds routing and packed weights.
        indices, offsets = ctx.saved_tensors
        weight = ctx.packed_weight(indices)
        inputs_grad = nn.functional.grouped_mm(gradient.contiguous(), weight, offs=offsets)
        return inputs_grad, None, None, None


class Int4Experts(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.gate_up_proj = Int4Weight(original.gate_up_proj)
        self.down_proj = Int4Weight(original.down_proj)
        self.act_fn = original.act_fn

    def forward(self, hidden, selected_experts, routing_weights):
        # Group tokens by expert and unpack only those matrices used by this call.
        top_k = selected_experts.shape[-1]
        sorted_experts, order = selected_experts.flatten().sort(stable=True)
        active, counts = torch.unique_consecutive(sorted_experts, return_counts=True)
        offsets = counts.cumsum(0, dtype=torch.int32)
        grouped = hidden.index_select(0, order // top_k)
        gate, up = _FrozenGroupedLinear.apply(grouped, active, offsets, self.gate_up_proj).chunk(2, dim=-1)
        output = _FrozenGroupedLinear.apply(self.act_fn(gate) * up, active, offsets, self.down_proj)
        original_order = torch.empty_like(output).index_copy_(0, order, output)
        return (original_order.reshape(*selected_experts.shape, -1) * routing_weights[..., None]).sum(dim=1)


class Qwen4Int4ForConditionalGeneration(Qwen4MoeForConditionalGeneration):
    _no_placement_params = []

    def __init__(self, config):
        super().__init__(config)
        for layer in self.model.language_model.layers:
            layer.mlp.experts = Int4Experts(layer.mlp.experts)
            if layer.ple is not None:
                embeddings = layer.ple.ple_embedding
                embeddings.ngram_embedding = Int4Weight(embeddings.ngram_embedding.weight)
