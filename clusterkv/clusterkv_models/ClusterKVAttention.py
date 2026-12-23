import math
from typing import List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn

from transformers.models.llama.configuration_llama import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

from clusterkv.clusterkv_utils import ClusterKVController, build_cluster, append_kv, prefill_forward, decode_sparse_attn, update_sel_indices
from clusterkv.clusterkv_utils import yui_ext
import clusterkv.utils
import flashinfer

class ClusterKVAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: LlamaConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.pretraining_tp = config.pretraining_tp
        self.max_position_embeddings = config.max_position_embeddings

        if (self.head_dim * self.num_heads) != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
                f" and `num_heads`: {self.num_heads})."
            )
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        self._init_rope()

    def _init_rope(self):
        # rope_theta is default to 1e4, as set in RoPE kernel API.
        self.hf_rope = None  # YUI-KV: Llama-3.1's llama3 RoPE, which the kernel lacks (FlashInfer's fused kernel)
        if self.config.rope_scaling is None:
            self.rotary_emb = LlamaRotaryEmbedding(self.head_dim, max_position_embeddings=self.max_position_embeddings)
            self.rope_scale = 1.0
        else:
            scaling_type = self.config.rope_scaling.get("type", self.config.rope_scaling.get("rope_type"))
            if scaling_type == "linear":
                # support for Longchat-v1.5.
                self.rope_scale = self.config.rope_scaling["factor"]
            elif scaling_type == "llama3":
                self.hf_rope = LlamaRotaryEmbedding(config=self.config)
                self.rope_scale = 1.0
            else:
                raise ValueError(f"Unknown RoPE scaling type {scaling_type}")

    def _shape(self, tensor: torch.Tensor, seq_len: int, bsz: int):
        return tensor.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        controller: Optional[ClusterKVController] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        bsz, q_len, _ = hidden_states.size()

        controllers = controller if isinstance(controller, (list, tuple)) else [controller]
        assert bsz == len(controllers), "ClusterKVAttention needs one controller per sequence of the batch."
        assert hasattr(self, 'layer_idx'), "ClusterKVAttention requires layer_idx to inference."

        if self.pretraining_tp > 1:
            assert False and "should not happen"
        else:
            torch.cuda.nvtx.range_push("qkv_proj")
            query_states = self.q_proj(hidden_states)
            key_states = self.k_proj(hidden_states)
            value_states = self.v_proj(hidden_states)
            torch.cuda.nvtx.range_pop()
        
        # Not transposed for Append kv cache NHD layout
        if bsz == 1:
            attn_output = self._attend(query_states.view(q_len, self.num_heads, self.head_dim),
                                       key_states.view(q_len, self.num_key_value_heads, self.head_dim),
                                       value_states.view(q_len, self.num_key_value_heads, self.head_dim),
                                       controllers[0], q_len)
        elif q_len == 1 and self.layer_idx >= 2 and controllers[0].merge:
            attn_output = self._attend_merged_batch(query_states, key_states, value_states, controllers)
        else:  # YUI-KV: batched projections, attention of every sequence with its own controller
            attn_output = torch.stack([
                self._attend(query_states[b].reshape(q_len, self.num_heads, self.head_dim),
                             key_states[b].reshape(q_len, self.num_key_value_heads, self.head_dim).contiguous(),
                             value_states[b].reshape(q_len, self.num_key_value_heads, self.head_dim).contiguous(),
                             controllers[b], q_len)
                for b in range(bsz)])
        return self._output(attn_output, bsz, q_len, output_attentions, past_key_value)

    def _attend(self, query_states, key_states, value_states, controller, q_len):
        """Attention of one sequence: NHD q, k, v of its q_len new tokens -> [q_len, num_heads, head_dim]."""
        torch.cuda.nvtx.range_push("RoPE")
        # -q_len as kv_seqlen has been increased in prepare_metadata
        if self.hf_rope is not None:
            yui_ext.llama3_rope_(self.config.rope_scaling, self.config.rope_theta, query_states, key_states,
                                 controller.kv_seqlen - q_len, controller.rope_cache)
        else:
            clusterkv.utils.apply_rope_in_place(
                query_states, key_states, controller.kv_seqlen - q_len, 
                rope_scale=self.config.rope_scaling, 
                rope_theta=self.config.rope_theta, 
            )
        torch.cuda.nvtx.range_pop()

        if self.layer_idx >= 2 and controller.merge:
            return self._attend_merged(query_states, key_states, value_states, controller, q_len)

        if self.layer_idx >= 2 and not controller.full:
            if q_len > 1:
                # build clusters during prefill
                assert q_len > controller.sink
                if controller.overlap_build:
                    # YUI-KV: the side stream reads k / v written on this stream (upstream did not order them),
                    # and the allocator must not reuse them before the build has read them
                    controller.build_cluster_stream.wait_stream(torch.cuda.current_stream())
                    key_states.record_stream(controller.build_cluster_stream)
                    value_states.record_stream(controller.build_cluster_stream)
                    with torch.cuda.stream(controller.build_cluster_stream):
                        build_cluster(
                            controller, self.layer_idx, key_states[controller.sink:], 0,
                            controller.nlist, controller.build_cluster_stream,
                            values=value_states[controller.sink:] if controller.replace else None,
                            generator=controller.generator,
                        )
                        controller.build_cluster_events[self.layer_idx].record(controller.build_cluster_stream)
                else:
                    build_cluster(
                        controller, self.layer_idx, key_states[controller.sink:], 0,
                        controller.nlist, torch.cuda.default_stream(),
                        values=value_states[controller.sink:] if controller.replace else None,
                        generator=controller.generator,
                    )

        torch.cuda.nvtx.range_push("append_kv")
        append_kv(
            key_states,
            value_states,
            controller,
            self.layer_idx,
        )
        torch.cuda.nvtx.range_pop()

        if self.layer_idx >= 2 and not controller.full:
            if q_len == 1 and controller.generated_len % controller.window == 0:
                # appending clustering during decoding
                append_key_for_cluster = controller.get_app_k_clustering(self.layer_idx)
                append_value_for_cluster = None
                if controller.replace:  # YUI-KV: mean values of the new clusters
                    append_value_for_cluster = controller.kv_cache[self.layer_idx][
                        controller.kv_seqlen-controller.window: controller.kv_seqlen, 1, 0, ...]
                build_cluster(
                    controller, self.layer_idx, append_key_for_cluster, 
                    controller.kv_seqlen - controller.sink - controller.window,
                    controller.window_nlist, torch.cuda.default_stream(),
                    values=append_value_for_cluster, generator=controller.generator,
                )
                if self.layer_idx >= 2 and controller.offload:
                    controller.offload_window_kv(self.layer_idx)

        # Prefill/Decode kernels is different
        if q_len > 1:
            torch.cuda.nvtx.range_push("prefill_attn")
            if controller.offload:
                attn_output = prefill_forward(
                    query_states,
                    controller,
                    self.layer_idx,
                    key_states=key_states,
                    value_states=value_states
                )
            else:
                attn_output = prefill_forward(
                    query_states,
                    controller,
                    self.layer_idx,
                )
            torch.cuda.nvtx.range_pop()
            if self.layer_idx >= 2 and controller.offload:
                controller.offload_prefill_kv(self.layer_idx, key_states, value_states)
        else:
            # Skipping layers is controled by PAGE_BUDGET, which is set in LlamaModel.
            if not controller.need_estimate():
                torch.cuda.nvtx.range_push("full_attn")
                attn_output = decode_sparse_attn(
                    query_states,
                    controller,
                    self.layer_idx,
                    None
                )
                torch.cuda.nvtx.range_pop()
            else:
                # sel = True
                # if sel:
                torch.cuda.nvtx.range_push("indexing")
                if not controller.build_cluster_finish[self.layer_idx]:
                    controller.build_cluster_events[self.layer_idx].wait(controller.build_cluster_stream)
                    controller.build_cluster_finish[self.layer_idx] = True
                update_sel_indices(
                    query_states,
                    controller,
                    self.layer_idx,
                )
                torch.cuda.nvtx.range_pop()
                torch.cuda.nvtx.range_push("approx_attn")
                attn_output = decode_sparse_attn(
                    query_states,
                    controller,
                    self.layer_idx,
                    controller.sel_token_indices
                )
                torch.cuda.nvtx.range_pop()

        return attn_output

    def _attend_merged(self, query_states, key_states, value_states, controller, q_len):
        """YUI-KV merge (layers >= 2): the prefill attends to the full prompt, then the layer keeps only
        [sink | one slot per cluster | window]; decode steps attend to those slots and the generated tokens."""
        merged = controller.merged
        if q_len > 1:
            attn_output = flashinfer.single_prefill_with_kv_cache(
                query_states, key_states, value_states, causal=True, use_fp16_qk_reduction=False)
            sink, window = controller.sink, merged.window
            assert q_len > sink + window + controller.nlist, "merge needs a prompt longer than its slots"
            build_cluster(controller, self.layer_idx, key_states[sink:q_len - window], 0, controller.nlist,
                          torch.cuda.default_stream(), values=value_states[sink:q_len - window],
                          generator=controller.generator)
            merged.compact(self.layer_idx, key_states, value_states, controller.stats[self.layer_idx],
                           controller.merge_slot)
            # the index is only needed to build the slots
            controller.centroids[self.layer_idx] = None
            controller.cluster_size[self.layer_idx] = None
            controller.cluster_size_ps[self.layer_idx] = None
            controller.cluster_key_indices[self.layer_idx] = None
            controller.stats[self.layer_idx] = None
            return attn_output
        position = merged.prefix_len + controller.generated_len - 1
        slots = slice(controller.merge_slot, controller.merge_slot + 1)
        merged.append(self.layer_idx, position, key_states, value_states, slots)
        return merged.attend(self.layer_idx, query_states, position + 1, slots)  # [1, H, D]

    def _attend_merged_batch(self, query_states, key_states, value_states, controllers):
        """YUI-KV merge, one decode step of a batch (layers >= 2): every sequence at the same position, their compact
        caches in one MergedCache -> [bsz, 1, num_heads, head_dim]."""
        bsz = len(controllers)
        merged = controllers[0].merged
        starts = {c.kv_seqlen - 1 for c in controllers}
        assert len(starts) == 1 and all(c.merged is merged and c.merge_slot == b for b, c in enumerate(controllers))
        start = starts.pop()
        q = query_states.view(bsz, self.num_heads, self.head_dim)
        k = key_states.view(bsz, self.num_key_value_heads, self.head_dim)
        v = value_states.view(bsz, self.num_key_value_heads, self.head_dim)
        if self.hf_rope is not None:
            yui_ext.llama3_rope_(self.config.rope_scaling, self.config.rope_theta, q, k, start,
                                 controllers[0].rope_cache, same_position=True)
        else:
            for b in range(bsz):
                clusterkv.utils.apply_rope_in_place(q[b : b + 1], k[b : b + 1], start,
                                                    rope_scale=self.config.rope_scaling,
                                                    rope_theta=self.config.rope_theta)
        position = merged.prefix_len + controllers[0].generated_len - 1
        merged.append(self.layer_idx, position, k, v, slice(0, bsz))
        return merged.attend(self.layer_idx, q, position + 1, slice(0, bsz))[:, None]

    def _output(self, attn_output, bsz, q_len, output_attentions, past_key_value):
        if bsz == 1:
            attn_output = attn_output.unsqueeze(0) # unsqueeze the batch dimension
        # FlashInfer output is naturally NHD
        # Note that we manully control NHD. Should be more general
        if attn_output.size() != (bsz, q_len, self.num_heads, self.head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(bsz, q_len, self.num_heads, self.head_dim)}, but is"
                f" {attn_output.size()}"
            )
        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)

        torch.cuda.nvtx.range_push("o_proj")
        if self.pretraining_tp > 1:
            attn_output = attn_output.split(self.hidden_size // self.pretraining_tp, dim=2)
            o_proj_slices = self.o_proj.weight.split(self.hidden_size // self.pretraining_tp, dim=1)
            attn_output = sum([F.linear(attn_output[i], o_proj_slices[i]) for i in range(self.pretraining_tp)])
        else:
            attn_output = self.o_proj(attn_output)
        torch.cuda.nvtx.range_pop()

        attn_weights = None

        return attn_output, attn_weights, past_key_value