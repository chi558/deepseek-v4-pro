"""Real v2 FusedMoE/TP/CUDA-graph checks, on an isolated small test layer."""
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import chi_routed_w4a8 as quant_module
from chi_routed_w4a8 import RoutedW4A8MoEMethod
from routed_w4a8_kernels import sum_experts
from vllm.config import VllmConfig, ModelConfig, ParallelConfig, set_current_vllm_config
from vllm.distributed import (
    init_distributed_environment, initialize_model_parallel,
    destroy_model_parallel, destroy_distributed_environment,
    tensor_model_parallel_all_reduce, set_custom_all_reduce,
)
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.fused_moe import FusedMoE

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('/workspace/chi/v4-pro-eval/model-cache/DeepSeek-V4-Pro')
SPEC = json.loads((ROOT / 'model/config.json').read_text())['chi_routed_ffn_quant']


def cpu_fake_quant(x):
    """Independent IEEE FP32 division/RNE, with the actual BF16 boundaries."""
    b = x.float().cpu().numpy().reshape(x.shape[0], -1, 128)
    peak = np.max(np.abs(b), axis=-1, keepdims=True)
    scale = np.where(peak == 0, np.float32(1),
                     np.maximum(peak / np.float32(127), np.finfo(np.float32).tiny))
    q = np.clip(np.rint(b / scale), -127, 127)
    return torch.from_numpy((q * scale).reshape(x.shape)).to(device=x.device, dtype=x.dtype)


def main():
    world = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    torch.cuda.set_device(local_rank)
    torch.set_num_threads(1)
    torch.manual_seed(731 + rank)
    model = ModelConfig(model=str(SOURCE), trust_remote_code=True, max_model_len=1024, seed=42)
    model.hf_config.chi_routed_ffn_quant = SPEC
    cfg = VllmConfig(model_config=model, parallel_config=ParallelConfig(
        tensor_parallel_size=world, pipeline_parallel_size=1, disable_custom_all_reduce=True))
    with set_current_vllm_config(cfg):
        set_custom_all_reduce(False)
        init_distributed_environment(world_size=world, rank=rank,
            distributed_init_method='env://' if world > 1 else 'tcp://127.0.0.1:29693',
            local_rank=local_rank)
        initialize_model_parallel(world, 1)
        with torch.device('cuda'):
            layer = FusedMoE(num_experts=3, top_k=2, hidden_size=7168,
                intermediate_size=384 * world, params_dtype=torch.bfloat16,
                quant_config=cfg.quant_config, prefix='model.layers.0.ffn.experts',
                shared_experts=torch.nn.Identity(), swiglu_limit=10.0)
        assert isinstance(layer.quant_method, RoutedW4A8MoEMethod)
        for e in range(3):
            for name, n, k, gn, gk in [
                ('w1', 384 * world, 7168, 64, 128),
                ('w3', 384 * world, 7168, 64, 128),
                ('w2', 7168, 384 * world, 128, 64),
            ]:
                key = 'w2' if name == 'w2' else 'w13'
                values = [('weight', torch.zeros(n, k // 2, dtype=torch.uint8)),
                          ('weight_scale', torch.full((n // gn, k // gk), .004))]
                for suffix, value in values:
                    param = getattr(layer, key + '_' + suffix)
                    param.weight_loader(param, value, key + '_' + suffix,
                        shard_id=name, expert_id=e, return_success=True)
        layer.quant_method.process_weights_after_loading(layer)
        layer.maybe_init_modular_kernel()
        generator = torch.Generator(device='cpu').manual_seed(731)
        x = torch.randn(7, 7168, generator=generator, dtype=torch.bfloat16).cuda()
        logits = torch.randn(7, 3, generator=generator).cuda()

        def run():
            with set_forward_context(None, cfg, num_tokens=7):
                return layer(hidden_states=x, router_logits=logits)

        assert torch.equal(run(), x * world), 'Shared output was incorrectly fake-quantized'
        # Different local rank weights make the TP-local quantization contract observable.
        for param in (layer.w13_weight, layer.w2_weight):
            lo = torch.randint(0, 15, param.shape, device='cuda', dtype=torch.uint8)
            hi = torch.randint(0, 15, param.shape, device='cuda', dtype=torch.uint8)
            # Generate the signed INT4 set [-7,7], excluding nibble 8 (-8).
            lo = torch.where(lo >= 8, lo + 1, lo)
            hi = torch.where(hi >= 8, hi + 1, hi)
            param.data.copy_(lo | (hi << 4))

        seen = []

        def independent_fq(down):
            assert down.shape == (14, 7168) and down.dtype == torch.bfloat16
            seen.append(down.detach().clone())
            return cpu_fake_quant(down)

        with set_forward_context(None, cfg, num_tokens=7):
            rw, ids = layer.runner.router.select_experts(
                hidden_states=x, router_logits=logits, input_ids=None)
            # All original integer kernels and real routing run; replace just
            # the new expert-output FQ with independent CPU arithmetic.
            with patch.object(quant_module, 'fake_quant_output', independent_fq):
                expected_local = layer.quant_method.apply(layer, x, rw, ids)
            assert len(seen) == 1, 'Must quantize expert rows exactly once before sum'
            actual_local = layer.quant_method.apply(layer, x, rw, ids)
            assert torch.equal(actual_local, expected_local), 'Expert FQ differs from CPU reference'
            pair = torch.stack((expected_local, x))
            if world > 1:
                pair = tensor_model_parallel_all_reduce(pair)
            expected = pair[0] + pair[1]
            actual = run()
            assert torch.equal(actual, expected), 'Incorrect FQ/TP/shared order or repeated FQ'

            raw_local = sum_experts(seen[0], 2)
            if world > 1:
                raw_local = tensor_model_parallel_all_reduce(raw_local)
            legacy = cpu_fake_quant(raw_local) + pair[1]
            differences = int((actual != legacy).sum().item())
            assert differences > 0, 'Fixture must distinguish the old post-sum FQ path'

        for _ in range(3):
            run()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(captured, run())
        x.mul_(.71)
        logits.copy_(torch.randn(7, 3, generator=generator).cuda())
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(captured, run()), 'Graph replay failed after input/routing changes'

        record = {
            'passed': True, 'profile': 'expert-output-int8-v2',
            'device': torch.cuda.get_device_name(local_rank),
            'tensor_parallel_size': world, 'generic_weight_loader': True,
            'expert_fq_matches_cpu_reference': True,
            'weighted_expert_quant_before_sum_and_tp': True,
            'shared_expert_not_quantized': True, 'no_post_sum_fake_quant': True,
            'different_from_legacy_elements': differences,
            'full_moe_cuda_graph_changed_input_and_routing': True,
            'runtime_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in (ROOT / 'runtime').glob('*.py')},
        }
        if rank == 0:
            name = 'moe-integration.json' if world == 1 else f'moe-tp{world}.json'
            (ROOT / 'validation' / name).write_text(json.dumps(record, indent=2) + '\n')
            print(json.dumps(record, indent=2), flush=True)
    destroy_model_parallel()
    destroy_distributed_environment()


if __name__ == '__main__':
    main()
