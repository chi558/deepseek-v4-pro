"""Create minimal independent patches; never edit the running service files."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[1]

def main():
    src=Path('/workspace/chi/v4-pro-eval/runtime-inspection/models/deepseek_v4/quant_config.py')
    t=src.read_text()
    anchor='    def get_quant_method(self, layer, prefix):\n'
    addition='''    def _chi_routed_spec(self):
        try:
            return getattr(get_current_vllm_config().model_config.hf_config,
                           "chi_routed_ffn_quant", None)
        except (AttributeError, AssertionError):
            return None

'''
    assert t.count(anchor)==1
    t=t.replace(anchor,addition+anchor+'''        spec = self._chi_routed_spec()
        if spec is not None and isinstance(layer, FusedMoE):
            if not prefix.endswith(".ffn.experts"):
                raise ValueError("W4A8 requested on an unexpected MoE layer: " + prefix)
            from chi_routed_w4a8 import RoutedW4A8MoEMethod
            return RoutedW4A8MoEMethod(layer.moe_config, spec)
''')
    anchor='    def is_mxfp4_quant(self, prefix, layer):\n'
    assert t.count(anchor)==1
    t=t.replace(anchor,anchor+'''        if self._chi_routed_spec() is not None and isinstance(layer, FusedMoE):
            return False
''')
    (ROOT/'runtime/quant_config.py').write_text(t)
    src=ROOT/'source/fused_moe/runner/moe_runner.py'
    t=src.read_text()
    anchor='        shared_output, fused_output = _unpack(result)\n'
    assert t.count(anchor)==1
    t=t.replace(anchor,anchor+'''        # CHI: quantize the complete ROUTED branch only. Reduce routed and
        # shared values separately in one stacked collective, then fake-quant
        # the BF16 routed result before adding the unchanged shared branch.
        if getattr(self._quant_method, "chi_routed_output_fake_quant", False):
            from chi_routed_w4a8 import output_fake_quant
            if self.moe_config.is_sequence_parallel:
                raise NotImplementedError("W4A8 final-output quant requires ordinary TP")
            if self.moe_config.tp_size > 1:
                if shared_output is None:
                    fused_output = tensor_model_parallel_all_reduce(fused_output)
                else:
                    pair = tensor_model_parallel_all_reduce(
                        torch.stack((fused_output, shared_output), dim=0))
                    fused_output, shared_output = pair[0], pair[1]
            shared_output, fused_output = self._maybe_apply_routed_scale_to_output(
                shared_output, fused_output)
            fused_output = self.apply_routed_output_transform(fused_output)
            fused_output = output_fake_quant(fused_output[..., :routed_hidden_dim].contiguous())
            result = fused_output if shared_output is None else shared_output + fused_output
            return self._maybe_add_zero_expert_output(result[..., :og_hidden_dim])
''')
    (ROOT/'runtime/moe_runner.py').write_text(t)
    files=sorted((ROOT/'runtime').glob('*.py'))
    for p in files:compile(p.read_text(),str(p),'exec')
    manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (ROOT/'runtime/manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2))

if __name__=='__main__':main()
