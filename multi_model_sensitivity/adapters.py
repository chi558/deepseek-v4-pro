"""Native decoder-layer implementations and explicit checkpoint key mappings."""
from __future__ import annotations
import ast
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import types
import torch
from safetensors import safe_open

MODELS = {
    'glm': '/mnt/data/chi/models/GLM-4.7-Flash',
    'qwen': '/mnt/data2/chi/models/Qwen3.6-35B-A3B',
    'hy': '/mnt/data2/chi/models/Hy-MT2-30B-A3B',
    'phi': '/mnt/data2/chi/models/Phi-3.5-MoE-instruct',
    'kimi': '/mnt/data/chi/models/Kimi-Linear-48B-A3B-Instruct',
    'deepseek': '/mnt/data/chi/models/DeepSeek-V2-Lite-Chat',
}

DOWNLOAD_ROOTS = {
    key: Path('/mnt/data/chi/model-downloads') / (
        '20261019-deepseek-v2-lite' if key == 'deepseek' else '20261014-moe5')
    for key in MODELS
}


def deepseek_module(path):
    """Use unchanged official eager layer definitions, including YaRN scaling.

    The repository targets Transformers 4.33. Only the standalone layer classes
    and helpers are needed; omit old HF registration, FlashAttention and wrappers.
    Do not substitute the installed HF implementation: its attention scaling and
    expert reduction boundaries differ from this pinned checkpoint's source.
    """
    package = types.ModuleType('_sensitivity_deepseek')
    package.__path__ = [str(path)]
    sys.modules[package.__name__] = package
    config_module = importlib.import_module('_sensitivity_deepseek.configuration_deepseek')
    source_path = path/'modeling_deepseek.py'
    tree = ast.parse(source_path.read_text())
    definitions = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == 'DeepseekV2PreTrainedModel':
            break
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name != 'DeepseekV2FlashAttention2':
            definitions.append(node)
    module = types.ModuleType('_sensitivity_deepseek.layers')
    module.__file__ = str(source_path)
    sys.modules[module.__name__] = module
    exec('''import math, warnings
from typing import List, Optional, Tuple, Union
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist
from transformers.activations import ACT2FN
from transformers.cache_utils import Cache
from transformers.utils import logging
logger = logging.get_logger(__name__)
''', module.__dict__)
    module.DeepseekV2Config = config_module.DeepseekV2Config
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(source_path), 'exec'), module.__dict__)
    module.ATTENTION_CLASSES = {'eager': module.DeepseekV2Attention}
    return config_module.DeepseekV2Config, module


def kimi_module(path):
    """Execute the official layer classes; omit unused model/serving wrappers."""
    package = types.ModuleType('_sensitivity_kimi')
    package.__path__ = [str(path)]
    sys.modules[package.__name__] = package
    config_module = importlib.import_module('_sensitivity_kimi.configuration_kimi')
    source = (path/'modeling_kimi.py').read_text().split('class KimiPreTrainedModel(')[0]
    # These symbols are only used by the omitted top-level HF model wrappers.
    source = '\n'.join(line for line in source.splitlines() if not any(
        text in line for text in ['from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS',
                                 'from transformers.utils.generic import OutputRecorder',
                                 'ALL_LAYERNORM_LAYERS.append']))
    module = types.ModuleType('_sensitivity_kimi.layers')
    module.__package__ = '_sensitivity_kimi'
    module.__file__ = str(path/'modeling_kimi.py')
    sys.modules[module.__name__] = module
    exec(compile(source,module.__file__,'exec'),module.__dict__)
    # FLA 0.5 moved the head reshape to the caller and renamed g_bias -> dt_bias.
    # Keep the official model's call convention; the gate formula is unchanged.
    current_gate=module.fused_kda_gate
    def compatible_gate(g,A_log,head_dim,g_bias=None):
        shaped=g.reshape(*g.shape[:-1],-1,head_dim)
        return current_gate(shaped,A_log,dt_bias=g_bias,output_dtype=torch.float32)
    module.fused_kda_gate=compatible_gate
    return config_module.KimiLinearConfig, module


class Adapter:
    def __init__(self, key):
        self.key, self.path = key, Path(MODELS[key])
        self.raw = json.loads((self.path/'config.json').read_text())
        self.index = json.loads((self.path/'model.safetensors.index.json').read_text())['weight_map']
        self.prefix = 'model.language_model' if key == 'qwen' else 'model'
        self.open_files = {}
        if key in ('kimi', 'deepseek'):
            Config, self.module = (kimi_module if key == 'kimi' else deepseek_module)(self.path)
            self.config = Config(**self.raw)
            self.Layer = self.module.KimiDecoderLayer if key == 'kimi' else self.module.DeepseekV2DecoderLayer
            self.Rotary = None
        else:
            kind, config_name, layer_name, rotary_name = {
                'glm': ('glm4_moe_lite','Glm4MoeLiteConfig','Glm4MoeLiteDecoderLayer','Glm4MoeLiteRotaryEmbedding'),
                'qwen': ('qwen3_5_moe','Qwen3_5MoeTextConfig','Qwen3_5MoeDecoderLayer','Qwen3_5MoeTextRotaryEmbedding'),
                'hy': ('hy_v3','HYV3Config','HYV3DecoderLayer','HYV3RotaryEmbedding'),
                'phi': ('phimoe','PhimoeConfig','PhimoeDecoderLayer','PhimoeRotaryEmbedding'),
            }[key]
            self.module = importlib.import_module(f'transformers.models.{kind}.modeling_{kind}')
            cm = importlib.import_module(f'transformers.models.{kind}.configuration_{kind}')
            raw = self.raw['text_config'] if key == 'qwen' else self.raw
            self.config = getattr(cm,config_name)(**raw)
            self.Layer = getattr(self.module,layer_name)
            self.Rotary = getattr(self.module,rotary_name)
        self.config._attn_implementation = 'eager'
        self.config._experts_implementation = 'eager'
        self.config.use_cache = False
        self.layers = self.config.num_hidden_layers

    def tensor(self, name):
        shard = self.index[name]
        if shard not in self.open_files:
            self.open_files[shard] = safe_open(str(self.path/shard),framework='pt',device='cpu')
        return self.open_files[shard].get_tensor(name)

    def embed(self, ids):
        return self.tensor(self.prefix+'.embed_tokens.weight')[ids.cpu()].to('cuda').bfloat16()

    def load_layer(self, i):
        with torch.device('meta'):
            layer = self.Layer(self.config,i)
        layer.eval()
        prefix = f'{self.prefix}.layers.{i}.'
        names = set(dict(layer.named_parameters()))
        buffer_names = set(dict(layer.named_buffers()))
        for name, dst in layer.state_dict().items():
            src = name
            if self.key == 'phi':
                src = src.replace('mlp.router.', 'block_sparse_moe.gate.').replace('mlp.experts.', 'block_sparse_moe.experts.')
            if self.key == 'hy':
                src = src.replace('mlp.shared_experts.','mlp.shared_mlp.').replace('mlp.gate.','mlp.router.gate.')
                if src == 'mlp.e_score_correction_bias':src='mlp.expert_bias'
            full = prefix+src
            if full in self.index:
                # Preserve checkpoint FP32 router biases and Kimi state parameters.
                value = self.tensor(full).to(device='cuda')
            elif '.experts.' in name and name.endswith(('gate_up_proj','down_proj')):
                value = torch.empty(dst.shape,device='cuda',dtype=torch.bfloat16)
                source_base = src.rsplit('.',1)[0]
                for expert in range(dst.shape[0]):
                    if name.endswith('gate_up_proj'):
                        p1,p3 = ('w1','w3') if self.key=='phi' else ('gate_proj','up_proj')
                        half=dst.shape[1]//2
                        value[expert,:half].copy_(self.tensor(prefix+source_base+f'.{expert}.{p1}.weight'))
                        value[expert,half:].copy_(self.tensor(prefix+source_base+f'.{expert}.{p3}.weight'))
                    else:
                        p2='w2' if self.key=='phi' else 'down_proj'
                        value[expert].copy_(self.tensor(prefix+source_base+f'.{expert}.{p2}.weight'))
            else:
                raise KeyError(f'Unmapped parameter: {self.key} layer {i}: {name} -> {full}')
            assert value.shape == dst.shape,(name,value.shape,dst.shape)
            parent_name,_,leaf=name.rpartition('.')
            parent=layer.get_submodule(parent_name) if parent_name else layer
            if name in names:setattr(parent,leaf,torch.nn.Parameter(value,requires_grad=False))
            elif name in buffer_names:setattr(parent,leaf,value)
            else:raise KeyError(name)
        if self.key == 'deepseek':
            # Official RoPE caches are nonpersistent buffers, absent from weights.
            with torch.device('cuda'):
                layer.self_attn._init_rope()
        assert all(not p.is_meta for p in layer.parameters())
        assert all(not p.is_meta for p in layer.buffers())
        return layer

    def position_embeddings(self, hidden):
        ids=torch.arange(hidden.shape[1],device='cuda')[None,:].expand(hidden.shape[0],-1)
        if self.Rotary is None:return ids,None
        rotary=self.Rotary(self.config,device='cuda')
        rid=ids[None].expand(3,-1,-1) if self.key=='qwen' else ids
        return ids,rotary(hidden,rid)

    def forward(self, layer, hidden, pos, pe):
        n=hidden.shape[1]
        mask=torch.full((n,n),torch.finfo(hidden.dtype).min,device='cuda',dtype=hidden.dtype).triu_(1)[None,None]
        window=getattr(self.config,'sliding_window',None)
        if window is not None and n>window:
            rows=torch.arange(n,device='cuda')[:,None];cols=torch.arange(n,device='cuda')[None,:]
            mask.masked_fill_((cols<=rows-window)[None,None],torch.finfo(hidden.dtype).min)
        linear=(self.key=='qwen' and layer.layer_type=='linear_attention') or (self.key=='kimi' and layer.is_linear_attn)
        kwargs={'attention_mask':None if linear else mask,'position_ids':pos,'use_cache':False}
        if pe is not None:kwargs['position_embeddings']=pe
        output = layer(hidden,**kwargs)
        return output[0] if self.key == 'deepseek' else output

    def moe(self, layer):
        mlp=layer.block_sparse_moe if hasattr(layer,'block_sparse_moe') else layer.mlp
        return mlp if hasattr(mlp,'experts') else None

    def routes(self, moe, x):
        if self.key=='glm':return moe.route_tokens_to_experts(moe.gate(x))
        if self.key=='kimi':return moe.gate(x)
        if self.key=='deepseek':return moe.gate(x)[:2]
        flat=x.reshape(-1,x.shape[-1])
        if self.key=='hy':_,weights,ids=moe.gate(flat,moe.e_score_correction_bias)
        elif self.key=='phi':_,weights,ids=moe.router(flat)
        else:_,weights,ids=moe.gate(flat)
        return ids,weights

    def router(self, moe):
        return moe.router if self.key == 'phi' else moe.gate

    def captured_routes(self, moe, output):
        if self.key == 'glm':return moe.route_tokens_to_experts(output)
        if self.key == 'kimi':return output
        if self.key == 'deepseek':return output[:2]
        _,weights,ids=output
        return ids,weights

    def expert_weights(self, moe):
        if self.key=='deepseek':
            return (torch.stack([torch.cat([e.gate_proj.weight,e.up_proj.weight],dim=0) for e in moe.experts]),
                    torch.stack([e.down_proj.weight for e in moe.experts]))
        if self.key!='kimi':return moe.experts.gate_up_proj,moe.experts.down_proj
        return (torch.stack([torch.cat([e.w1.weight,e.w3.weight],dim=0) for e in moe.experts]),
                torch.stack([e.w2.weight for e in moe.experts]))

    def shared(self, moe, x):
        if self.key=='phi':return torch.zeros_like(x)
        if self.key=='qwen':
            flat=x.reshape(-1,x.shape[-1])
            return (torch.sigmoid(moe.shared_expert_gate(flat))*moe.shared_expert(flat)).reshape_as(x)
        return moe.shared_experts(x)
