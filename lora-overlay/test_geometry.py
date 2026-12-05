# SPDX-License-Identifier: Apache-2.0
"""CPU-only regression against installed SGLang pool allocation and QKV slicing."""
import json,sys
from types import SimpleNamespace as NS
from sglang.srt.lora import utils,mem_pool,layers
cfg=NS(hidden_size=2048,head_dim=256,num_attention_heads=16,num_key_value_heads=2,attn_output_gate=True)
model=type('Qwen4ExpForConditionalGeneration',(),{})()
checks=[]
assert utils.get_hidden_dim('qkv_proj',cfg,model,3)==(2048,5120);checks.append('RED_original_pool_undersized')
from qwen4_lora_geometry import install
install()
assert utils.get_hidden_dim('qkv_proj',cfg,model,3)==(2048,9216);checks.append('gated_geometry')
pool=NS(base_hf_config=cfg,max_loras_per_batch=1,_effective_tp_size=lambda n:1,_dense_local_dim=lambda *a:None,is_moe_module=lambda n:False)
assert mem_pool.LoRAMemoryPool.get_lora_B_shape(pool,'qkv_proj',model,16,3)==(1,9216,16);checks.append('real_pool_allocation')
import torch
bl=NS(q_proj_shard_size=8192,kv_proj_shard_size=512,num_kv_head_replicas=1,tp_group=None,kv_tp_group=None,total_num_heads=32,total_num_kv_heads=2,head_size=256)
old=layers.get_group_rank_size;layers.get_group_rank_size=lambda g:(0,1)
try:
 b=torch.arange(9216*16,dtype=torch.float32).reshape(9216,16)
 out=layers.QKVParallelLinearWithLoRA.slice_lora_b_weights(NS(base_layer=bl),b)
 assert torch.equal(out,b);checks.append('real_QKV_slice_preserves_gate_K_V_rows')
finally:layers.get_group_rank_size=old
assert utils.get_hidden_dim('o_proj',cfg,model,3)==(4096,2048);checks.append('output_projection_unchanged')
assert utils.get_hidden_dim('qkv_proj',cfg,NS(),3)==(2048,5120);checks.append('other_models_unchanged')
cfg.attn_output_gate=False
assert utils.get_hidden_dim('qkv_proj',cfg,model,3)==(2048,5120);checks.append('ungated_unchanged')
f=utils.get_hidden_dim;install();assert f is utils.get_hidden_dim;checks.append('idempotent')
print(json.dumps({'cpu_only':True,'checks':checks,'passed':len(checks)}))