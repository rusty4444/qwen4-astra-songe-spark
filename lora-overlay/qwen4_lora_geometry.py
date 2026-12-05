# SPDX-License-Identifier: Apache-2.0
"""Pinned Qwen4 single-Spark gated-QKV LoRA geometry fix; no weight changes."""
def install():
 from sglang.srt.lora import utils,mem_pool
 if getattr(utils.get_hidden_dim,'_qwen4_gated_fix',False):return
 original=utils.get_hidden_dim
 def get_hidden_dim(module_name,config,base_model,layer_idx,lora_added_vocab_size=0):
  dims=original(module_name,config,base_model,layer_idx,lora_added_vocab_size)
  if module_name!='qkv_proj' or type(base_model).__name__!='Qwen4ExpForConditionalGeneration':return dims
  if not getattr(config,'attn_output_gate',True):return dims
  head_dim=getattr(config,'head_dim',None) or config.hidden_size//config.num_attention_heads
  q=head_dim*config.num_attention_heads;kv=head_dim*config.num_key_value_heads
  if dims!=(config.hidden_size,q+2*kv):raise RuntimeError('Unexpected Qwen4 LoRA geometry; refuse double patch: '+repr(dims))
  return config.hidden_size,2*q+2*kv
 get_hidden_dim._qwen4_gated_fix=True
 utils.get_hidden_dim=get_hidden_dim
 mem_pool.get_hidden_dim=get_hidden_dim