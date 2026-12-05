# SPDX-License-Identifier: Apache-2.0
"""Export a serving-compatible adapter config without changing learned tensors."""
import hashlib,json,pathlib,re,shutil
import torch
from accelerate import init_empty_weights
from transformers import AutoConfig,AutoModelForCausalLM
from peft import LoraConfig,get_peft_model
from safetensors import safe_open
ROOT=pathlib.Path('/work');source=ROOT/'adapter';dest=ROOT/'serving-adapter'
r=json.loads((ROOT/'training-receipt.json').read_text());assert r['steps']==64 and r['teacher_model']=='gpt-6-astra'
with safe_open(str(source/'adapter_model.safetensors'),framework='pt',device='cpu') as f:
 keys=list(f.keys());bs=[key for key in keys if '.lora_B.' in key]
 assert len(keys)==80 and len(bs)==40,(len(keys),len(bs))
 norms={key:float(f.get_tensor(key).float().norm()) for key in bs};assert all(v>0 for v in norms.values()),norms
 expected_shapes={key:tuple(f.get_slice(key).get_shape()) for key in keys}
config=json.loads((source/'adapter_config.json').read_text());config['target_modules']=['q_proj','k_proj','v_proj','o_proj'];config['layers_to_transform']=list(range(3,40,4));config['layers_pattern']='layers'
base=AutoConfig.from_pretrained('/models/target',trust_remote_code=True)
with init_empty_weights():
 m=AutoModelForCausalLM.from_config(base,trust_remote_code=True,attn_implementation='sdpa')
 meta_config=dict(config);meta_config['inference_mode']=False
 m=get_peft_model(m,LoraConfig(**meta_config))
actual={name.replace('.default',''):tuple(p.shape) for name,p in m.named_parameters() if p.requires_grad}
assert actual==expected_shapes,{'missing':list(set(expected_shapes)-set(actual)),'extra':list(set(actual)-set(expected_shapes))}
dest.mkdir(exist_ok=True);shutil.copy2(source/'adapter_model.safetensors',dest/'adapter_model.safetensors')
(dest/'adapter_config.json').write_text(json.dumps(config,indent=2)+'\n')
original=hashlib.sha256((source/'adapter_model.safetensors').read_bytes()).hexdigest();copied=hashlib.sha256((dest/'adapter_model.safetensors').read_bytes()).hexdigest()
assert original==copied==r['adapter_sha256']
out={'tensor_count':len(keys),'nonzero_B_projection_tensors':len(bs),'all_selected_layers_have_trained_weights':True,'peft_metadata_shapes_match':True,'weights_unchanged_sha256':copied,'config_adaptation':'Equivalent explicit projection leaves and full-attention layer IDs replace training regex for serving interoperability.','path':str(dest)}
(ROOT/'serving-adapter-verification.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))