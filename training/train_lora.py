# SPDX-License-Identifier: Apache-2.0
"""Actual frozen-FP8 Qwen4 attention LoRA pilot, with held-out NLL and checkpoint proof."""
import argparse,contextlib,hashlib,json,math,pathlib,random,re,time
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from peft import LoraConfig,get_peft_model
from masking import assistant_labels
ROOT=pathlib.Path('/work');MODEL='/models/target'
TARGET=r'(?:.*\.)?model(?:\.language_model)?\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)'
def emit(event,**kw):print(json.dumps({'event':event,**kw}),flush=True)
def batch(row):
 x=torch.tensor([row['input_ids']],dtype=torch.long,device='cuda')
 from_mask=assistant_labels(row['input_ids'],row['prompt_ids'])
 labels=torch.tensor([from_mask],dtype=torch.long,device='cuda')
 assert int((labels!=-100).sum())>0
 return {'input_ids':x,'attention_mask':torch.ones_like(x),'labels':labels,'use_cache':False}
def nll(model,rows):
 model.eval();values=[]
 with torch.no_grad():
  for row in rows:
   loss=float(model(**batch(row)).loss);assert math.isfinite(loss);values.append(loss)
 return {'mean_example_nll':sum(values)/len(values),'examples':len(values),'per_example_nll':values}
def main():
 p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=64);args=p.parse_args()
 assert args.steps==64,'pilot config fixed for reproducibility'
 random.seed(3407);torch.manual_seed(3407)
 assert torch.cuda.is_available()
 train=[json.loads(l) for l in (ROOT/'data/train.jsonl').read_text().splitlines()]
 held=[json.loads(l) for l in (ROOT/'data/heldout.jsonl').read_text().splitlines()]
 assert len(train)==128 and len(held)==32
 assert not {r['id'] for r in train}&{r['id'] for r in held}
 assert all(0<len(r['input_ids'])<=1024 for r in train+held)
 emit('runtime',torch=torch.__version__,device=torch.cuda.get_device_name(),capability=torch.cuda.get_device_capability())
 tok=AutoTokenizer.from_pretrained(MODEL,trust_remote_code=True)
 started=time.time()
 model=AutoModelForCausalLM.from_pretrained(MODEL,device_map={'':'cuda:0'},dtype=torch.bfloat16,trust_remote_code=True,attn_implementation='sdpa',experts_implementation='grouped_mm',low_cpu_mem_usage=True)
 emit('base_loaded',seconds=time.time()-started)
 model.requires_grad_(False);model.config.use_cache=False
 if hasattr(model.config,'text_config'):model.config.text_config.use_cache=False
 selected=[name for name,module in model.named_modules() if re.fullmatch(TARGET,name)]
 assert len(selected)==40,{'attention_projection_count':len(selected),'names':selected}
 fp8=sum(p.dtype in {torch.float8_e4m3fn,torch.float8_e5m2} for p in model.parameters())
 assert fp8>0,'Base unexpectedly expanded: refusing to call this frozen-FP8 training'
 model=get_peft_model(model,LoraConfig(r=16,lora_alpha=16,lora_dropout=0,bias='none',target_modules=TARGET,task_type='CAUSAL_LM'))
 named=[(name,p) for name,p in model.named_parameters() if p.requires_grad]
 assert named and all('.self_attn.' in name and 'lora_' in name for name,p in named)
 trainable=sum(p.numel() for _,p in named)
 emit('adapter_config',rank=16,alpha=16,target_modules=selected,trainable_parameters=trainable,frozen_fp8_parameter_tensors=fp8,experts_vision_ngram_frozen=True)
 baseline=nll(model,held);(ROOT/'baseline-nll.json').write_text(json.dumps(baseline,indent=2));emit('baseline_nll',mean=baseline['mean_example_nll'],examples=len(held))
 # A frozen-base reference and zero-initialised adapter must agree within measured repeat noise.
 model.eval();probe=batch(held[0]);probe.pop('labels')
 with torch.no_grad(),model.disable_adapter():base1=model(**probe).logits[:,-1,:].float();base2=model(**probe).logits[:,-1,:].float()
 with torch.no_grad():zero=model(**probe).logits[:,-1,:].float()
 noise=float((base1-base2).abs().max());zero_delta=float((base1-zero).abs().max())
 assert zero_delta<=10*noise+1e-3,{'repeat_noise':noise,'zero_adapter_delta':zero_delta}
 del base2,zero
 initial={name:p.detach().cpu().clone() for name,p in named}
 model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
 model.train();optimizer=torch.optim.AdamW([p for _,p in named],lr=1e-4)
 order=list(range(len(train)));random.Random(3407).shuffle(order);records=[];torch.cuda.reset_peak_memory_stats()
 for step in range(1,args.steps+1):
  t=time.monotonic();optimizer.zero_grad(set_to_none=True);losses=[]
  for micro in range(4):
   row=train[order[((step-1)*4+micro)%len(order)]]
   loss=model(**batch(row)).loss
   assert torch.isfinite(loss),'non-finite loss';losses.append(float(loss.detach()));(loss/4).backward()
  for name,parameter in named:
   if parameter.grad is not None:assert torch.isfinite(parameter.grad).all(),name+' non-finite gradient'
  norm=float(torch.nn.utils.clip_grad_norm_([p for _,p in named],1.0));assert math.isfinite(norm) and norm>0,norm
  optimizer.step()
  for group in optimizer.param_groups:group['lr']=1e-4*(1-step/args.steps)
  record={'step':step,'loss':sum(losses)/4,'grad_norm':norm,'seconds':time.monotonic()-t,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated()};records.append(record);emit('train_step',**record)
  (ROOT/'training-metrics.json').write_text(json.dumps(records,indent=2))
 model.gradient_checkpointing_disable();model.eval();after=nll(model,held)
 (ROOT/'adapted-nll.json').write_text(json.dumps(after,indent=2))
 with torch.no_grad():adapted=model(**probe).logits[:,-1,:].float()
 effect=float((adapted-base1).abs().max());changes={name:float((p.detach().cpu()-initial[name]).float().norm()) for name,p in named}
 assert any(v>0 for v in changes.values()),'No adapter weights changed'
 assert effect>10*noise+1e-3,{'effect':effect,'repeat_noise':noise}
 out=ROOT/'adapter';model.save_pretrained(out,safe_serialization=True);tok.save_pretrained(out)
 from safetensors import safe_open
 with safe_open(str(out/'adapter_model.safetensors'),framework='pt',device='cpu') as f:keys=list(f.keys())
 assert keys and all('lora_' in key for key in keys)
 receipt={'status':'trained_pilot','base_path':MODEL,'base_revision':'41c3a9479477acd87ee12abe0c6f113db1c97471','steps':args.steps,'rank':16,'max_length':1024,'gradient_accumulation':4,'train_examples':len(train),'heldout_examples':len(held),'trainable_parameters':trainable,'adapter_tensor_count':len(keys),'adapter_sha256':hashlib.sha256((out/'adapter_model.safetensors').read_bytes()).hexdigest(),'initial_zero_adapter_max_delta':zero_delta,'repeat_noise_max_delta':noise,'adapted_max_logit_delta':effect,'changed_adapter_tensors':sum(v>0 for v in changes.values()),'baseline_nll':baseline['mean_example_nll'],'adapted_nll':after['mean_example_nll'],'heldout_nll_improved':after['mean_example_nll']<baseline['mean_example_nll'],'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),'elapsed_seconds':time.time()-started,'serving_validation_pending':True,'promoted':False,'framework':'Transformers 5.26 native FP8 autograd + PEFT', 'teacher_model':'gpt-6-astra','loss_scope':'assistant-only, including actual native tool-call targets','learning_rate_initial':1e-4,'data_manifest_sha256':hashlib.sha256((ROOT/'data/manifest.json').read_bytes()).hexdigest()}
 (ROOT/'training-receipt.json').write_text(json.dumps(receipt,indent=2));emit('training_complete',**receipt)
if __name__=='__main__':main()