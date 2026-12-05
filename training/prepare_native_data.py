# SPDX-License-Identifier: Apache-2.0
"""Encode validated teacher demonstrations with exact native assistant-only labels."""
import collections,hashlib,json,pathlib
from transformers import AutoTokenizer
from masking import assistant_labels
R=pathlib.Path('/work');source=R/'teacher/accepted.jsonl';out=R/'data';out.mkdir(exist_ok=True)
rows=[json.loads(s) for s in source.read_text().splitlines()]
assert len(rows)==160 and len({r['id'] for r in rows})==160
assert collections.Counter(r['split'] for r in rows)=={'train':128,'heldout':32}
tok=AutoTokenizer.from_pretrained('/models/target',trust_remote_code=True)
encoded=[]
for row in rows:
 messages=row['messages'];assert messages[-1]['role']=='assistant'
 kw={'tools':row['tools']} if row.get('tools') else {}
 ids=tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=False,return_dict=True,return_tensors='pt',enable_thinking=False,**kw).input_ids[0].tolist()
 prefix=tok.apply_chat_template(messages[:-1],tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt',enable_thinking=False,**kw).input_ids[0].tolist()
 labels=assistant_labels(ids,prefix)
 assert len(ids)<=1024,(row['id'],len(ids))
 assert all(x==-100 for x in labels[:len(prefix)])
 assert labels[len(prefix):]==ids[len(prefix):]
 encoded.append(dict(row,input_ids=ids,prompt_ids=prefix,supervised_tokens=len(ids)-len(prefix)))
for split in ['train','heldout']:
 subset=[r for r in encoded if r['split']==split]
 (out/(split+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in subset))
manifest={'teacher_model':'gpt-6-astra','source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'train_examples':128,'heldout_examples':32,'categories':dict(collections.Counter(r['category'] for r in encoded)),'loss_scope':'assistant-only; system/user/tools masked; includes native assistant tool-call targets','exact_prefix_verified':True,'max_sequence_tokens':max(len(r['input_ids']) for r in encoded),'minimum_supervised_tokens':min(r['supervised_tokens'] for r in encoded),'supervised_tokens_by_split':{s:sum(r['supervised_tokens'] for r in encoded if r['split']==s) for s in ['train','heldout']},'train_sha256':hashlib.sha256((out/'train.jsonl').read_bytes()).hexdigest(),'heldout_sha256':hashlib.sha256((out/'heldout.jsonl').read_bytes()).hexdigest()}
(out/'manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest,indent=2))