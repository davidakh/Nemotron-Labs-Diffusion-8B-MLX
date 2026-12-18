"""Loads and runs a dLLM and Qwen to test which arch is better"""

import sys
import time
import torch
import transformers
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
 
base_config = getattr(transformers, "PreTrainedConfig", None) or transformers.PretrainedConfig
base_config.pad_token_id = None
 
mode = sys.argv[1] if len(sys.argv) > 1 else "dlm"
new_tokens = 256
device = "mps"
dtype = torch.float16
 
question = "Explain how a refrigerator keeps food cold, step by step, in about 200 words."
 
if mode == "dlm":
    name = "nvidia/Efficient-DLM-8B"
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    model = AutoModel.from_pretrained(name, trust_remote_code=True, dtype=dtype).to(device).eval()
else:
    name = "Qwen/Qwen3-8B"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device).eval()
 
text = tok.apply_chat_template([{"role": "user", "content": question}], add_generation_prompt=True, tokenize=False)
prompt_ids = tok(text, return_tensors="pt").input_ids.to(device)
plen = prompt_ids.shape[1]
 
 
def run():
    with torch.no_grad():
        if mode == "dlm":
            out, nfe = model.generate(
                prompt_ids,
                max_new_tokens=new_tokens,
                steps=new_tokens,
                block_length=32,
                shift_logits=False,
                temperature=0.0,
                threshold=0.9,
            )
        else:
            out = model.generate(prompt_ids, max_new_tokens=new_tokens, do_sample=False)
            nfe = None
    torch.mps.synchronize()
    return out, nfe
 
 
run()
 
t0 = time.perf_counter()
out, nfe = run()
elapsed = time.perf_counter() - t0
 
ids = out[0]
if ids.shape[0] > plen and torch.equal(ids[:plen], prompt_ids[0]):
    ids = ids[plen:]
ids = ids.tolist()
if tok.eos_token_id in ids:
    ids = ids[: ids.index(tok.eos_token_id)]
n = len(ids)
 
print(f"model={name}")
print(f"tokens={n} seconds={elapsed:.2f} tok/s={n / elapsed:.1f}")
if nfe is not None:
    nfe = int(nfe)
    print(f"forward passes={nfe} tokens per pass={n / max(nfe, 1):.2f}")
print("---")
print(tok.decode(ids))