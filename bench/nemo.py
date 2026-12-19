"""Loads Nvidia Nemotron"""

import sys
import time
import torch
from transformers import AutoModel, AutoTokenizer
 
model_id = "nvidia/Nemotron-Labs-Diffusion-8B"
mode = sys.argv[1] if len(sys.argv) > 1 else "spec"
new_tokens = 256
block = int(sys.argv[2]) if len(sys.argv) > 2 else 32
device = "mps"
dtype = torch.float16
question = "Explain how a refrigerator keeps food cold, in a few short paragraphs."
 
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModel.from_pretrained(model_id, trust_remote_code=True, dtype=dtype).to(device).eval()
 
def crop(cache, max_length):
    extra = cache.get_seq_length() - max_length
    if extra > 0:
        cache.crop(-extra)
 
sys.modules[type(model).__module__]._crop_dynamic_cache = crop
 
text = tokenizer.apply_chat_template([{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True)
prompt_ids = tokenizer(text, return_tensors="pt").input_ids.to(device)
eos = tokenizer.eos_token_id
 
def run():
    with torch.no_grad():
        if mode == "ar":
            return model.ar_generate(prompt_ids, max_new_tokens=new_tokens)
        if mode == "dlm":
            return model.generate(prompt_ids, max_new_tokens=new_tokens, block_length=block, threshold=0.9, eos_token_id=eos)
        return model.linear_spec_generate(prompt_ids, max_new_tokens=new_tokens, block_length=block, eos_token_id=eos)
 
run()
torch.mps.synchronize()
t0 = time.perf_counter()
out_ids, nfe = run()
torch.mps.synchronize()
secs = time.perf_counter() - t0
 
answer = out_ids[0, prompt_ids.shape[1]:]
answer = answer[answer != eos] if eos is not None else answer
count = int(answer.shape[0])
nfe = int(nfe)
print(tokenizer.decode(answer, skip_special_tokens=True))
print(f"mode={mode} block={block} tokens={count} seconds={secs:.2f} tok/s={count / secs:.1f} passes={nfe} tokens/pass={count / max(nfe, 1):.2f} ms/pass={secs * 1000 / max(nfe, 1):.1f}")
 