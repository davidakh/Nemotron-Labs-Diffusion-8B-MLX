import sys
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from transformers.cache_utils import DynamicCache
from peft import PeftModel

model_id = "nvidia/Nemotron-Labs-Diffusion-8B"
out_path = sys.argv[1] if len(sys.argv) > 1 else "bench/dump.npz"
block_length = 8
device = "mps"
question = "Explain how a refrigerator keeps food cold, in a few short paragraphs."

tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModel.from_pretrained(model_id, trust_remote_code=True, dtype=torch.float16).to(device).eval()
PeftModel.from_pretrained(model, model_id, subfolder="linear_spec_lora").to(device, torch.float16).eval()

text = tokenizer.apply_chat_template([{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True)
prompt = tokenizer(text, return_tensors="pt").input_ids.to(device)
mask_id = model.config.mask_token_id


def diffusion(val):
    for layer in model.encoder.layers:
        layer.self_attn.diffusion_lm = val


def adapters(enable):
    for module in model.modules():
        if hasattr(module, "_disable_adapters"):
            module._disable_adapters = not enable


def logits(h):
    return model.diffusion_head(h).float().cpu().numpy()[0]


with torch.no_grad():
    diffusion(False)
    adapters(False)
    out = model.encoder(input_ids=prompt, past_key_values=DynamicCache(), use_cache=True, use_causal_mask=True)
    cache = out.past_key_values
    prefill = logits(out.last_hidden_state[:, -8:])
    first = int(prefill[-1].argmax())

    block = torch.full((1, block_length), mask_id, dtype=torch.long, device=device)
    block[0, 0] = first
    diffusion(True)
    draft_plain = logits(model.encoder(input_ids=block, past_key_values=cache, use_cache=False).last_hidden_state)
    adapters(True)
    draft_lora = logits(model.encoder(input_ids=block, past_key_values=cache, use_cache=False).last_hidden_state)
    adapters(False)

    filled = block.clone()
    filled[0, 1:] = torch.from_numpy(draft_lora.argmax(-1)[1:]).to(device)
    diffusion(False)
    verify = logits(model.encoder(input_ids=filled, past_key_values=cache, use_cache=True, use_causal_mask=True).last_hidden_state)

np.savez(
    out_path,
    prompt=prompt.cpu().numpy()[0],
    prefill=prefill,
    block=block.cpu().numpy()[0],
    draft_plain=draft_plain,
    draft_lora=draft_lora,
    filled=filled.cpu().numpy()[0],
    verify=verify,
)
print("saved", out_path, "prompt tokens", prompt.shape[1], "first", tokenizer.decode([first]))
print("draft lora", repr(tokenizer.decode(draft_lora.argmax(-1))))
print("verify", repr(tokenizer.decode(verify.argmax(-1))))
