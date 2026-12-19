import json
import sys
import time
import torch
from transformers import AutoModel, AutoTokenizer

model_id = "nvidia/Nemotron-Labs-Diffusion-8B"
blocks = [int(b) for b in sys.argv[1].split(",")] if len(sys.argv) > 1 else [8, 16]
lora = len(sys.argv) > 3 and sys.argv[3] == "lora"
out_path = sys.argv[2] if len(sys.argv) > 2 else ("bench/mixlora.jsonl" if lora else "bench/mix.jsonl")
new_tokens = 256
device = "mps"
dtype = torch.float16

prompts = [
    ("code", "Write a Python function that returns the n-th Fibonacci number using memoization, with a short docstring and two example calls."),
    ("code", "Write a JavaScript function that debounces another function, and show how to use it on a window resize event."),
    ("math", "Solve step by step: a train travels 180 km in 2.5 hours, then 120 km in 1.5 hours. What is its average speed for the whole trip?"),
    ("math", "Find the derivative of f(x) = x^3 * ln(x) and simplify. Show each step."),
    ("chat", "Hey! I just moved to a new city and don't know anyone. Any tips for making friends?"),
    ("chat", "What's a good name for a golden retriever puppy? Give me a few options and why."),
    ("prose", "Explain how a refrigerator keeps food cold, in a few short paragraphs."),
    ("prose", "Describe the causes of the French Revolution in a few paragraphs."),
    ("list", "List the planets of the solar system in order from the Sun, with one fact about each."),
    ("list", "Give a step-by-step recipe for making pancakes from scratch."),
]

tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModel.from_pretrained(model_id, trust_remote_code=True, dtype=dtype).to(device).eval()
eos = tokenizer.eos_token_id


def crop(cache, max_length):
    extra = cache.get_seq_length() - max_length
    if extra > 0:
        cache.crop(-extra)


sys.modules[type(model).__module__]._crop_dynamic_cache = crop

if lora:
    from peft import PeftModel
    PeftModel.from_pretrained(model, model_id, subfolder="linear_spec_lora").to(device, dtype).eval()
    print("lora layers", sum(1 for m in model.modules() if hasattr(m, "_disable_adapters")))


def encode(question):
    text = tokenizer.apply_chat_template([{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True)
    return tokenizer(text, return_tensors="pt").input_ids.to(device)


def run(prompt_ids, block):
    with torch.no_grad():
        out, nfe = model.linear_spec_generate(prompt_ids, max_new_tokens=new_tokens, block_length=block, eos_token_id=eos)
    torch.mps.synchronize()
    return out, int(nfe)


run(encode(prompts[0][1]), blocks[0])

totals = {}
with open(out_path, "w") as f:
    for block in blocks:
        for kind, question in prompts:
            prompt_ids = encode(question)
            t0 = time.perf_counter()
            out, nfe = run(prompt_ids, block)
            secs = time.perf_counter() - t0
            answer = out[0, prompt_ids.shape[1]:]
            answer = answer[answer != eos]
            n = int(answer.shape[0])
            row = {
                "block": block,
                "kind": kind,
                "tokens": n,
                "passes": nfe,
                "tokens_per_pass": round(n / max(nfe, 1), 3),
                "tok_s": round(n / secs, 2),
                "ms_per_pass": round(secs * 1000 / max(nfe, 1), 1),
                "question": question,
                "answer": tokenizer.decode(answer, skip_special_tokens=True),
            }
            f.write(json.dumps(row) + "\n")
            f.flush()
            t = totals.setdefault((block, kind), [0, 0])
            t[0] += n
            t[1] += nfe
            print(f"block={block:>2} {kind:<5} tokens={n:>3} passes={nfe:>3} tok/pass={row['tokens_per_pass']:.2f} tok/s={row['tok_s']:.1f}")

print()
for block in blocks:
    n = sum(v[0] for k, v in totals.items() if k[0] == block)
    p = sum(v[1] for k, v in totals.items() if k[0] == block)
    kinds = " ".join(f"{k[1]}={v[0] / v[1]:.2f}" for k, v in totals.items() if k[0] == block)
    print(f"block={block:>2} overall tok/pass={n / p:.2f}  {kinds}")
