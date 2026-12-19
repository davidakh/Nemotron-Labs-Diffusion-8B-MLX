import json
import sys
import time
import torch
from transformers import AutoModel, AutoTokenizer

name = "nvidia/Efficient-DLM-8B"
device = "mps"
new_tokens = 256
thresholds = [0.9, 0.8, 0.7, 0.5]
blocks = [8, 16, 32]
out_path = sys.argv[1] if len(sys.argv) > 1 else "bench/sweep.jsonl"

question = "Explain how a refrigerator keeps food cold, step by step, in about 200 words."

tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
model = AutoModel.from_pretrained(name, trust_remote_code=True, torch_dtype=torch.float16).to(device).eval()

text = f"<extra_id_1>User\n{question}\n<extra_id_1>Assistant\n"
prompt_ids = tok(text, return_tensors="pt").input_ids.to(device)
plen = prompt_ids.shape[1]
stops = {tok.eos_token_id, tok.convert_tokens_to_ids("<|endoftext|>")}
marker = tok("<extra_id_1>", add_special_tokens=False).input_ids


def trim(ids):
    cut = next((i for i, t in enumerate(ids) if t in stops), len(ids))
    return ids[: min([cut] + [i for i in range(len(ids)) if ids[i : i + len(marker)] == marker])]


def run(threshold, block):
    with torch.no_grad():
        out, nfe = model.generate(
            prompt_ids,
            max_new_tokens=new_tokens,
            steps=new_tokens,
            block_length=block,
            shift_logits=False,
            temperature=0.0,
            threshold=threshold,
        )
    torch.mps.synchronize()
    return out, int(nfe)


run(0.9, 32)

with open(out_path, "w") as f:
    for block in blocks:
        for threshold in thresholds:
            t0 = time.perf_counter()
            out, nfe = run(threshold, block)
            elapsed = time.perf_counter() - t0
            ids = trim(out[0, plen:].tolist())
            n = len(ids)
            row = {
                "block": block,
                "threshold": threshold,
                "tokens": n,
                "passes": nfe,
                "tokens_per_pass": round(n / max(nfe, 1), 3),
                "seconds": round(elapsed, 2),
                "tok_s": round(n / elapsed, 2),
                "ms_per_pass": round(elapsed * 1000 / max(nfe, 1), 1),
                "answer": tok.decode(ids),
            }
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"block={block:>2} threshold={threshold} tokens={n} passes={nfe} tok/pass={row['tokens_per_pass']:.2f} tok/s={row['tok_s']:.1f} ms/pass={row['ms_per_pass']}")
