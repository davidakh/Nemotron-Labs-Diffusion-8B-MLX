"""Checks whether dLLms are limited by the math or on memory"""

import sys
import time
import statistics
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

model_id = sys.argv[1] if len(sys.argv) > 1 else "mlx-community/Qwen3-8B-bf16"
prompt_len = int(sys.argv[2]) if len(sys.argv) > 2 else 512
widths = [1, 2, 4, 8, 16, 32, 64, 128]
repeats = 10

model, tokenizer = load(model_id)
vocab = tokenizer.vocab_size

prompt = mx.random.randint(0, vocab, (1, prompt_len))
cache = make_prompt_cache(model)
mx.eval(model(prompt, cache=cache))

block = mx.random.randint(0, vocab, (1, max(widths)))

for _ in range(3):
    mx.eval(model(block[:, :8], cache=cache))
    trim_prompt_cache(cache, 8)

print(f"model={model_id} context={prompt_len}")
print(f"{'width':>6} {'ms/pass':>9} {'ms/token':>9} {'vs width 1':>11}")

base = None
for w in widths:
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        mx.eval(model(block[:, :w], cache=cache))
        times.append((time.perf_counter() - t0) * 1000)
        trim_prompt_cache(cache, w)
    ms = statistics.median(times)
    if base is None:
        base = ms
    print(f"{w:>6} {ms:>9.1f} {ms / w:>9.2f} {ms / base:>10.2f}x")