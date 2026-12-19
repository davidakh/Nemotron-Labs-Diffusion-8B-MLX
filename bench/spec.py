import glob
import json
import os
import sys
import time
import numpy as np
import mlx.core as mx
from mlx_lm.models.rope_utils import initialize_rope
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metal

model_id = "nvidia/Nemotron-Labs-Diffusion-8B"
mode = sys.argv[1] if len(sys.argv) > 1 else "spec"
block_length = int(sys.argv[2]) if len(sys.argv) > 2 else 8
flags = set(sys.argv[3:])
metal.enabled = "plain" not in flags
use_lora = "nolora" not in flags
new_tokens = 256
dtype = mx.float16

snapshot = glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/models--{model_id.replace('/', '--')}/snapshots/*"))[0]
config = json.load(open(os.path.join(snapshot, "config.json")))
heads = config["num_attention_heads"]
kv_heads = config["num_key_value_heads"]
head_dim = config["head_dim"]
hidden = config["hidden_size"]
eps = config["rms_norm_eps"]
mask_id = config["mask_token_id"]
eos_id = config["eos_token_id"]
layers = config["num_hidden_layers"]
rope_config = config["rope_parameters"]
scale = head_dim ** -0.5

rope = initialize_rope(head_dim, rope_config["rope_theta"], False, rope_config, config["max_position_embeddings"])

raw = mx.load(os.path.join(snapshot, "model.safetensors"))
weights = {}
for key in list(raw.keys()):
    weights[key] = raw.pop(key).astype(dtype)
    mx.eval(weights[key])
del raw

lora = {}
if use_lora:
    adapter = mx.load(os.path.join(snapshot, "linear_spec_lora", "adapter_model.safetensors"))
    adapter_config = json.load(open(os.path.join(snapshot, "linear_spec_lora", "adapter_config.json")))
    factor = adapter_config["lora_alpha"] / adapter_config["r"]
    for i in range(layers):
        prefix = f"base_model.model.encoder.layers.{i}.self_attn.o_proj"
        lora[i] = (adapter[f"{prefix}.lora_A.weight"].astype(dtype), (adapter[f"{prefix}.lora_B.weight"] * factor).astype(dtype))
    mx.eval(lora)


def w(name):
    return weights[name]


class Cache:
    def __init__(self, size):
        self.keys = [mx.zeros((1, kv_heads, size, head_dim), dtype=dtype) for _ in range(layers)]
        self.values = [mx.zeros((1, kv_heads, size, head_dim), dtype=dtype) for _ in range(layers)]
        self.length = 0


def forward(tokens, cache, causal, drafting, last_only=False):
    n = tokens.shape[0]
    start = cache.length
    x = w("encoder.embed_tokens.weight")[tokens]
    mask = None
    if causal and n > 1:
        mask = mx.arange(start + n)[None, :] <= (start + mx.arange(n))[:, None]
    for i in range(layers):
        p = f"encoder.layers.{i}."
        h = mx.fast.rms_norm(x, w(p + "input_layernorm.weight"), eps)
        q = metal.linear(h, w(p + "self_attn.q_proj.weight")).reshape(1, n, heads, head_dim).transpose(0, 2, 1, 3)
        k = metal.linear(h, w(p + "self_attn.k_proj.weight")).reshape(1, n, kv_heads, head_dim).transpose(0, 2, 1, 3)
        v = metal.linear(h, w(p + "self_attn.v_proj.weight")).reshape(1, n, kv_heads, head_dim).transpose(0, 2, 1, 3)
        q = rope(q, offset=start)
        k = rope(k, offset=start)
        cache.keys[i][:, :, start : start + n, :] = k
        cache.values[i][:, :, start : start + n, :] = v
        keys = cache.keys[i][:, :, : start + n, :]
        values = cache.values[i][:, :, : start + n, :]
        o = mx.fast.scaled_dot_product_attention(q, keys, values, scale=scale, mask=mask)
        o = o.transpose(0, 2, 1, 3).reshape(n, heads * head_dim)
        a = metal.linear(o, w(p + "self_attn.o_proj.weight"))
        if drafting and use_lora:
            down, up = lora[i]
            a = a + (o @ down.T) @ up.T
        x = x + a
        h = mx.fast.rms_norm(x, w(p + "post_attention_layernorm.weight"), eps)
        g = metal.linear(h, w(p + "mlp.gate_proj.weight"))
        u = metal.linear(h, w(p + "mlp.up_proj.weight"))
        x = x + metal.linear(nn_silu(g) * u, w(p + "mlp.down_proj.weight"))
    if last_only:
        x = x[-1:]
    x = mx.fast.rms_norm(x, w("encoder.norm.weight"), eps)
    return metal.linear(x, w("diffusion_head.weight"))


def nn_silu(x):
    return x * mx.sigmoid(x)


def prefill(prompt, cache):
    logits = forward(mx.array(prompt), cache, True, False, last_only=True)
    cache.length += len(prompt)
    return int(mx.argmax(logits[-1]).item())


def ar_generate(prompt):
    cache = Cache(len(prompt) + new_tokens + 64)
    token = prefill(prompt, cache)
    out = [token]
    passes = 1
    while len(out) < new_tokens and token != eos_id:
        logits = forward(mx.array([token]), cache, True, False)
        cache.length += 1
        token = int(mx.argmax(logits[-1]).item())
        out.append(token)
        passes += 1
    return out, passes


stats = []


def spec_generate(prompt):
    cache = Cache(len(prompt) + new_tokens + 4 * block_length + 64)
    token = prefill(prompt, cache)
    out = [token]
    passes = 1
    if token == eos_id:
        return out, passes
    while len(out) < new_tokens:
        block = [token] + [mask_id] * (block_length - 1)
        draft = mx.argmax(forward(mx.array(block), cache, False, True), axis=-1).tolist()
        block = [token] + draft[1:]
        verify = mx.argmax(forward(mx.array(block), cache, True, False), axis=-1).tolist()
        passes += 2
        accepted = 1
        while accepted < block_length and verify[accepted - 1] == block[accepted]:
            accepted += 1
        taken = verify[:accepted]
        stats.append(accepted)
        cache.length += accepted
        token = taken[-1]
        if eos_id in taken:
            out.extend(taken[: taken.index(eos_id) + 1])
            break
        out.extend(taken)
    return out, passes


def check():
    ref = np.load("bench/dump.npz")
    prompt = ref["prompt"].tolist()
    cache = Cache(len(prompt) + 64)
    logits = np.array(forward(mx.array(prompt), cache, True, False).astype(mx.float32))[-8:]
    cache.length += len(prompt)
    results = [("prefill", logits, ref["prefill"])]
    block = mx.array(ref["block"])
    results.append(("draft_plain", np.array(forward_plain_draft(block, cache).astype(mx.float32)), ref["draft_plain"]))
    results.append(("draft_lora", np.array(forward(block, cache, False, True).astype(mx.float32)), ref["draft_lora"]))
    results.append(("verify", np.array(forward(mx.array(ref["filled"]), cache, True, False).astype(mx.float32)), ref["verify"]))
    for name, mine, theirs in results:
        same = (mine.argmax(-1) == theirs.argmax(-1)).mean()
        err = np.abs(mine - theirs).max() / np.abs(theirs).max()
        print(f"{name:<12} argmax match={same:.0%} max rel err={err:.4f}")


def forward_plain_draft(block, cache):
    global use_lora
    saved = use_lora
    use_lora = False
    logits = forward(block, cache, False, True)
    use_lora = saved
    return logits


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
if "one" in flags:
    prompts = prompts[6:7]

def timing():
    cache = Cache(512)
    cache.length = 300
    cases = [("width 1 causal", 1, True, False), ("width 8 causal", 8, True, False), ("width 8 draft", 8, False, True), ("width 8 draft no lora", 8, False, False)]
    for name, n, causal, drafting in cases:
        tokens = mx.array([1000 + i for i in range(n)])
        times = []
        for _ in range(12):
            t0 = time.perf_counter()
            mx.eval(forward(tokens, cache, causal, drafting))
            times.append((time.perf_counter() - t0) * 1000)
        times.sort()
        t0 = time.perf_counter()
        graph = forward(tokens, cache, causal, drafting)
        build = (time.perf_counter() - t0) * 1000
        mx.eval(graph)
        print(f"{name:<22} {times[len(times) // 2]:6.1f} ms  (graph build {build:.1f} ms)")


if mode == "check":
    check()
    sys.exit()
if mode == "time":
    timing()
    sys.exit()

tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
generate = ar_generate if mode == "ar" else spec_generate


def encode(question):
    text = tokenizer.apply_chat_template([{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True)
    return tokenizer(text).input_ids


generate(encode(prompts[0][1])[:])

total_tokens = 0
total_passes = 0
total_seconds = 0.0
rows = []
for kind, question in prompts:
    prompt = encode(question)
    t0 = time.perf_counter()
    out, passes = generate(prompt)
    seconds = time.perf_counter() - t0
    answer = [t for t in out if t != eos_id]
    n = len(answer)
    total_tokens += n
    total_passes += passes
    total_seconds += seconds
    rows.append({"kind": kind, "tokens": n, "passes": passes, "seconds": round(seconds, 2), "answer": tokenizer.decode(answer)})
    print(f"{mode} block={block_length} {kind:<5} tokens={n:>3} passes={passes:>3} tok/pass={n / passes:.2f} tok/s={n / seconds:.1f} ms/pass={seconds * 1000 / passes:.1f}")

if stats:
    hist = [stats.count(i) for i in range(1, block_length + 1)]
    print("accepted per round histogram 1..block:", hist, f"full={hist[-1] / len(stats):.0%}")
print(f"{mode} block={block_length} kernel={metal.enabled} lora={use_lora} overall tokens={total_tokens} tok/pass={total_tokens / total_passes:.2f} tok/s={total_tokens / total_seconds:.1f}")
name = f"bench/spec-{mode}-{block_length}{'-plain' if not metal.enabled else ''}{'-nolora' if not use_lora else ''}.jsonl"
with open(name, "w") as f:
    for row in rows:
        f.write(json.dumps(row) + "\n")
if "one" in flags:
    print(rows[0]["answer"])
