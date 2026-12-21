import json
import os
import shutil
import sys
import time
import numpy as np
import mlx.core as mx
from mlx_lm.models.rope_utils import initialize_rope
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import metal

mode = sys.argv[1] if len(sys.argv) > 1 else "spec"
rest = sys.argv[2:]
question = rest.pop(0) if mode in ("chat", "save") and rest else None
block_length = int(rest.pop(0)) if rest and rest[0].isdigit() else 8
flags = set(f for f in rest if "=" not in f)
options = dict(f.split("=", 1) for f in rest if "=" in f)
model_id = options.get("model", "nvidia/Nemotron-Labs-Diffusion-8B")
metal.enabled = "plain" not in flags
use_lora = "nolora" not in flags
new_tokens = 1024 if mode == "chat" else 256
dtype = mx.float16

snapshot = model_id if os.path.isdir(model_id) else snapshot_download(model_id)
prepared = os.path.exists(os.path.join(snapshot, "mlx.json"))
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
quantized = {}
if prepared:
    for key in [k for k in raw if k.endswith(".scales")]:
        name = key[: -len(".scales")]
        quantized[name] = (raw.pop(name), raw.pop(key), raw.pop(name + ".biases"))
for key in list(raw.keys()):
    weights[key] = raw.pop(key).astype(dtype)
    mx.eval(weights[key])
del raw

lora = {}
if use_lora and os.path.isdir(os.path.join(snapshot, "linear_spec_lora")):
    adapter = mx.load(os.path.join(snapshot, "linear_spec_lora", "adapter_model.safetensors"))
    adapter_config = json.load(open(os.path.join(snapshot, "linear_spec_lora", "adapter_config.json")))
    factor = adapter_config["lora_alpha"] / adapter_config["r"]
    for i in range(layers):
        prefix = f"base_model.model.encoder.layers.{i}.self_attn.o_proj"
        lora[i] = (adapter[f"{prefix}.lora_A.weight"].astype(dtype), (adapter[f"{prefix}.lora_B.weight"] * factor).astype(dtype))
    mx.eval(lora)

if "q4" in flags and not prepared:
    for i in lora:
        key = f"encoder.layers.{i}.self_attn.o_proj.weight"
        down, up = lora[i]
        quantized[key + ".draft"] = mx.quantize(weights[key] + up @ down, group_size=64, bits=4)
        mx.eval(quantized[key + ".draft"])
    for key in list(weights.keys()):
        if key.endswith("proj.weight") or key == "diffusion_head.weight":
            quantized[key] = mx.quantize(weights.pop(key), group_size=64, bits=4)
            mx.eval(quantized[key])


def w(name):
    return weights[name]


def lin(x, name):
    if name in quantized:
        return metal.qlinear(x, *quantized[name])
    return metal.linear(x, weights[name])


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
        mask = "causal"
    for i in range(layers):
        p = f"encoder.layers.{i}."
        h = mx.fast.rms_norm(x, w(p + "input_layernorm.weight"), eps)
        q = lin(h, p + "self_attn.q_proj.weight").reshape(1, n, heads, head_dim).transpose(0, 2, 1, 3)
        k = lin(h, p + "self_attn.k_proj.weight").reshape(1, n, kv_heads, head_dim).transpose(0, 2, 1, 3)
        v = lin(h, p + "self_attn.v_proj.weight").reshape(1, n, kv_heads, head_dim).transpose(0, 2, 1, 3)
        q = rope(q, offset=start)
        k = rope(k, offset=start)
        cache.keys[i][:, :, start : start + n, :] = k
        cache.values[i][:, :, start : start + n, :] = v
        keys = cache.keys[i][:, :, : start + n, :]
        values = cache.values[i][:, :, : start + n, :]
        o = mx.fast.scaled_dot_product_attention(q, keys, values, scale=scale, mask=mask)
        o = o.transpose(0, 2, 1, 3).reshape(n, heads * head_dim)
        if drafting and use_lora and p + "self_attn.o_proj.weight.draft" in quantized:
            a = lin(o, p + "self_attn.o_proj.weight.draft")
        else:
            a = lin(o, p + "self_attn.o_proj.weight")
        if drafting and use_lora and p + "self_attn.o_proj.weight.draft" not in quantized:
            down, up = lora[i]
            a = a + (o @ down.T) @ up.T
        x = x + a
        h = mx.fast.rms_norm(x, w(p + "post_attention_layernorm.weight"), eps)
        g = lin(h, p + "mlp.gate_proj.weight")
        u = lin(h, p + "mlp.up_proj.weight")
        x = x + lin(nn_silu(g) * u, p + "mlp.down_proj.weight")
    if last_only:
        x = x[-1:]
    x = mx.fast.rms_norm(x, w("encoder.norm.weight"), eps)
    return lin(x, "diffusion_head.weight")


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


def spec_stream(prompt):
    cache = Cache(len(prompt) + new_tokens + 4 * block_length + 64)
    token = prefill(prompt, cache)
    yield [token], 1
    count = 1
    if token == eos_id:
        return
    while count < new_tokens:
        block = [token] + [mask_id] * (block_length - 1)
        draft = mx.argmax(forward(mx.array(block), cache, False, True), axis=-1).tolist()
        block = [token] + draft[1:]
        verify = mx.argmax(forward(mx.array(block), cache, True, False), axis=-1).tolist()
        accepted = 1
        while accepted < block_length and verify[accepted - 1] == block[accepted]:
            accepted += 1
        taken = verify[:accepted]
        stats.append(accepted)
        cache.length += accepted
        token = taken[-1]
        if eos_id in taken:
            yield taken[: taken.index(eos_id) + 1], 2
            return
        count += len(taken)
        yield taken, 2


def spec_generate(prompt):
    out = []
    passes = 0
    for tokens, cost in spec_stream(prompt):
        out.extend(tokens)
        passes += cost
    return out, passes


def check():
    ref = np.load(os.path.join(here, "dump.npz"))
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


if mode == "save":
    os.makedirs(question, exist_ok=True)
    tensors = dict(weights)
    for name, (q, s, b) in quantized.items():
        tensors[name] = q
        tensors[name + ".scales"] = s
        tensors[name + ".biases"] = b
    mx.save_safetensors(os.path.join(question, "model.safetensors"), tensors)
    for name in ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja"]:
        if os.path.exists(os.path.join(snapshot, name)):
            shutil.copy(os.path.join(snapshot, name), question)
    if not quantized and use_lora:
        shutil.copytree(os.path.join(snapshot, "linear_spec_lora"), os.path.join(question, "linear_spec_lora"), dirs_exist_ok=True)
    json.dump({"bits": 4 if quantized else 16, "group_size": 64, "source": "nvidia/Nemotron-Labs-Diffusion-8B"}, open(os.path.join(question, "mlx.json"), "w"), indent=2)
    print("saved", question)
    sys.exit()
if mode == "check":
    check()
    sys.exit()
if mode == "time":
    timing()
    sys.exit()

tokenizer = AutoTokenizer.from_pretrained(snapshot)
generate = ar_generate if mode == "ar" else spec_generate


def encode(question):
    text = tokenizer.apply_chat_template([{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True)
    return tokenizer(text).input_ids


if mode == "chat":
    if not question:
        sys.exit('usage: spec.py chat "your question" [block] [plain] [nolora]')
    limit = new_tokens
    new_tokens = 16
    generate(encode("Hi"))
    new_tokens = limit
    stats.clear()
    out = []
    shown = ""
    passes = 0
    t0 = time.perf_counter()
    for tokens, cost in spec_stream(encode(question)):
        out.extend(t for t in tokens if t != eos_id)
        passes += cost
        text = tokenizer.decode(out)
        if not text.endswith("\ufffd"):
            print(text[len(shown):], end="", flush=True)
            shown = text
    seconds = time.perf_counter() - t0
    print(tokenizer.decode(out)[len(shown):])
    print(f"\n[{len(out)} tokens, {seconds:.1f} s, {len(out) / seconds:.1f} tok/s, {len(out) / passes:.2f} tokens/pass]")
    sys.exit()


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
name = os.path.join(here, f"spec-{mode}-{block_length}{'-plain' if not metal.enabled else ''}{'-nolora' if not use_lora else ''}{'-q4' if quantized else ''}.jsonl")
with open(name, "w") as f:
    for row in rows:
        f.write(json.dumps(row) + "\n")
if "one" in flags:
    print(rows[0]["answer"])
