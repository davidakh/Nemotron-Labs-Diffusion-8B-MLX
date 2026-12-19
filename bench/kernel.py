import sys
import time
import statistics
import mlx.core as mx

bandwidth = float(sys.argv[1]) if len(sys.argv) > 1 else 400.0
layers = int(sys.argv[2]) if len(sys.argv) > 2 else 36
widths = [1, 2, 4, 8, 16, 32]
repeats = 10

hidden = 4096
q_dim = 32 * 128
kv_dim = 8 * 128
inter = 12288
vocab = 151936

shapes = [
    (q_dim, hidden),
    (kv_dim, hidden),
    (kv_dim, hidden),
    (hidden, q_dim),
    (inter, hidden),
    (inter, hidden),
    (hidden, inter),
]

weights = []
for _ in range(layers):
    layer = [mx.random.normal(s).astype(mx.bfloat16) for s in shapes]
    mx.eval(layer)
    weights.append(layer)
head = mx.random.normal((vocab, hidden)).astype(mx.bfloat16)
mx.eval(head)

layer_bytes = sum(o * i for o, i in shapes) * 2
total_bytes = layer_bytes * layers + vocab * hidden * 2
floor_ms = total_bytes / (bandwidth * 1e9) * 1000


def step(w):
    x = mx.random.normal((w, hidden)).astype(mx.bfloat16)
    y = mx.random.normal((w, inter)).astype(mx.bfloat16)
    mx.eval(x, y)
    outs = []
    for layer in weights:
        for weight in layer:
            src = y if weight.shape[1] == inter else x
            outs.append(src @ weight.T)
    outs.append(x @ head.T)
    t0 = time.perf_counter()
    mx.eval(outs)
    return (time.perf_counter() - t0) * 1000


for _ in range(3):
    step(8)

print(f"layers={layers} weights={total_bytes / 1e9:.2f} GB bandwidth={bandwidth:.0f} GB/s")
print(f"memory-bandwidth floor per pass: {floor_ms:.1f} ms")
print(f"{'width':>6} {'ms/pass':>9} {'ms/token':>9} {'vs width 1':>11} {'GB/s':>7} {'vs floor':>9}")

base = None
for w in widths:
    ms = statistics.median(step(w) for _ in range(repeats))
    if base is None:
        base = ms
    print(f"{w:>6} {ms:>9.1f} {ms / w:>9.2f} {ms / base:>10.2f}x {total_bytes / ms / 1e6:>7.0f} {ms / floor_ms:>8.2f}x")
