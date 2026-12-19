"""Custom Metal Kernal"""

import sys
import time
import statistics
import mlx.core as mx

bandwidth = float(sys.argv[1]) if len(sys.argv) > 1 else 400.0
layers = int(sys.argv[2]) if len(sys.argv) > 2 else 36
variants = sys.argv[3].split(",") if len(sys.argv) > 3 else ["mlx", "skinny", "q4"]
widths = [1, 2, 4, 8, 16, 32]
repeats = 10
group = 64
groups_per_tg = int(sys.argv[4]) if len(sys.argv) > 4 else 8
rows_per_group = int(sys.argv[5]) if len(sys.argv) > 5 else 2
mma_groups = int(sys.argv[6]) if len(sys.argv) > 6 else 8
dtype = mx.float16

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

source = """
    uint lane = thread_index_in_simdgroup;
    uint tid = thread_index_in_threadgroup;
    uint row0 = (threadgroup_position_in_grid.x * SG + simdgroup_index_in_threadgroup) * R;
    threadgroup T xs[WD * 256];
    float acc[R * WD];
    for (int i = 0; i < R * WD; i++) acc[i] = 0.0f;
    for (int k0 = 0; k0 < IN; k0 += 256) {
        for (uint i = tid; i < WD * 256; i += SG * 32) xs[i] = x[(i / 256) * IN + k0 + (i % 256)];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float wv[R][8];
        for (int r = 0; r < R; r++) {
            uint row = min(row0 + r, (uint)(OUT - 1));
            const device vec<T, 4>* p = (const device vec<T, 4>*)(weight + (ulong)row * IN + k0 + lane * 8);
            vec<T, 4> a = p[0];
            vec<T, 4> b = p[1];
            for (int j = 0; j < 4; j++) { wv[r][j] = float(a[j]); wv[r][j + 4] = float(b[j]); }
        }
        for (int w = 0; w < WD; w++) {
            const threadgroup vec<T, 4>* q = (const threadgroup vec<T, 4>*)(xs + w * 256 + lane * 8);
            vec<T, 4> c = q[0];
            vec<T, 4> d = q[1];
            float xv[8];
            for (int j = 0; j < 4; j++) { xv[j] = float(c[j]); xv[j + 4] = float(d[j]); }
            for (int r = 0; r < R; r++) {
                float s = 0.0f;
                for (int j = 0; j < 8; j++) s += wv[r][j] * xv[j];
                acc[r * WD + w] += s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int r = 0; r < R; r++) {
        uint row = row0 + r;
        for (int w = 0; w < WD; w++) {
            float t = simd_sum(acc[r * WD + w]);
            if (lane == 0 && row < OUT) y[w * OUT + row] = T(t);
        }
    }
"""

mma_source = """
    uint tid = thread_index_in_threadgroup;
    uint row0 = (threadgroup_position_in_grid.x * SG + simdgroup_index_in_threadgroup) * 8;
    threadgroup half xs[WD * 256];
    simdgroup_float8x8 acc[WD / 8];
    for (int t = 0; t < WD / 8; t++) acc[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const device half* wr = weight + (ulong)row0 * IN;
    for (int k0 = 0; k0 < IN; k0 += 256) {
        for (uint i = tid; i < WD * 256; i += SG * 32) xs[i] = x[(i / 256) * IN + k0 + (i % 256)];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < 256; kk += 8) {
            simdgroup_half8x8 a;
            simdgroup_load(a, wr + k0 + kk, IN);
            for (int t = 0; t < WD / 8; t++) {
                simdgroup_half8x8 b;
                simdgroup_load(b, xs + t * 8 * 256 + kk, 256, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[t], a, b, acc[t]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int t = 0; t < WD / 8; t++) simdgroup_store(acc[t], y + t * 8 * OUT + row0, OUT, ulong2(0, 0), true);
"""

kernel = mx.fast.metal_kernel(name="skinny", input_names=["x", "weight"], output_names=["y"], source=source)
mma = mx.fast.metal_kernel(name="mma", input_names=["x", "weight"], output_names=["y"], source=mma_source)


def skinny(x, weight):
    w, k = x.shape
    if w >= 8:
        out = weight.shape[0]
        tgs = out // (8 * mma_groups)
        return mma(
            inputs=[x, weight],
            template=[("WD", w), ("IN", k), ("OUT", out), ("SG", mma_groups)],
            grid=(tgs * 32 * mma_groups, 1, 1),
            threadgroup=(32 * mma_groups, 1, 1),
            output_shapes=[(w, out)],
            output_dtypes=[mx.float32],
        )[0]
    out = weight.shape[0]
    rows = groups_per_tg * rows_per_group
    tgs = (out + rows - 1) // rows
    return kernel(
        inputs=[x, weight],
        template=[("T", dtype), ("WD", w), ("IN", k), ("OUT", out), ("SG", groups_per_tg), ("R", rows_per_group)],
        grid=(tgs * 32 * groups_per_tg, 1, 1),
        threadgroup=(32 * groups_per_tg, 1, 1),
        output_shapes=[(w, out)],
        output_dtypes=[dtype],
    )[0]


weights = []
for _ in range(layers):
    layer = [mx.random.normal(s).astype(dtype) for s in shapes]
    mx.eval(layer)
    weights.append(layer)
head = mx.random.normal((vocab, hidden)).astype(dtype)
mx.eval(head)
mats = [m for layer in weights for m in layer] + [head]
params = sum(m.size for m in mats)

quant = []
if "q4" in variants:
    for m in mats:
        q = mx.quantize(m, group_size=group, bits=4)
        mx.eval(q)
        quant.append(q)

for w in [1, 4, 16, 32]:
    for weight in [mats[0], mats[6]]:
        x = mx.random.normal((w, weight.shape[1])).astype(dtype)
        ref = (x @ weight.T).astype(mx.float32)
        err = mx.abs(skinny(x, weight).astype(mx.float32) - ref).max() / mx.abs(ref).max()
        assert err.item() < 2e-2, f"skinny mismatch width={w} err={err.item()}"
print("skinny kernel matches x @ W.T")


def matmul(variant, src, i):
    if variant == "mlx":
        return src @ mats[i].T
    if variant == "skinny":
        return skinny(src, mats[i])
    wq, scales, biases = quant[i]
    return mx.quantized_matmul(src, wq, scales, biases, transpose=True, group_size=group, bits=4)


def step(variant, w):
    x = mx.random.normal((w, hidden)).astype(dtype)
    y = mx.random.normal((w, inter)).astype(dtype)
    mx.eval(x, y)
    outs = [matmul(variant, y if m.shape[1] == inter else x, i) for i, m in enumerate(mats)]
    t0 = time.perf_counter()
    mx.eval(outs)
    return (time.perf_counter() - t0) * 1000


for variant in variants:
    total_bytes = params * (0.5 + 4 / group) if variant == "q4" else params * 2
    floor_ms = total_bytes / (bandwidth * 1e9) * 1000
    for _ in range(3):
        step(variant, 8)
    print()
    print(f"variant={variant} layers={layers} weights={total_bytes / 1e9:.2f} GB bandwidth={bandwidth:.0f} GB/s")
    print(f"memory-bandwidth floor per pass: {floor_ms:.1f} ms")
    print(f"{'width':>6} {'ms/pass':>9} {'ms/token':>9} {'vs width 1':>11} {'GB/s':>7} {'vs floor':>9}")
    base = None
    for w in widths:
        ms = statistics.median(step(variant, w) for _ in range(repeats))
        if base is None:
            base = ms
        print(f"{w:>6} {ms:>9.1f} {ms / w:>9.2f} {ms / base:>10.2f}x {total_bytes / ms / 1e6:>7.0f} {ms / floor_ms:>8.2f}x")
