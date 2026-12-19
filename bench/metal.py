import mlx.core as mx

enabled = True

scalar_source = """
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
    threadgroup float outs[SG * WD * 8];
    uint base = simdgroup_index_in_threadgroup * WD * 8;
    for (int t = 0; t < WD / 8; t++) simdgroup_store(acc[t], outs + base + t * 64, 8, ulong2(0, 0), true);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = thread_index_in_simdgroup; i < WD * 8; i += 32) {
        uint w = (i / 64) * 8 + (i % 64) / 8;
        y[w * OUT + row0 + i % 8] = half(outs[base + i]);
    }
"""

scalar = mx.fast.metal_kernel(name="scalar", input_names=["x", "weight"], output_names=["y"], source=scalar_source)
mma = mx.fast.metal_kernel(name="mma", input_names=["x", "weight"], output_names=["y"], source=mma_source)

scalar_groups = 8
scalar_rows = 2
mma_groups = 8


def linear(x, weight):
    n, k = x.shape
    out = weight.shape[0]
    if not enabled or n > 16 or k % 256 or x.dtype != mx.float16:
        return x @ weight.T
    if n <= 4:
        rows = scalar_groups * scalar_rows
        return scalar(
            inputs=[x, weight],
            template=[("T", mx.float16), ("WD", n), ("IN", k), ("OUT", out), ("SG", scalar_groups), ("R", scalar_rows)],
            grid=((out + rows - 1) // rows * 32 * scalar_groups, 1, 1),
            threadgroup=(32 * scalar_groups, 1, 1),
            output_shapes=[(n, out)],
            output_dtypes=[mx.float16],
        )[0]
    width = 8 if n <= 8 else 16
    if out % (8 * mma_groups) or k > 8192:
        return x @ weight.T
    if width != n:
        x = mx.concatenate([x, mx.zeros((width - n, k), dtype=x.dtype)])
    y = mma(
        inputs=[x, weight],
        template=[("WD", width), ("IN", k), ("OUT", out), ("SG", mma_groups)],
        grid=(out // (8 * mma_groups) * 32 * mma_groups, 1, 1),
        threadgroup=(32 * mma_groups, 1, 1),
        output_shapes=[(width, out)],
        output_dtypes=[mx.float16],
    )[0]
    return y if width == n else y[:n]
