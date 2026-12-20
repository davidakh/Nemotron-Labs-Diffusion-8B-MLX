import mlx.core as mx

enabled = True

scalar_source = """
    uint lane = thread_index_in_simdgroup;
    uint tid = thread_index_in_threadgroup;
    uint row0 = (threadgroup_position_in_grid.x * SG + simdgroup_index_in_threadgroup) * R;
    threadgroup T xs[WD * 256];
    float acc[R * WD];
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < R * WD; i++) acc[i] = 0.0f;
    for (int k0 = 0; k0 < IN; k0 += 256) {
        for (uint i = tid; i < WD * 256; i += SG * 32) xs[i] = x[(i / 256) * IN + k0 + (i % 256)];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float wv[R][8];
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < R; r++) {
            uint row = min(row0 + r, (uint)(OUT - 1));
            const device vec<T, 4>* p = (const device vec<T, 4>*)(weight + (ulong)row * IN + k0 + lane * 8);
            vec<T, 4> a = p[0];
            vec<T, 4> b = p[1];
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < 4; j++) { wv[r][j] = float(a[j]); wv[r][j + 4] = float(b[j]); }
        }
        _Pragma("clang loop unroll(full)")
        for (int w = 0; w < WD; w++) {
            const threadgroup vec<T, 4>* q = (const threadgroup vec<T, 4>*)(xs + w * 256 + lane * 8);
            vec<T, 4> c = q[0];
            vec<T, 4> d = q[1];
            float xv[8];
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < 4; j++) { xv[j] = float(c[j]); xv[j + 4] = float(d[j]); }
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < R; r++) {
                float s = 0.0f;
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 8; j++) s += wv[r][j] * xv[j];
                acc[r * WD + w] += s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < R; r++) {
        uint row = row0 + r;
        _Pragma("clang loop unroll(full)")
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
    _Pragma("clang loop unroll(full)")
    for (int t = 0; t < WD / 8; t++) acc[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const device half* wr = weight + (ulong)row0 * IN;
    for (int k0 = 0; k0 < IN; k0 += 256) {
        for (uint i = tid; i < WD * 256; i += SG * 32) xs[i] = x[(i / 256) * IN + k0 + (i % 256)];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)")
        for (int kk = 0; kk < 256; kk += 8) {
            simdgroup_half8x8 a;
            simdgroup_load(a, wr + k0 + kk, IN);
            _Pragma("clang loop unroll(full)")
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
    _Pragma("clang loop unroll(full)")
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



qmma_source = """
    uint lane = thread_index_in_simdgroup;
    uint sgid = simdgroup_index_in_threadgroup;
    constexpr int BK = 128;
    constexpr int TN = BN / 8;
    const int row_bytes = IN / 2;
    const int row_scales = IN / 64;
    short qid = lane / 4;
    short fm = (qid & 4) + ((lane / 2) % 4);
    short fn = (qid & 2) * 2 + (lane % 2) * 2;
    int y_col = threadgroup_position_in_grid.x * BN;
    const device uchar* wl = (const device uchar*)weight + (long)(y_col + fm) * row_bytes + 8 * fn;
    long s_off = (long)(y_col + fm) * row_scales + 16 * fn / 64;
    const device half* sp = scales + s_off;
    const device half* bp = biases + s_off;
    const device half* xp = x + (long)fn * IN + 16 * fm;
    bool live[TM][2];
    simdgroup_float8x8 C[TN][TM];
    _Pragma("clang loop unroll(full)")
    for (short mt = 0; mt < TM; mt++) {
        _Pragma("clang loop unroll(full)")
        for (short j = 0; j < 2; j++) live[mt][j] = 8 * mt + fn + j < WD;
        _Pragma("clang loop unroll(full)")
        for (short t = 0; t < TN; t++) C[t][mt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    for (int k = sgid * BK; k < IN; k += WK * BK) {
        half4 xs[TM][2][4];
        _Pragma("clang loop unroll(full)")
        for (short mt = 0; mt < TM; mt++)
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 2; j++) {
                const device half4* xr = (const device half4*)(xp + (8 * mt + j) * (long)IN + k);
                _Pragma("clang loop unroll(full)")
                for (short h = 0; h < 4; h++) xs[mt][j][h] = live[mt][j] ? xr[h] : half4(0.0h);
            }
        uint ws[TN][4];
        half sc[TN];
        half bs[TN];
        _Pragma("clang loop unroll(full)")
        for (short t = 0; t < TN; t++) {
            const device uchar* wt = wl + 8 * t * (long)row_bytes + k / 2;
            uint4 v = *(const device uint4*)wt;
            ws[t][0] = v.x; ws[t][1] = v.y; ws[t][2] = v.z; ws[t][3] = v.w;
            long si = 8 * t * (long)row_scales + k / 64;
            sc[t] = sp[si];
            bs[t] = bp[si];
        }
        _Pragma("clang loop unroll(full)")
        for (short g = 0; g < 4; g++) {
            simdgroup_half8x8 b[4][TM];
            _Pragma("clang loop unroll(full)")
            for (short i = 0; i < 4; i++) {
                short f = 4 * g + i;
                _Pragma("clang loop unroll(full)")
                for (short mt = 0; mt < TM; mt++) {
                    b[i][mt].thread_elements()[0] = xs[mt][0][f / 4][f % 4];
                    b[i][mt].thread_elements()[1] = xs[mt][1][f / 4][f % 4];
                }
            }
            _Pragma("clang loop unroll(full)")
            for (short t = 0; t < TN; t++) {
                uint lo = ws[t][g / 2];
                uint hi = ws[t][2 + g / 2];
                uint q = (g % 2) == 0 ? ((lo & 0xffffu) | (hi << 16)) : ((lo >> 16) | (hi & 0xffff0000u));
                _Pragma("clang loop unroll(full)")
                for (short i = 0; i < 4; i++) {
                    uint p = (q >> (4 * i)) & 0x000f000fu;
                    half2 v = as_type<half2>(p | 0x64006400u) - half2(1024.0h);
                    simdgroup_half8x8 a;
                    a.thread_elements()[0] = fma(v.x, sc[t], bs[t]);
                    a.thread_elements()[1] = fma(v.y, sc[t], bs[t]);
                    _Pragma("clang loop unroll(full)")
                    for (short mt = 0; mt < TM; mt++) simdgroup_multiply_accumulate(C[t][mt], a, b[i][mt], C[t][mt]);
                }
            }
        }
    }
    constexpr int tile = TN * TM * 2;
    threadgroup float Ps[WK * tile * 32];
    if (sgid > 0) {
        threadgroup float* p = Ps + (sgid - 1) * tile * 32 + lane;
        _Pragma("clang loop unroll(full)")
        for (short t = 0; t < TN; t++)
            _Pragma("clang loop unroll(full)")
            for (short mt = 0; mt < TM; mt++)
                _Pragma("clang loop unroll(full)")
                for (short j = 0; j < 2; j++) p[((t * TM + mt) * 2 + j) * 32] = C[t][mt].thread_elements()[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
        _Pragma("clang loop unroll(full)")
        for (int s = 0; s < WK - 1; s++) {
            const threadgroup float* p = Ps + s * tile * 32 + lane;
            _Pragma("clang loop unroll(full)")
            for (short t = 0; t < TN; t++)
                _Pragma("clang loop unroll(full)")
                for (short mt = 0; mt < TM; mt++)
                    _Pragma("clang loop unroll(full)")
                    for (short j = 0; j < 2; j++) C[t][mt].thread_elements()[j] += p[((t * TM + mt) * 2 + j) * 32];
        }
        _Pragma("clang loop unroll(full)")
        for (short mt = 0; mt < TM; mt++)
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 2; j++)
                if (live[mt][j]) {
                    device half* yr = y + (8 * mt + fn + j) * (long)OUT + y_col + fm;
                    _Pragma("clang loop unroll(full)")
                    for (short t = 0; t < TN; t++) yr[8 * t] = half(C[t][mt].thread_elements()[j]);
                }
    }
"""

qmma = mx.fast.metal_kernel(name="qmma", input_names=["x", "weight", "scales", "biases"], output_names=["y"], source=qmma_source)

qmma_default = (4, 16)
qmma_config = {(4096, 4096): (8, 8), (1024, 4096): (4, 8), (14336, 4096): (4, 16), (4096, 14336): (8, 8)}


def qlinear(x, weight, scales, biases):
    n, k = x.shape
    out = weight.shape[0]
    split, rows = qmma_config.get((out, k), qmma_default)
    if not enabled or n == 1 or n > 16 or k % (128 * split) or out % rows or x.dtype != mx.float16:
        return mx.quantized_matmul(x, weight, scales, biases, transpose=True, group_size=64, bits=4)
    return qmma(
        inputs=[x, weight, scales, biases],
        template=[("WD", n), ("IN", k), ("OUT", out), ("WK", split), ("BN", rows), ("TM", 1 if n <= 8 else 2)],
        grid=(out // rows * 32 * split, 1, 1),
        threadgroup=(32 * split, 1, 1),
        output_shapes=[(n, out)],
        output_dtypes=[mx.float16],
    )[0]
