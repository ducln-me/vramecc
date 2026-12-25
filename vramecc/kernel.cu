// Checksums of many blocks of up to 4 KiB, one warp of 32 threads per block, read in place.
// For block b with 32-bit words w_i (i = 1..n):  out[3b..3b+2] = sum w_i, sum i*w_i, sum i*i*w_i.
// A last word that the block does not fill is padded with zero bytes. Build: tools/build_ptx.py
typedef long long s64;
typedef unsigned long long u64;

struct Sums {
    s64 s0, s1, s2;
    __device__ void add(int w, int i) {
        s64 v = w;
        s0 += v;
        s1 += v * i;
        s2 += v * (i * i);  // i <= 1024, so i * i fits an int and |s2| < 2^61
    }
};

extern "C" __global__ void vramecc_sums(const u64 *addr, const unsigned *len, s64 *out, unsigned n, u64 lo, u64 hi)
{
    unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned b = t / 32, lane = t % 32;  // the whole warp returns or continues together
    if (b >= n) return;
    u64 a = addr[b];
    unsigned bytes = len[b];
    // A flipped bit in the block table must not turn into a wild read.
    if (a < lo || a + bytes > hi || bytes > 4096) {
        if (lane == 0) out[3 * b] = out[3 * b + 1] = out[3 * b + 2] = 0x7fffffffffffffffLL;
        return;
    }
    Sums s = {0, 0, 0};
    int i = 0, words = bytes / 4;
    if ((a & 15) == 0) {
        // Neighbouring lanes read neighbouring 16 bytes, so each step is one 512-byte burst.
        const int4 *p = (const int4 *)a;
        int quads = words / 4;
        for (int q = lane; q < quads; q += 32) {
            int4 v = p[q];
            s.add(v.x, 4 * q + 1);
            s.add(v.y, 4 * q + 2);
            s.add(v.z, 4 * q + 3);
            s.add(v.w, 4 * q + 4);
        }
        i = quads * 4;
    }
    if (lane == 0) {  // what is left, or a whole block that does not start on a 16-byte boundary
        if ((a & 3) == 0) {
            for (; i < words; ++i) s.add(((const int *)a)[i], i + 1);
        }
        const unsigned char *c = (const unsigned char *)a;
        for (; i * 4 < (int)bytes; ++i) {
            unsigned w = 0;
            for (unsigned k = 0; k < 4 && i * 4 + k < bytes; ++k) w |= (unsigned)c[i * 4 + k] << (8 * k);
            s.add((int)w, i + 1);
        }
    }
    for (int offset = 16; offset; offset /= 2) {
        s.s0 += __shfl_down_sync(0xffffffffu, s.s0, offset);
        s.s1 += __shfl_down_sync(0xffffffffu, s.s1, offset);
        s.s2 += __shfl_down_sync(0xffffffffu, s.s2, offset);
    }
    if (lane == 0) {
        out[3 * b] = s.s0;
        out[3 * b + 1] = s.s1;
        out[3 * b + 2] = s.s2;
    }
}
