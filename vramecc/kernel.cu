// Checksums of many blocks of up to 4 KiB, one warp of 32 threads per block, read in place.
// For a block of 32-bit words w_i (i = 1..n) they are  sum w_i, sum i*w_i, sum i*i*w_i.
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

// A stretch of memory that is cut into blocks. The table of regions lies in the memory under test, so an entry is used
// only if it matches its seal: a flipped bit must not turn into a wild read. The same formula is in cuda.py.
struct Region {
    u64 addr, bytes, first, seal;  // first: number of its first block
    __device__ bool valid() const {
        return seal == (addr * 0x9E3779B97F4A7C15ull ^ bytes * 0xC2B2AE3D27D4EB4Full ^ first * 0x165667B19E3779F9ull);
    }
};

// Sums of the block at address a. Afterwards lane 0 holds the result. All 32 lanes must call it together.
__device__ __forceinline__ Sums block_sums(u64 a, unsigned bytes, unsigned lane)
{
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
    return s;
}

// Address and size of block b; false if the table is damaged.
__device__ __forceinline__ bool find(const Region *table, unsigned count, unsigned b, u64 &a, unsigned &bytes)
{
    unsigned low = 0, high = count - 1;
    while (low < high) {
        unsigned middle = (low + high + 1) / 2;
        if (table[middle].first <= b) low = middle;
        else high = middle - 1;
    }
    const Region g = table[low];
    u64 start = (b - g.first) * 4096;  // huge if a damaged table led to the wrong region
    if (!g.valid() || b < g.first || start >= g.bytes) return false;
    a = g.addr + start;
    bytes = g.bytes - start < 4096 ? (unsigned)(g.bytes - start) : 4096u;
    return true;
}

// Sums of n blocks: out[3b..3b+2]. With rows = 0 the regions are cut into blocks of 4 KiB, one region after the other.
// Otherwise every region gives `rows` blocks of `size` bytes from byte `skip` on, and b counts across the regions first.
extern "C" __global__ void vramecc_sums(const Region *table, unsigned count, unsigned n, s64 *out, unsigned rows,
                                        unsigned size, u64 skip)
{
    unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned b = t / 32, lane = t % 32;  // the whole warp returns or continues together
    if (b >= n) return;
    u64 a;
    unsigned bytes;
    bool valid;
    if (rows) {
        const Region g = table[b % count];
        u64 start = skip + (u64)(b / count) * size;
        a = g.addr + start;
        bytes = size;
        valid = g.valid() && size <= 4096 && start + size <= g.bytes;
    } else {
        valid = find(table, count, b, a, bytes);
    }
    Sums s = {0x7fffffffffffffffLL, 0x7fffffffffffffffLL, 0x7fffffffffffffffLL};  // never the sums of a block
    if (valid) s = block_sums(a, bytes, lane);
    if (lane == 0) {
        out[3 * b] = s.s0;
        out[3 * b + 1] = s.s1;
        out[3 * b + 2] = s.s2;
    }
}

// Compare n blocks with their sums in ref, which lies in the memory of the host.
// result[0]: number of equal blocks; result[1]: n - b for the first block b that differs, or 0.
extern "C" __global__ void vramecc_compare(const Region *table, unsigned count, unsigned n, const s64 *ref,
                                           unsigned *result)
{
    unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned b = t / 32, lane = t % 32;
    if (b >= n) return;
    u64 a;
    unsigned bytes;
    bool equal = find(table, count, b, a, bytes);
    if (equal) {
        Sums s = block_sums(a, bytes, lane);
        equal = lane == 0 && s.s0 == ref[3 * b] && s.s1 == ref[3 * b + 1] && s.s2 == ref[3 * b + 2];
    }
    if (lane == 0) {
        if (equal) atomicAdd(result, 1u);
        else atomicMax(result + 1, n - b);
    }
}
