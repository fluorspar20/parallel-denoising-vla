// Driver for Nsight Compute (ncu): launches each attention kernel ONCE per case
// on random data, so ncu can study each launch in depth (it replays a kernel
// many times to read all its hardware counters). Not a test; run via
// scripts/profile_ncu.sh.
//
// The program prints each launch in order; ncu IDs follow that order. v3a
// launches two kernels when it splits the keys (main + merge), so each v3a
// line covers one or two IDs (the merge kernel is attention_merge_kernel).

#include <string>

#include "common.cuh"
#include "kernels/attention.cuh"

struct Case { const char* name; int W, H, NH, HD, P; bool naive, flash, flash2, v3a, v3b; };

int main() {
    print_device_info();
    const Case cases[] = {
        {"our model, W=1", 1, 50, 8, 64, 128, true, true, true, true, true},
        {"our model, W=4", 4, 50, 8, 64, 128, false, true, true, true, true},
        {"our model, W=16", 16, 50, 8, 64, 128, false, false, true, true, true},
        {"pi0 heads, W=1", 1, 50, 8, 256, 816, false, true, true, true, false},
    };
    int id = 0;
    for (const Case& c : cases) {
        const size_t rows = size_t(c.W) * c.H;
        DeviceBuffer q(rows * c.NH * c.HD), k(rows * c.HD), v(rows * c.HD),
            pk(size_t(c.P) * c.HD), pv(size_t(c.P) * c.HD), o(rows * c.NH * c.HD);
        fill_uniform(q.ptr, q.n, 1);
        fill_uniform(k.ptr, k.n, 2);
        fill_uniform(v.ptr, v.n, 3);
        fill_uniform(pk.ptr, pk.n, 4);
        fill_uniform(pv.ptr, pv.n, 5);
        auto run = [&](const char* kname, auto fn) {
            fn(q.ptr, k.ptr, v.ptr, pk.ptr, pv.ptr, o.ptr, c.W, c.H, c.NH, c.HD, c.P, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::printf("  launch %d: %-7s %s\n", id++, kname, c.name);
        };
        if (c.naive) run("naive", attention_naive);
        if (c.flash) run("flash", attention_flash);
        if (c.flash2) run("flash2", attention_flash2);
        if (c.v3a) run("v3a", attention_v3a);
        if (c.v3b) run("v3b", attention_v3b);
    }
    return 0;
}
