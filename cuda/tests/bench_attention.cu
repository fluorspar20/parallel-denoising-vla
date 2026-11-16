// Driver for Nsight Compute (ncu): launches each attention kernel ONCE per case
// on random data, so ncu can study each launch in depth (it replays a kernel
// many times to read all its hardware counters). Not a test; run via
// scripts/profile_ncu.sh.
//
// Launch order (ncu IDs follow it):
//   0 naive   our model, W=1        1 flash  our model, W=1      2 flash2 our model, W=1
//   3 flash   our model, W=4        4 flash2 our model, W=4
//   5 flash2  our model, W=16
//   6 flash   pi0 heads, W=1        7 flash2 pi0 heads, W=1

#include <string>

#include "common.cuh"
#include "kernels/attention.cuh"

struct Case { const char* name; int W, H, NH, HD, P; bool naive, flash, flash2; };

int main() {
    print_device_info();
    const Case cases[] = {
        {"our model, W=1", 1, 50, 8, 64, 128, true, true, true},
        {"our model, W=4", 4, 50, 8, 64, 128, false, true, true},
        {"our model, W=16", 16, 50, 8, 64, 128, false, false, true},
        {"pi0 heads, W=1", 1, 50, 8, 256, 816, false, true, true},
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
    }
    return 0;
}
