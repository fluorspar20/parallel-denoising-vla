// Profiling driver for nsys (not a test; scripts/run_tests.sh skips it).
// Runs `iters` network calls in eager or graph mode. Only those calls are
// recorded: the profiler is switched on with cudaProfilerStart/Stop, so loading
// weights and warm-up stay out of the report.
//
// Usage: ./build/bench_forward [data_dir] [eager|graph] [iters] [W] [fp32|bf16]
// Normally run via scripts/profile_nsys.sh.

#include <cuda_profiler_api.h>

#include <algorithm>
#include <cstring>
#include <string>

#include "common.cuh"
#include "model/model.cuh"

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "data/small";
    const std::string mode = argc > 2 ? argv[2] : "eager";
    const int iters = argc > 3 ? std::atoi(argv[3]) : 20;
    const int W = argc > 4 ? std::atoi(argv[4]) : 1;
    const std::string prec = argc > 5 ? argv[5] : "fp32";
    if (mode != "eager" && mode != "graph") {
        std::fprintf(stderr, "mode must be eager or graph\n");
        return 1;
    }
    print_device_info();
    const Dataset ds(dir);
    Model m(ds);
    m.prec = prec == "bf16" ? Precision::BF16 : Precision::FP32;
    const ModelConfig& c = m.c;
    Workspace ws(c, std::max(W, 1));
    const int n = c.H * c.A;

    cudaStream_t s;
    CUDA_CHECK(cudaStreamCreate(&s));
    DeviceBuffer xin(size_t(W) * n), vout(size_t(W) * n), temb(size_t(W) * c.D);
    fill_uniform(xin.ptr, xin.n, 1);
    fill_uniform(temb.ptr, temb.n, 2);
    auto issue = [&] { forward(m, ws, xin.ptr, temb.ptr, vout.ptr, W, nullptr, s); };

    CudaGraph g;
    issue();                                    // warm-up (cuBLAS picks its kernels here)
    if (mode == "graph") g.capture(s, issue);
    CUDA_CHECK(cudaDeviceSynchronize());

    GpuTimer t;
    CUDA_CHECK(cudaProfilerStart());
    t.start(s);
    for (int i = 0; i < iters; ++i) {
        if (mode == "graph") g.launch(s);
        else issue();
    }
    const float ms = t.stop_ms(s);
    CUDA_CHECK(cudaProfilerStop());

    std::printf("mode=%s prec=%s W=%d iters=%d: %.1f us per call (wall time on the GPU clock)\n",
                mode.c_str(), precision_name(m.prec), W, iters, 1000.f * ms / iters);
    std::printf("Compare with the kernel-time total in the nsys report / %d: the difference "
                "is time the GPU sat idle between kernels.\n", iters);
    CUDA_CHECK(cudaStreamDestroy(s));
    return 0;
}
