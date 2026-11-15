// First CUDA test: replay the Euler updates x_{k+1} = x_k + dt * v_k on the GPU,
// using the velocities PyTorch saved (ref.vs), and check every x_{k+1} against
// PyTorch's trajectory (ref.xs). Also measures the cost of one tiny kernel launch.
//
// Usage: ./build/test_axpy [data_dir]      (default data/tiny)

#include <string>
#include <vector>

#include "common.cuh"
#include "kernels/axpy.cuh"

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "data/tiny";
    print_device_info();
    std::printf("data: %s\n", dir.c_str());

    Dataset ds(dir);
    const int d = ds.config_int("num_steps");
    const HostTensor xs = ds.load("ref.xs");   // [d+1, H, A]
    const HostTensor vs = ds.load("ref.vs");   // [d,   H, A]
    const int n = int(xs.shape[1] * xs.shape[2]);   // H*A numbers per step
    const float dt = -1.0f / d;

    // 1. Copy inputs to the GPU.
    DeviceBuffer x(n);
    x.upload(xs.data.data(), n);               // x_0 = noise (first slice of xs)
    DeviceBuffer v_all(vs.data);               // all d velocities, back to back

    // 2. Run d Euler steps on the GPU, checking each result.
    bool ok = true;
    std::printf("Euler steps (tolerance 1e-5 relative):\n");
    for (int k = 0; k < d; ++k) {
        // velocity k starts k*n floats into v_all: pointer arithmetic on GPU memory
        axpy(x.ptr, v_all.ptr + size_t(k) * n, dt, n);
        const std::vector<float> got = x.download();   // copy back (also waits for GPU)
        ok &= compare("x_" + std::to_string(k + 1), got.data(),
                      xs.data.data() + size_t(k + 1) * n, n, 1e-5).ok;
    }

    // 3. Timing: launch the same tiny kernel many times. With only H*A elements,
    //    the work is trivial, so this mostly measures per-launch overhead.
    const int iters = 1000;
    axpy(x.ptr, v_all.ptr, 0.0f, n);           // warm-up launch (first launch is slow)
    GpuTimer timer;
    timer.start();
    for (int i = 0; i < iters; ++i) axpy(x.ptr, v_all.ptr, 0.0f, n);
    const float ms = timer.stop_ms();
    std::printf("timing: axpy on %d floats = %.2f us per launch (avg of %d)\n",
                n, 1000.0f * ms / iters, iters);

    std::printf("%s\n", ok ? "ALL PASS" : "SOME FAILED");
    return ok ? 0 : 1;
}
