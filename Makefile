# Build the CUDA tests.   make            -> build/test_*
#                         make ARCH=sm_80 (if the GPU is not Ada)
NVCC ?= nvcc
# RTX 4000 Ada = Ada Lovelace = compute capability 8.9
ARCH ?= sm_89
NVCCFLAGS ?= -O3 -std=c++17 -arch=$(ARCH) -lineinfo -Icuda
LDLIBS ?= -lcublas

BUILD   := build
HEADERS := $(wildcard cuda/*.cuh cuda/kernels/*.cuh cuda/model/*.cuh)
TESTS   := $(patsubst cuda/tests/%.cu,$(BUILD)/%,$(wildcard cuda/tests/*.cu))

all: $(TESTS)

$(BUILD)/%: cuda/tests/%.cu $(HEADERS)
	@mkdir -p $(BUILD)
	$(NVCC) $(NVCCFLAGS) $< -o $@ $(LDLIBS)

clean:
	rm -rf $(BUILD)

.PHONY: all clean
