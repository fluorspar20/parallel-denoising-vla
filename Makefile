# Build the CUDA tests.   make            -> build/test_*
#                         make ARCH=sm_80 (if the GPU is not Ada)
NVCC ?= nvcc
# RTX 4000 Ada = Ada Lovelace = compute capability 8.9
ARCH ?= sm_89
NVCCFLAGS ?= -O3 -std=c++17 -arch=$(ARCH) -lineinfo -Icuda
LDLIBS ?= -lcublas

BUILD   := build
HEADERS := $(wildcard cuda/*.cuh cuda/*.h cuda/kernels/*.cuh cuda/model/*.cuh)
TESTS   := $(patsubst cuda/tests/%.cu,$(BUILD)/%,$(wildcard cuda/tests/*.cu))

all: $(TESTS)

$(BUILD)/%: cuda/tests/%.cu $(HEADERS)
	@mkdir -p $(BUILD)
	$(NVCC) $(NVCCFLAGS) $< -o $@ $(LDLIBS)

# ---------------------------------------------------------------------------
# OpenMP CPU baseline (no GPU needed):  make cpu  -> build/cpu/test_picard_cpu{,_novec}
# Kept out of `all` and of build/test_* so scripts/run_tests.sh (GPU job) skips it.
#   test_picard_cpu         vectorised (omp simd) + OpenMP
#   test_picard_cpu_novec   scalar: SIMD pragmas off and compiler vectorisation off
# Linux/Euler: g++ -fopenmp. macOS: Apple clang + Homebrew libomp (brew install libomp).
# `make cpu-vecreport` writes the compiler's vectorisation report to build/cpu/.
# ---------------------------------------------------------------------------
CPU_CXX      ?= g++
CPU_CXXFLAGS ?= -O3 -std=c++17 -march=native -Icuda -Icpu
NOVEC_FLAGS  := -DPICARD_NO_SIMD -fno-tree-vectorize -fno-tree-slp-vectorize
ifeq ($(shell uname),Darwin)
LIBOMP   := $(shell brew --prefix libomp 2>/dev/null)
OMPFLAGS ?= -Xpreprocessor -fopenmp -I$(LIBOMP)/include
OMPLIBS  ?= -L$(LIBOMP)/lib -lomp
VECREPORT ?= -Rpass=loop-vectorize -Rpass-missed=loop-vectorize
else
OMPFLAGS ?= -fopenmp
OMPLIBS  ?=
VECREPORT ?= -fopt-info-vec-all
endif

CPU_BUILD   := $(BUILD)/cpu
CPU_DEPS    := cpu/test_picard_cpu.cpp cpu/picard_cpu.h cuda/host_data.h cuda/picard_ref.cuh

cpu: $(CPU_BUILD)/test_picard_cpu $(CPU_BUILD)/test_picard_cpu_novec

$(CPU_BUILD)/test_picard_cpu: $(CPU_DEPS)
	@mkdir -p $(CPU_BUILD)
	$(CPU_CXX) $(CPU_CXXFLAGS) $(OMPFLAGS) $< -o $@ $(OMPLIBS)

$(CPU_BUILD)/test_picard_cpu_novec: $(CPU_DEPS)
	@mkdir -p $(CPU_BUILD)
	$(CPU_CXX) $(CPU_CXXFLAGS) $(NOVEC_FLAGS) $(OMPFLAGS) $< -o $@ $(OMPLIBS)

cpu-vecreport: $(CPU_DEPS)
	@mkdir -p $(CPU_BUILD)
	$(CPU_CXX) $(CPU_CXXFLAGS) $(OMPFLAGS) $(VECREPORT) -c $< -o $(CPU_BUILD)/vecreport.o \
		2> $(CPU_BUILD)/vec_report.txt
	@grep -E "picard_cpu.h" $(CPU_BUILD)/vec_report.txt | sort -u > $(CPU_BUILD)/vec_report_kernels.txt || true
	@echo "full report: $(CPU_BUILD)/vec_report.txt; kernel lines: $(CPU_BUILD)/vec_report_kernels.txt"

clean:
	rm -rf $(BUILD)

.PHONY: all clean cpu cpu-vecreport
