# RTX 4000 Ada (instruction partition) = sm_89. Override: make ARCH=sm_80 (A100) / sm_90 (H100)
ARCH ?= sm_89
NVCC ?= nvcc
FLAGS = -O3 -std=c++17 -arch=$(ARCH) -lineinfo

all: baseline roofline

baseline: main.cu model.cuh kernels.cuh common.cuh
	$(NVCC) $(FLAGS) -o baseline main.cu

roofline: roofline.cu common.cuh
	$(NVCC) $(FLAGS) -o roofline roofline.cu

clean:
	rm -f baseline roofline
