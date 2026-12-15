NVCC ?= nvcc
ARCH ?= sm_60
HOST_COMP ?= mpicc
NVCCFLAGS ?= -O3 -std=c++11
CXX ?= g++
BUILD_DIR ?= build

.PHONY: all cuda clean
all: cuda
cuda: $(BUILD_DIR)/$(ARCH)/wave_mpi_cuda

$(BUILD_DIR)/$(ARCH):
	mkdir -p "$@"

$(BUILD_DIR)/$(ARCH)/wave_mpi_cuda: wave_mpi_cuda.cu Makefile | $(BUILD_DIR)/$(ARCH)
	OMPI_CC="$(CXX)" MPICH_CC="$(CXX)" $(NVCC) $(CPPFLAGS) $(NVCCFLAGS) \
	    -DOMPI_SKIP_MPICXX=1 -DMPICH_SKIP_MPICXX=1 \
	    -arch=$(ARCH) -ccbin=$(HOST_COMP) $< $(LDFLAGS) $(LDLIBS) -o $@

clean:
	rm -rf "$(BUILD_DIR)"
