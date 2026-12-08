NVCC ?= nvcc
ARCH ?= sm_60
HOST_COMP ?= mpicc
NVCCFLAGS ?= -O3 -std=c++11
CXX ?= g++
CXXFLAGS ?= -O3 -std=c++11 -Wall -Wextra -Wpedantic
OPENMP_FLAGS ?= -fopenmp
BUILD_DIR ?= build

.PHONY: all cuda cpu clean
all: cuda
cuda: $(BUILD_DIR)/$(ARCH)/wave_mpi_cuda
cpu: $(BUILD_DIR)/wave_seq $(BUILD_DIR)/wave_omp

$(BUILD_DIR) $(BUILD_DIR)/$(ARCH):
	mkdir -p "$@"

$(BUILD_DIR)/$(ARCH)/wave_mpi_cuda: wave_mpi_cuda.cu Makefile | $(BUILD_DIR)/$(ARCH)
	OMPI_CC="$(CXX)" MPICH_CC="$(CXX)" $(NVCC) $(CPPFLAGS) $(NVCCFLAGS) \
	    -DOMPI_SKIP_MPICXX=1 -DMPICH_SKIP_MPICXX=1 \
	    -arch=$(ARCH) -ccbin=$(HOST_COMP) $< $(LDFLAGS) $(LDLIBS) -o $@

$(BUILD_DIR)/wave_seq: wave.cpp Makefile | $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@

$(BUILD_DIR)/wave_omp: wave.cpp Makefile | $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(OPENMP_FLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@

clean:
	rm -rf "$(BUILD_DIR)"
