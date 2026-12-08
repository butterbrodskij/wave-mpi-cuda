#include <mpi.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
constexpr int warp_size = 32;
constexpr int block_size = 256;

enum Phase {
    initialization, initial_field, stencil, error_reduction,
    halo_pack, halo_unpack, host_to_device, device_to_host,
    mpi_halo, mpi_error, halo_exchange, cleanup, phase_count
};
using Timings = std::array<double, phase_count>;
const char* const phase_names[phase_count] = {
    "initialization", "initial_field", "stencil", "error_reduction",
    "halo_pack", "halo_unpack", "host_to_device", "device_to_host",
    "mpi_halo", "mpi_error", "halo_exchange", "cleanup"
};

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now()-start).count();
}

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation)+": "+cudaGetErrorString(status));
}

class Buffer {
public:
    explicit Buffer(std::size_t count, bool pinned = false) : pinned_(pinned) {
        if (count == 0) return;
        bytes = count*sizeof(double);
        void* ptr = nullptr;
        if (pinned_) check(cudaMallocHost(&ptr, bytes), "cudaMallocHost");
        else check(cudaMalloc(&ptr, bytes), "cudaMalloc");
        data = static_cast<double*>(ptr);
    }

    ~Buffer() {
        if (pinned_) {
            if (data) cudaFreeHost(data);
        } else if (data) {
            cudaFree(data);
        }
    }

    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    double* data = nullptr;
    std::size_t bytes = 0;

private:
    bool pinned_;
};

struct Event {
    Event() { check(cudaEventCreate(&event), "cudaEventCreate"); }
    ~Event() { cudaEventDestroy(event); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;

    cudaEvent_t event;
};

struct GpuTimer {
    template<class Launch>
    void measure(double& total, Launch launch) {
        check(cudaEventRecord(start.event), "cudaEventRecord(start)");
        launch();
        check(cudaGetLastError(), "kernel launch");
        check(cudaEventRecord(stop.event), "cudaEventRecord(stop)");
        check(cudaEventSynchronize(stop.event), "CUDA kernel execution");
        float milliseconds;
        check(cudaEventElapsedTime(&milliseconds, start.event, stop.event), "cudaEventElapsedTime");
        total += 0.001*milliseconds;
    }

    Event start, stop;
};

void copy(double* to, const double* from, std::size_t bytes, cudaMemcpyKind kind, double& time) {
    const auto start = Clock::now();
    check(cudaMemcpy(to, from, bytes, kind), "cudaMemcpy");
    // Pageable host-to-device copies can return after staging, before the device copy ends.
    if (kind == cudaMemcpyHostToDevice)
        check(cudaStreamSynchronize(0), "cudaStreamSynchronize after copy");
    time += seconds_since(start);
}

double domain_length(const char* arg) {
    return std::string(arg) == "pi" ? std::acos(-1.0) : std::stod(arg);
}

// Layout and splitting follow wave_mpi.cpp. Halo indices are 0 and length[d]+1.
struct Block {
    int length[3], start[3], lower[3], upper[3];
    bool local_boundary[3];
    std::size_t stride[3], points;

    Block(int n, const int dims[3], MPI_Comm cart, int rank) {
        int coords[3];
        MPI_Cart_coords(cart, rank, 3, coords);
        points = 1;
        for (int d = 2; d >= 0; --d) {
            const int base = n/dims[d], rem = n%dims[d];
            length[d] = base + (coords[d] < rem);
            start[d] = base*coords[d] + std::min(coords[d], rem);
            MPI_Cart_shift(cart, d, 1, &lower[d], &upper[d]);
            local_boundary[d] = dims[d] == 1;
            stride[d] = points;
            const auto extent = static_cast<std::size_t>(length[d])+2;
            if (points > std::numeric_limits<std::size_t>::max()/sizeof(double)/extent)
                throw std::overflow_error("local grid is too large");
            points *= extent;
        }
    }

    __device__ std::size_t index(int i, int j, int k) const {
        return i*stride[0]+j*stride[1]+k;
    }

    __device__ void coordinates(std::size_t p, int& i, int& j, int& k) const {
        const std::size_t row = p/length[2];
        k = p-row*length[2]+1;
        i = row/length[1]+1;
        j = row-(i-1)*static_cast<std::size_t>(length[1])+1;
    }
};

struct Face {
    std::size_t offset;
    int axis, side, count, neighbor;
};

struct Faces {
    Face face[6] = {};
    std::size_t points = 0;
    int count = 0, largest = 0;

    explicit Faces(const Block& b) {
        for (int d = 0; d < 3; ++d) {
            if (b.local_boundary[d]) continue;
            const std::size_t area = static_cast<std::size_t>(b.length[(d+1)%3])*b.length[(d+2)%3];
            if (area > static_cast<std::size_t>(std::numeric_limits<int>::max()))
                throw std::overflow_error("face exceeds the MPI count limit");
            const int size = static_cast<int>(area);
            face[count++] = {points, d, 0, size, b.lower[d]};
            points += area;
            face[count++] = {points, d, 1, size, b.upper[d]};
            points += area;
            largest = std::max(largest, size);
        }
    }
};

__global__ void transfer_faces(double* layer, double* packed, Block b, Faces faces, bool pack) {
    const Face f = faces.face[blockIdx.y];
    const unsigned p = blockIdx.x*blockDim.x+threadIdx.x;
    if (p >= static_cast<unsigned>(f.count)) return;
    const int d = f.axis, a = d == 0 ? 1 : 0, c = d == 2 ? 1 : 2;
    const int i = p/b.length[c]+1, j = p%b.length[c]+1;
    const int layer_index = pack ? (f.side == 0 ? 1 : b.length[d])
                                 : (f.side == 0 ? 0 : b.length[d]+1);
    const std::size_t q = layer_index*b.stride[d]+i*b.stride[a]+j*b.stride[c];
    if (pack) packed[f.offset+p] = layer[q];
    else layer[q] = packed[f.offset+p];
}

void exchange_faces(double* layer, const Block& b, const Faces& faces, MPI_Comm cart,
                    Buffer& packed, Buffer& send, Buffer& receive,
                    GpuTimer& timer, Timings& time) {
    if (faces.count == 0) return;
    const auto start = Clock::now();
    const dim3 grid((faces.largest-1)/block_size+1, faces.count);
    timer.measure(time[halo_pack], [&] {
        transfer_faces<<<grid, block_size>>>(layer, packed.data, b, faces, true);
    });
    copy(send.data, packed.data, packed.bytes, cudaMemcpyDeviceToHost, time[device_to_host]);

    const auto mpi_start = Clock::now();
    MPI_Request requests[12];
    for (int i = 0; i < faces.count; ++i) {
        const Face& f = faces.face[i];
        MPI_Irecv(receive.data+f.offset, f.count, MPI_DOUBLE, f.neighbor, 2*f.axis+1-f.side,
                  cart, &requests[i]);
    }
    for (int i = 0; i < faces.count; ++i) {
        const Face& f = faces.face[i];
        MPI_Isend(send.data+f.offset, f.count, MPI_DOUBLE, f.neighbor, 2*f.axis+f.side,
                  cart, &requests[faces.count+i]);
    }
    MPI_Waitall(2*faces.count, requests, MPI_STATUSES_IGNORE);
    time[mpi_halo] += seconds_since(mpi_start);

    copy(packed.data, receive.data, packed.bytes, cudaMemcpyHostToDevice, time[host_to_device]);
    timer.measure(time[halo_unpack], [&] {
        transfer_faces<<<grid, block_size>>>(layer, packed.data, b, faces, false);
    });
    time[halo_exchange] += seconds_since(start);
}

__global__ void initial_layer(double* current, const double* sx, const double* sy, const double* sz,
                              Block b, std::size_t interior) {
    const std::size_t threads = static_cast<std::size_t>(blockDim.x)*gridDim.x;
    for (std::size_t p = static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
         p < interior; p += threads) {
        int i, j, k;
        b.coordinates(p, i, j, k);
        current[b.index(i,j,k)] = sx[i]*sy[j]*sz[k];
    }
}

__device__ double warp_max(double value) {
    for (int offset = warp_size/2; offset > 0; offset /= 2)
        value = fmax(value, __shfl_down_sync(0xffffffffu, value, offset));
    return value;
}

__global__ void update_layer(const double* previous, const double* current, double* next,
                             const double* sx, const double* sy, const double* sz, Block b,
                             std::size_t interior, double hx2, double hy2, double hz2,
                             double dt2, double exact_time, bool first, double* warp_errors) {
    const std::size_t threads = static_cast<std::size_t>(blockDim.x)*gridDim.x;
    double error = 0;
    for (std::size_t p = static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
         p < interior; p += threads) {
        int i, j, k;
        b.coordinates(p, i, j, k);
        const std::size_t q = b.index(i,j,k);
        // Where this rank owns the entire axis, read across the periodic boundary directly.
        const std::size_t dx = b.stride[0], dy = b.stride[1];
        const std::size_t xm = b.local_boundary[0] && i == 1 ? q+(b.length[0]-1)*dx : q-dx;
        const std::size_t xp = b.local_boundary[0] && i == b.length[0] ? q-(b.length[0]-1)*dx : q+dx;
        const std::size_t ym = b.local_boundary[1] && j == 1 ? q+(b.length[1]-1)*dy : q-dy;
        const std::size_t yp = b.local_boundary[1] && j == b.length[1] ? q-(b.length[1]-1)*dy : q+dy;
        const std::size_t zm = b.local_boundary[2] && k == 1 ? q+b.length[2]-1 : q-1;
        const std::size_t zp = b.local_boundary[2] && k == b.length[2] ? q-b.length[2]+1 : q+1;
        const double u = current[q];
        const double lap = (current[xm]-2*u+current[xp])*hx2
                         + (current[ym]-2*u+current[yp])*hy2
                         + (current[zm]-2*u+current[zp])*hz2;
        const double value = first ? u+0.5*dt2*lap : 2*u-previous[q]+dt2*lap;
        next[q] = value;
        const double delta = fabs(value-sx[i]*sy[j]*sz[k]*exact_time);
        error = fmax(error, isfinite(delta) ? delta : CUDART_INF);
    }
    error = warp_max(error);
    if (threadIdx.x%warp_size == 0)
        warp_errors[blockIdx.x*(blockDim.x/warp_size)+threadIdx.x/warp_size] = error;
}

// Each warp publishes one maximum in global memory. The final warp combines them.
__global__ void reduce_errors(const double* warp_errors, int count, double* error) {
    double value = 0;
    for (int i = threadIdx.x; i < count; i += warp_size)
        value = fmax(value, warp_errors[i]);
    value = warp_max(value);
    if (threadIdx.x == 0) *error = value;
}

int select_gpu() {
    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
    int local_rank, local_size;
    MPI_Comm_rank(node, &local_rank);
    MPI_Comm_size(node, &local_size);

    int devices = 0;
    check(cudaGetDeviceCount(&devices), "cudaGetDeviceCount");
    if (devices == 0) throw std::runtime_error("no CUDA device is visible");
    const int device = local_rank%devices;
    check(cudaSetDevice(device), "cudaSetDevice");

    // Bus IDs are stable even if the scheduler exposes different devices to each rank.
    std::array<char, 32> bus_id{};
    check(cudaDeviceGetPCIBusId(bus_id.data(), bus_id.size(), device), "cudaDeviceGetPCIBusId");
    std::vector<std::array<char, 32>> assigned(local_size);
    MPI_Allgather(bus_id.data(), bus_id.size(), MPI_CHAR,
                  assigned.data(), bus_id.size(), MPI_CHAR, node);
    MPI_Comm_free(&node);
    for (int r = 0; r < local_size; ++r)
        if (r != local_rank && assigned[r] == bus_id)
            throw std::runtime_error("two MPI ranks selected the same GPU on a node");
    return device;
}

struct Result {
    int n, steps, dims[3];
    double lx, ly, lz, dt;
    Timings time{};
    std::vector<double> errors;
};

Result solve(int argc, char** argv, int rank, int size, Clock::time_point program_start) {
    Result r{};
    r.n = std::stoi(argv[1]);
    r.steps = argc >= 6 ? std::stoi(argv[5]) : 20;
    r.lx = domain_length(argv[2]);
    r.ly = domain_length(argv[3]);
    r.lz = domain_length(argv[4]);
    r.dt = argc == 7 ? std::stod(argv[6]) : 0;
    if (r.n < 7 || r.n > std::numeric_limits<int>::max()-2 || r.steps < 0 ||
        !(r.lx > 0 && r.ly > 0 && r.lz > 0) || !std::isfinite(r.lx) ||
        !std::isfinite(r.ly) || !std::isfinite(r.lz))
        throw std::invalid_argument("invalid grid, lengths or number of steps");
    const double x = r.n/r.lx, y = r.n/r.ly, z = r.n/r.lz;
    const double scale = std::sqrt(x*x+y*y+z*z);
    if (r.dt == 0) r.dt = 0.5/scale;
    const double dt2 = r.dt*r.dt, pi = std::acos(-1.0);
    const double omega = std::hypot(std::hypot(2*pi/r.lx, 4*pi/r.ly), 6*pi/r.lz);
    if (!(r.dt > 0 && r.dt*scale <= 1) || !std::isfinite(dt2) || dt2 == 0 ||
        !std::isfinite(omega) || !std::isfinite(omega*(r.steps*r.dt)))
        throw std::invalid_argument("invalid time step or unstable discretization (CFL > 1)");

    MPI_Dims_create(size, 3, r.dims);
    if (*std::max_element(r.dims, r.dims+3) > r.n)
        throw std::invalid_argument("process grid is too large for N");
    int periodic[3] = {1, 1, 1};
    MPI_Comm cart;
    MPI_Cart_create(MPI_COMM_WORLD, 3, r.dims, periodic, 0, &cart);
    const int device = select_gpu();
    cudaDeviceProp property;
    check(cudaGetDeviceProperties(&property, device), "cudaGetDeviceProperties");
    const Block b(r.n, r.dims, cart, rank);
    const Faces faces(b);
    const std::size_t interior = static_cast<std::size_t>(b.length[0])*b.length[1]*b.length[2];
    const int blocks = std::min<std::size_t>((interior-1)/block_size+1, 8*property.multiProcessorCount);
    const int warps = blocks*(block_size/warp_size);
    if (rank == 0) r.errors.resize(r.steps);
    Clock::time_point cleanup_start;
    {
        GpuTimer timer;
        Buffer layer0(b.points), layer1(b.points), layer2(b.points);
        Buffer packed(faces.points), send(faces.points, true), receive(faces.points, true);
        Buffer warp_errors(warps), device_errors(r.steps);
        double* previous = layer0.data;
        double* current = layer1.data;
        double* next = layer2.data;

        std::size_t sine_offset[3], sine_count = 0;
        for (int d = 0; d < 3; ++d) {
            sine_offset[d] = sine_count;
            sine_count += static_cast<std::size_t>(b.length[d])+1;
        }
        Buffer sine(sine_count);
        {
            std::vector<double> host_sine(sine_count);
            for (int d = 0; d < 3; ++d)
                for (int i = 1; i <= b.length[d]; ++i)
                    host_sine[sine_offset[d]+i] = std::sin((2*(d+1))*pi*(b.start[d]+i-1)/r.n);
            copy(sine.data, host_sine.data(), sine.bytes, cudaMemcpyHostToDevice, r.time[host_to_device]);
        }
        const double* sx = sine.data+sine_offset[0];
        const double* sy = sine.data+sine_offset[1];
        const double* sz = sine.data+sine_offset[2];
        timer.measure(r.time[initial_field], [&] {
            initial_layer<<<blocks, block_size>>>(current, sx, sy, sz, b, interior);
        });
        r.time[initialization] = seconds_since(program_start);

        for (int step = 0; step < r.steps; ++step) {
            exchange_faces(current, b, faces, cart, packed, send, receive, timer, r.time);
            const double exact_time = std::cos(omega*((step+1)*r.dt));
            timer.measure(r.time[stencil], [&] {
                update_layer<<<blocks, block_size>>>(previous, current, next, sx, sy, sz,
                    b, interior, x*x, y*y, z*z, dt2, exact_time, step == 0, warp_errors.data);
            });
            timer.measure(r.time[error_reduction], [&] {
                reduce_errors<<<1, warp_size>>>(warp_errors.data, warps, device_errors.data+step);
            });
            std::swap(previous, current);
            std::swap(current, next);
        }

        if (r.steps > 0) {
            std::vector<double> local_errors(r.steps);
            copy(local_errors.data(), device_errors.data, device_errors.bytes,
                 cudaMemcpyDeviceToHost, r.time[device_to_host]);
            const auto start = Clock::now();
            MPI_Reduce(local_errors.data(), r.errors.data(), r.steps, MPI_DOUBLE, MPI_MAX, 0, cart);
            r.time[mpi_error] = seconds_since(start);
        }
        cleanup_start = Clock::now();
    }
    MPI_Comm_free(&cart);
    r.time[cleanup] = seconds_since(cleanup_start);

    Timings maxima{};
    MPI_Reduce(r.time.data(), maxima.data(), phase_count, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) r.time = maxima;
    return r;
}

void print(const Result& r, int processes, double elapsed, double mpi_finalize) {
    std::cout << std::setprecision(17) << "version=mpi_cuda\nN=" << r.n
              << "\nLx=" << r.lx << "\nLy=" << r.ly << "\nLz=" << r.lz
              << "\nsteps=" << r.steps << "\ndt=" << r.dt << "\nfinal_time=" << r.steps*r.dt
              << "\nprocesses=" << processes << "\ngpus=" << processes
              << "\nprocess_grid=" << r.dims[0] << 'x' << r.dims[1] << 'x' << r.dims[2]
              << "\nelapsed_seconds=" << elapsed
              << "\nmpi_finalize_rank0_seconds=" << mpi_finalize << '\n';
    for (int i = 0; i < phase_count; ++i)
        std::cout << phase_names[i] << "_seconds=" << r.time[i] << '\n';

    const double max_error = r.errors.empty() ? 0 : *std::max_element(r.errors.begin(), r.errors.end());
    std::cout << "final_max_abs_error=" << (r.errors.empty() ? 0 : r.errors.back())
              << "\nmax_abs_error=" << max_error << "\nstep,time,max_abs_error\n0,0,0\n";
    for (std::size_t step = 0; step < r.errors.size(); ++step)
        std::cout << step+1 << ',' << (step+1)*r.dt << ',' << r.errors[step] << '\n';
}

} // namespace

int main(int argc, char** argv) {
    const auto program_start = Clock::now();
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (argc < 5 || argc > 7) {
        const bool help = argc == 2 && std::string(argv[1]) == "--help";
        if (rank == 0)
            std::cout << "Usage: " << argv[0] << " N Lx Ly Lz [steps=20 [dt=auto]]\n";
        MPI_Finalize();
        return help ? 0 : 1;
    }
    Result r;
    try {
        r = solve(argc, argv, rank, size, program_start);
    } catch (const std::exception& e) {
        std::cerr << "rank " << rank << ": " << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    const auto finalize_start = Clock::now();
    MPI_Finalize();
    const auto end = Clock::now();
    if (rank == 0)
        print(r, size, std::chrono::duration<double>(end-program_start).count(),
              std::chrono::duration<double>(end-finalize_start).count());
}
