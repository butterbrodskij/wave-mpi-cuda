#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

struct Result {
    double dt, max_error;
    double initialization_seconds, initial_field_seconds, stencil_seconds, cleanup_seconds;
    int threads;
    std::vector<double> errors, field;
};

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now()-start).count();
}

// Seven-point Laplacian. All six neighbours wrap independently.
double laplacian(const double* u, int n, int i, int j, int k, const double inv_h2[3]) {
    const std::size_t m = n, plane = m*m, row = (i*m+j)*m, q = row+k;
    const std::size_t xm = i == 0   ? q+(m-1)*plane : q-plane;
    const std::size_t xp = i == n-1 ? q-(m-1)*plane : q+plane;
    const std::size_t ym = j == 0   ? q+(m-1)*m : q-m;
    const std::size_t yp = j == n-1 ? q-(m-1)*m : q+m;
    const std::size_t zm = k == 0   ? q+m-1 : q-1;
    const std::size_t zp = k == n-1 ? row : q+1;
    return (u[xm]-2*u[q]+u[xp])*inv_h2[0]
         + (u[ym]-2*u[q]+u[yp])*inv_h2[1]
         + (u[zm]-2*u[q]+u[zp])*inv_h2[2];
}

Result solve(int n, int steps, double lx, double ly, double lz, double dt = 0) {
    if (n < 7 || steps < 0)
        throw std::invalid_argument("N must be >= 7 and steps must be >= 0");
    for (double length : {lx, ly, lz})
        if (!std::isfinite(length) || length <= 0)
            throw std::invalid_argument("lengths must be finite and positive");
    if (!std::isfinite(dt) || dt < 0)
        throw std::invalid_argument("dt must be finite and nonnegative");
    const std::size_t m = n;
    const std::size_t limit = std::numeric_limits<std::ptrdiff_t>::max() / (3*sizeof(double));
    if (m > limit/m || m*m > limit/m)
        throw std::overflow_error("grid is too large");
    const std::size_t points = m*m*m;
    const double inv_h2[3] = {(n/lx)*(n/lx), (n/ly)*(n/ly), (n/lz)*(n/lz)};
    const double scale = std::sqrt(inv_h2[0]+inv_h2[1]+inv_h2[2]);
    if (dt == 0) dt = 0.5/scale;
    const double dt2 = dt*dt, pi = std::acos(-1.0);
    const double omega = std::hypot(std::hypot(2*pi/lx, 4*pi/ly), 6*pi/lz);
    if (!std::isfinite(scale) || scale == 0 || !std::isfinite(dt2) || dt2 == 0
        || dt*scale > 1 || !std::isfinite(omega) || !std::isfinite(omega*(steps*dt)))
        throw std::invalid_argument("invalid grid/time scale or unstable dt (CFL > 1)");

    const auto start = Clock::now();
    Result result = Result();
    result.dt = dt;
    result.threads = 1;
    result.errors.resize(static_cast<std::size_t>(steps)+1, 0);
    Clock::time_point cleanup_start;
    {
        std::vector<double> previous(points), current(points), next(points);
        std::vector<double> sx(n), sy(n), sz(n);
        for (int i = 0; i < n; ++i) {
            sx[i] = std::sin(2*pi*i/n);
            sy[i] = std::sin(4*pi*i/n);
            sz[i] = std::sin(6*pi*i/n);
        }
        double error = 0;
        const auto initial_field_start = Clock::now();
        Clock::time_point step_start;
#ifdef _OPENMP
        omp_set_dynamic(0);
#pragma omp parallel default(none) firstprivate(n, steps, dt, dt2, omega, inv_h2, start, initial_field_start) \
        shared(previous, current, next, sx, sy, sz, result, error, step_start)
#endif
        {
#ifdef _OPENMP
#pragma omp for collapse(2) schedule(static)
#endif
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j)
                    for (int k = 0; k < n; ++k)
                        current[(static_cast<std::size_t>(i)*n+j)*n+k] = sx[i]*sy[j]*sz[k];

#ifdef _OPENMP
#pragma omp single
#endif
            {
#ifdef _OPENMP
                result.threads = omp_get_num_threads();
#endif
                result.initial_field_seconds = seconds_since(initial_field_start);
                result.initialization_seconds = seconds_since(start);
                step_start = Clock::now();
            }

            for (int step = 0; step < steps; ++step) {
                const double exact_time = std::cos(omega*((step+1)*dt));
#ifdef _OPENMP
#pragma omp for collapse(2) schedule(static) reduction(max:error)
#endif
                for (int i = 0; i < n; ++i) {
                    for (int j = 0; j < n; ++j) {
                        for (int k = 0; k < n; ++k) {
                            const std::size_t q = (static_cast<std::size_t>(i)*n+j)*n+k;
                            const double lap = laplacian(current.data(), n, i, j, k, inv_h2);
                            // Zero initial velocity requires the special first step.
                            next[q] = step == 0 ? current[q]+0.5*dt2*lap
                                                : 2*current[q]-previous[q]+dt2*lap;
                            const double delta = std::abs(next[q]-sx[i]*sy[j]*sz[k]*exact_time);
                            error = std::max(error, std::isfinite(delta) ? delta
                                                : std::numeric_limits<double>::infinity());
                        }
                    }
                }
                // The for barrier finishes the layer and its error reduction.
#ifdef _OPENMP
#pragma omp single
#endif
                {
                    result.stencil_seconds += seconds_since(step_start);
                    result.errors[step+1] = error;
                    result.max_error = std::max(result.max_error, error);
                    error = 0;
                    previous.swap(current);
                    current.swap(next);
                    step_start = Clock::now();
                }
                // The single barrier publishes the new layers before the next step.
            }
        }
        result.field = std::move(current);
        cleanup_start = Clock::now();
    }
    result.cleanup_seconds = seconds_since(cleanup_start);
    if (!std::isfinite(result.max_error)) throw std::runtime_error("non-finite solution");
    return result;
}

#ifndef WAVE_TEST
int integer(const char* arg) {
    const std::string text(arg);
    std::size_t end;
    const int value = std::stoi(text, &end);
    if (end != text.size()) throw std::invalid_argument("invalid integer: "+text);
    return value;
}

double number(const char* arg) {
    const std::string text(arg);
    if (text == "pi") return std::acos(-1.0);
    std::size_t end;
    const double value = std::stod(text, &end);
    if (end != text.size()) throw std::invalid_argument("invalid number: "+text);
    return value;
}

int main(int argc, char** argv) {
    const auto program_start = Clock::now();
    if (argc < 5 || argc > 7) {
        std::cout << "Usage: " << argv[0] << " N Lx Ly Lz [steps=20 [dt=auto]]\n"
                  << "Lengths may be numbers or pi; OpenMP threads: OMP_NUM_THREADS.\n";
        return argc == 2 && std::string(argv[1]) == "--help" ? 0 : 1;
    }
    try {
        const int n = integer(argv[1]), steps = argc >= 6 ? integer(argv[5]) : 20;
        const double lx = number(argv[2]), ly = number(argv[3]), lz = number(argv[4]);
        Result r = solve(n, steps, lx, ly, lz, argc == 7 ? number(argv[6]) : 0);
        const auto cleanup_start = Clock::now();
        std::vector<double>().swap(r.field);
        r.cleanup_seconds += seconds_since(cleanup_start);
        const double elapsed = seconds_since(program_start);
        std::cout << std::setprecision(17)
#ifdef _OPENMP
                  << "version=openmp\n"
#else
                  << "version=sequential\n"
#endif
                  << "N=" << n << "\nLx=" << lx << "\nLy=" << ly << "\nLz=" << lz
                  << "\nsteps=" << steps << "\ndt=" << r.dt << "\nfinal_time=" << steps*r.dt
                  << "\nthreads=" << r.threads << "\nelapsed_seconds=" << elapsed
                  << "\ninitialization_seconds=" << r.initialization_seconds
                  << "\ninitial_field_seconds=" << r.initial_field_seconds
                  << "\nstencil_seconds=" << r.stencil_seconds
                  << "\ncleanup_seconds=" << r.cleanup_seconds
                  << "\nfinal_max_abs_error=" << r.errors.back()
                  << "\nmax_abs_error=" << r.max_error << "\nstep,time,max_abs_error\n";
        for (std::size_t s = 0; s < r.errors.size(); ++s)
            std::cout << s << ',' << s*r.dt << ',' << r.errors[s] << '\n';
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
#endif
