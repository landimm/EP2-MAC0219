#include <cuda_runtime.h>
#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <ctime>
#include <vector>

static void cuda_check(cudaError_t status, const char *call, int line)
{
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA (linha %d): %s: %s\n", line, call, cudaGetErrorString(status));
        exit(EXIT_FAILURE);
    }
}
#define CUDA_CHECK(call) cuda_check((call), #call, __LINE__)

#define BODY_TEMP 37.0

__host__ __device__ inline int is_body(int i, int j, int n)
{
    const long long m = n - 1, x = 5LL * j, y = 5LL * (m - i);
    return x >= 2 * m && x <= 3 * m && y >= 2 * m && y <= 3 * m;
}

void initialize(double *h, int n)
{
    std::fill_n(h, size_t(n) * n, 0.0);
    for (int j = 0; j < n; ++j) {
        const double x = 10.0 * j / (n - 1);
        h[j] = 20.0;
        h[size_t(n - 1) * n + j] = (x >= 3.0 && x <= 7.0) ? 100.0 : 20.0;
        h[size_t(j) * n] = h[size_t(j) * n + n - 1] = 20.0;
    }
    for (int i = 1; i < n - 1; ++i)
        for (int j = 1; j < n - 1; ++j)
            if (is_body(i, j, n)) h[size_t(i) * n + j] = BODY_TEMP;
}

static double milliseconds()
{
    timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

// A cópia inicial preserva as bordas nos dois buffers. Só o laço é cronometrado.
static double timed_jacobi(double *h, int n, int iter)
{
    const size_t count = size_t(n) * n;
    std::vector<double> aux(h, h + count);
    double *src = h, *dst = aux.data();
    const double start = milliseconds();
    for (int k = 0; k < iter; ++k) {
        for (int i = 1; i < n - 1; ++i) {
            for (int j = 1; j < n - 1; ++j) {
                if (is_body(i, j, n)) continue;
                const size_t p = size_t(i) * n + j;
                dst[p] = 0.25 * (src[p-n] + src[p+n] + src[p-1] + src[p+1]);
            }
        }
        std::swap(src, dst);
    }
    const double elapsed = milliseconds() - start;
    if (src != h) std::copy_n(src, count, h);
    return elapsed;
}

void jacobi_cpu(double *h, int n, int iter)
{
    timed_jacobi(h, n, iter);
}

void gauss_seidel_cpu(double *h, int n, int iter)
{
    for (int k = 0; k < iter; ++k) {
        for (int i = 1; i < n - 1; ++i) {
            for (int j = 1; j < n - 1; ++j) {
                if (is_body(i, j, n)) continue;
                const size_t p = size_t(i) * n + j;
                h[p] = 0.25 * (h[p-n] + h[p+n] + h[p-1] + h[p+1]);
            }
        }
    }
}

int compare(const double *cpu, const double *gpu, int n, double tol,
            double *max_err, int *max_i, int *max_j)
{
    *max_err = 0.0;
    *max_i = *max_j = 0;
    for (size_t p = 0; p < size_t(n) * n; ++p) {
        double err = std::abs(cpu[p] - gpu[p]);
        if (!std::isfinite(err)) err = INFINITY;
        if (err > *max_err) {
            *max_err = err;
            *max_i = int(p / n);
            *max_j = int(p % n);
        }
    }
    return *max_err <= tol;
}

static bool body_intact(const double *h, int n)
{
    for (int i = 1; i < n - 1; ++i)
        for (int j = 1; j < n - 1; ++j)
            if (is_body(i, j, n) && h[size_t(i) * n + j] != BODY_TEMP) {
                fprintf(stderr, "Corpo alterado em (%d, %d): %.17g\n",
                        i, j, h[size_t(i) * n + j]);
                return false;
            }
    return true;
}

__global__ void jacobi_kernel(const double *h, double *g, int n)
{
    const size_t row = size_t(blockIdx.y) * blockDim.y + threadIdx.y + 1;
    const size_t col = size_t(blockIdx.x) * blockDim.x + threadIdx.x + 1;
    const size_t end = size_t(n - 1);
    for (size_t i = row; i < end; i += size_t(gridDim.y) * blockDim.y) {
        for (size_t j = col; j < end; j += size_t(gridDim.x) * blockDim.x) {
            if (is_body(int(i), int(j), n)) continue;
            const size_t p = i * n + j;
            g[p] = 0.25 * (h[p-n] + h[p+n] + h[p-1] + h[p+1]);
        }
    }
}

static bool integer(const char *s, int minimum, int *out)
{
    if (*s < '0' || *s > '9') return false;
    char *end;
    errno = 0;
    long value = strtol(s, &end, 10);
    if (errno || *end || value < minimum || value > INT_MAX) return false;
    *out = int(value);
    return true;
}

static int usage(const char *program)
{
    fprintf(stderr, "Uso: %s n iter t b [--no-cpu] [--room]\n", program);
    return EXIT_FAILURE;
}

static bool save_room(const double *h, int n)
{
    FILE *file = fopen("room.txt", "w");
    if (!file) return false;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j)
            fprintf(file, "%lf ", h[size_t(i) * n + j]);
        fputc('\n', file);
    }
    const bool written = !ferror(file);
    return fclose(file) == 0 && written;
}

int main(int argc, char **argv) try
{
    int n, iter, t, b;
    if (argc < 5 || !integer(argv[1], 2, &n) || !integer(argv[2], 0, &iter)
        || !integer(argv[3], 1, &t) || t > 32 || !integer(argv[4], 0, &b))
        return usage(argv[0]);
    bool no_cpu = false, room = false;
    for (int a = 5; a < argc; ++a) {
        if (!strcmp(argv[a], "--no-cpu") && !no_cpu) no_cpu = true;
        else if (!strcmp(argv[a], "--room") && !room) room = true;
        else return usage(argv[0]);
    }
    if (!b) b = 1 + (n - 1) / t;
    if (size_t(n) > std::vector<double>().max_size() / size_t(n))
        return usage(argv[0]);

    CUDA_CHECK(cudaFree(0));
    int device;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    if (b > prop.maxGridSize[0] || b > prop.maxGridSize[1]
        || t > prop.maxThreadsDim[0] || t > prop.maxThreadsDim[1]
        || t * t > prop.maxThreadsPerBlock) return usage(argv[0]);

    const size_t count = size_t(n) * n, bytes = count * sizeof(double);
    std::vector<double> initial(count), gpu(count);
    initialize(initial.data(), n);
    double *h, *g;
    CUDA_CHECK(cudaMalloc(&h, bytes));
    CUDA_CHECK(cudaMalloc(&g, bytes));
    cudaEvent_t event[4];
    for (auto &e : event) CUDA_CHECK(cudaEventCreate(&e));

    CUDA_CHECK(cudaEventRecord(event[0]));
    CUDA_CHECK(cudaMemcpy(h, initial.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g, initial.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(event[1]));
    for (int k = 0; k < iter; ++k) {
        jacobi_kernel<<<dim3(b,b), dim3(t,t)>>>(h, g, n);
        CUDA_CHECK(cudaGetLastError());
        std::swap(h, g);
    }
    CUDA_CHECK(cudaEventRecord(event[2]));
    CUDA_CHECK(cudaMemcpy(gpu.data(), h, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(event[3]));
    CUDA_CHECK(cudaEventSynchronize(event[3]));
    float ms[3];
    for (int k = 0; k < 3; ++k)
        CUDA_CHECK(cudaEventElapsedTime(&ms[k], event[k], event[k+1]));
    for (auto e : event) CUDA_CHECK(cudaEventDestroy(e));
    CUDA_CHECK(cudaFree(h));
    CUDA_CHECK(cudaFree(g));

    if (!body_intact(gpu.data(), n)) return EXIT_FAILURE;
    if (room && !save_room(gpu.data(), n)) {
        perror("room.txt");
        return EXIT_FAILURE;
    }
    if (no_cpu) {
        printf("comcorpo,%d,%d,%d,%d,,,%.3f,%.3f,%.3f,,,,\n",
               n, iter, t, b, ms[0], ms[1], ms[2]);
        return EXIT_SUCCESS;
    }
    std::vector<double> cpu(initial);
    const double jacobi_ms = timed_jacobi(cpu.data(), n, iter);
    double err;
    int i, j;
    const int ok = compare(cpu.data(), gpu.data(), n, 1e-9, &err, &i, &j);
    if (!body_intact(cpu.data(), n)) return EXIT_FAILURE;
    const double start = milliseconds();
    gauss_seidel_cpu(initial.data(), n, iter);
    const double gs_ms = milliseconds() - start;
    if (!body_intact(initial.data(), n)) return EXIT_FAILURE;
    // Observa o resultado para que o compilador preserve o cálculo medido.
    volatile double center = initial[size_t(n/2) * n + n/2];
    (void)center;
    printf("comcorpo,%d,%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.17g,%d,%d,%d\n",
           n, iter, t, b, jacobi_ms, gs_ms, ms[0], ms[1], ms[2], err, i, j, ok);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
catch (const std::exception &error)
{
    fprintf(stderr, "heat_body: %s\n", error.what());
    return EXIT_FAILURE;
}
