#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void *allocate(size_t count, size_t size)
{
    if (count > SIZE_MAX / size) {
        fprintf(stderr, "Malha grande demais.\n");
        exit(EXIT_FAILURE);
    }
    void *p = malloc(count * size);
    if (!p) { perror("malloc"); exit(EXIT_FAILURE); }
    return p;
}

static double **rows(double *data, int n)
{
    double **r = allocate(n, sizeof(*r));
    for (int i = 0; i < n; ++i) r[i] = data + (size_t)i * n;
    return r;
}

void initialize(double **h, int n)
{
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            double x = 10.0 * j / (n - 1);
            if (i == n-1 && x >= 3 && x <= 7) h[i][j] = 100;
            else if (i == 0 || i == n-1 || j == 0 || j == n-1) h[i][j] = 20;
            else h[i][j] = 0;
        }
    }
}

void jacobi_iteration(double **h, double **g, int n, int iter)
{
    double **src = h, **dst = g;
    for (int i = 0; i < n; ++i) {
        g[i][0] = h[i][0];
        g[i][n-1] = h[i][n-1];
    }
    memcpy(g[0], h[0], n * sizeof(double));
    memcpy(g[n-1], h[n-1], n * sizeof(double));
    for (int k = 0; k < iter; ++k) {
        for (int i = 1; i < n-1; ++i)
            for (int j = 1; j < n-1; ++j)
                dst[i][j] = 0.25 * (src[i-1][j] + src[i+1][j] + src[i][j-1] + src[i][j+1]);
        double **tmp = src;
        src = dst;
        dst = tmp;
    }
    if (src != h)
        for (int i = 0; i < n; ++i) memcpy(h[i], src[i], n * sizeof(double));
}

void jacobi_cpu(double *h, int n, int iter)
{
    double *aux = allocate((size_t)n * n, sizeof(double));
    double **src = rows(h, n), **dst = rows(aux, n);
    jacobi_iteration(src, dst, n, iter);
    free(dst);
    free(src);
    free(aux);
}

void gauss_seidel_cpu(double *h, int n, int iter)
{
    for (int k = 0; k < iter; ++k)
        for (int i = 1; i < n-1; ++i)
            for (int j = 1; j < n-1; ++j) {
                size_t p = (size_t)i * n + j;
                h[p] = 0.25 * (h[p-n] + h[p+n] + h[p-1] + h[p+1]);
            }
}

int compare(const double *cpu, const double *gpu, int n, double tol,
            double *max_err, int *max_i, int *max_j)
{
    *max_err = 0;
    *max_i = *max_j = 0;
    for (size_t p = 0; p < (size_t)n * n; ++p) {
        double err = fabs(cpu[p] - gpu[p]);
        if (!isfinite(err)) err = INFINITY;
        if (err > *max_err) {
            *max_err = err;
            *max_i = p / n;
            *max_j = p % n;
        }
    }
    return *max_err <= tol;
}

static int integer(const char *s, int min, int *out)
{
    if (*s < '0' || *s > '9') return 0;
    char *end;
    errno = 0;
    long value = strtol(s, &end, 10);
    if (errno || *end || value < min || value > INT_MAX) return 0;
    *out = (int)value;
    return 1;
}

int main(int argc, char **argv)
{
    int n, iter;
    if ((argc != 3 && argc != 4) || !integer(argv[1], 2, &n)
        || !integer(argv[2], 0, &iter) || (argc == 4 && strcmp(argv[3], "--gs"))
        || (size_t)n > SIZE_MAX / sizeof(double) / (size_t)n) {
        fprintf(stderr, "Uso: %s n iter [--gs]\n", argv[0]);
        return EXIT_FAILURE;
    }
    size_t count = (size_t)n * n;
    double *data = allocate(count, sizeof(double));
    double **h = rows(data, n);
    initialize(h, n);
    struct timespec start, end;
    double *aux = argc == 3 ? allocate(count, sizeof(double)) : NULL;
    double **g = aux ? rows(aux, n) : NULL;
    clock_gettime(CLOCK_MONOTONIC, &start);
    if (g) jacobi_iteration(h, g, n, iter);
    else gauss_seidel_cpu(data, n, iter);
    clock_gettime(CLOCK_MONOTONIC, &end);
    FILE *f = fopen("room.txt", "w");
    if (!f) { perror("room.txt"); return EXIT_FAILURE; }
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) fprintf(f, "%lf ", h[i][j]);
        fputc('\n', f);
    }
    int failed = ferror(f);
    if (fclose(f) || failed) { perror("room.txt"); return EXIT_FAILURE; }
    printf("Tempo de execução: %.9f segundos\n",
           (end.tv_sec-start.tv_sec) + (end.tv_nsec-start.tv_nsec)*1e-9);
    free(g);
    free(aux);
    free(h);
    free(data);
    return EXIT_SUCCESS;
}
