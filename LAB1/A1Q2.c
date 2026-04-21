#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

#define N 1000

void init_matrices(double A[N][N], double B[N][N], double C[N][N]) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            A[i][j] = 1.0;
            B[i][j] = 2.0;
            C[i][j] = 0.0;
        }
    }
}

int main() {
    static double A[N][N], B[N][N], C[N][N];

    printf("\n=== MATRIX MULTIPLICATION (1D Parallel) ===\n");

    for (int threads = 2; threads <= 32; threads *= 2) {
        init_matrices(A, B, C);
        omp_set_num_threads(threads);

        double start = omp_get_wtime();

        #pragma omp parallel for
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                for (int k = 0; k < N; k++) {
                    C[i][j] += A[i][k] * B[k][j];
                }
            }
        }

        double end = omp_get_wtime();
        printf("Threads:%d  Time:%f sec\n", threads, end - start);
    }

    printf("\n=== MATRIX MULTIPLICATION (2D Parallel) ===\n");

    for (int threads = 2; threads <= 32; threads *= 2) {
        init_matrices(A, B, C);
        omp_set_num_threads(threads);

        double start = omp_get_wtime();

        #pragma omp parallel for collapse(2)
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                for (int k = 0; k < N; k++) {
                    C[i][j] += A[i][k] * B[k][j];
                }
            }
        }

        double end = omp_get_wtime();
        printf("Threads:%d  Time:%f sec\n", threads, end - start);
    }

    return 0;
}
