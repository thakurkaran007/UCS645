#include <iostream>
#include <vector>
#include <mpi.h>

const int N = 10000000;

int main(int argc, char *argv[]) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // RAII: Memory is automatically allocated and will be freed at scope end
    std::vector<double> arr(N);

    if (rank == 0) {
        for (int i = 0; i < N; ++i) {
            arr[i] = static_cast<double>(i);
        }
    }

    // --- Benchmark Manual Broadcast ---
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    if (rank == 0) {
        for (int i = 1; i < size; ++i) {
            // .data() provides the raw pointer MPI needs
            MPI_Send(arr.data(), N, MPI_DOUBLE, i, 0, MPI_COMM_WORLD);
        }
    } else {
        MPI_Recv(arr.data(), N, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    double end = MPI_Wtime();
    if (rank == 0) {
        std::cout << "Manual MyBcast Time: " << (end - start) << " seconds" << std::endl;
    }

    // --- Benchmark Standard MPI_Bcast ---
    MPI_Barrier(MPI_COMM_WORLD);
    start = MPI_Wtime();

    // MPI_Bcast is typically implemented as a tree-based algorithm (Logarithmic complexity)
    MPI_Bcast(arr.data(), N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    end = MPI_Wtime();
    if (rank == 0) {
        std::cout << "Standard MPI_Bcast Time: " << (end - start) << " seconds" << std::endl;
    }

    MPI_Finalize();
    return 0;
}