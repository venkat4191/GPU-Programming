
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>

using namespace nvcuda;
using namespace nvcuda::wmma;

#define N 64
#define TILE 16


// ============================================================
// Tensor Core Matrix Multiplication
//
// A = 64 x 64
// B = 64 x 64
// C = A x B = 64 x 64
//
// Each CUDA block contains one warp (32 threads).
// Each warp computes one 16 x 16 tile of C.
// ============================================================

__global__ void tensorCoreMatMul(
    const half *A,
    const half *B,
    float *C)
{
    // --------------------------------------------------------
    // Identify which 16 x 16 tile of C this block computes
    // --------------------------------------------------------

    int tileRow = blockIdx.y;
    int tileCol = blockIdx.x;

    int row = tileRow * TILE;
    int col = tileCol * TILE;


    // --------------------------------------------------------
    // WMMA fragments
    // --------------------------------------------------------

    fragment<matrix_a,
             TILE, TILE, TILE,
             half, row_major> aFrag;

    fragment<matrix_b,
             TILE, TILE, TILE,
             half, row_major> bFrag;

    fragment<accumulator,
             TILE, TILE, TILE,
             float> cFrag;


    // Initialize accumulator to zero
    fill_fragment(cFrag, 0.0f);


    // --------------------------------------------------------
    // There are 4 tiles in the K dimension:
    //
    // 64 / 16 = 4
    //
    // So:
    //
    // C_tile =
    //     A0 * B0
    //   + A1 * B1
    //   + A2 * B2
    //   + A3 * B3
    // --------------------------------------------------------

    for (int kTile = 0; kTile < N / TILE; kTile++)
    {
        int k = kTile * TILE;


        // ----------------------------------------------------
        // Load a 16 x 16 tile from A
        // ----------------------------------------------------

        load_matrix_sync(
            aFrag,
            A + row * N + k,
            N
        );


        // ----------------------------------------------------
        // Load a 16 x 16 tile from B
        // ----------------------------------------------------

        load_matrix_sync(
            bFrag,
            B + k * N + col,
            N
        );


        // ----------------------------------------------------
        // Tensor Core matrix multiply-accumulate
        // ----------------------------------------------------

        mma_sync(
            cFrag,
            aFrag,
            bFrag,
            cFrag
        );
    }


    // --------------------------------------------------------
    // Store the resulting 16 x 16 tile into C
    // --------------------------------------------------------

    store_matrix_sync(
        C + row * N + col,
        cFrag,
        N,
        mem_row_major
    );
}


// ============================================================
// Initialize matrices
// ============================================================

void initializeMatrices(
    half *A,
    half *B)
{
    for (int i = 0; i < N * N; i++)
    {
        A[i] = __float2half((float)(i % 10));

        B[i] = __float2half((float)((i + 1) % 10));
    }
}


// ============================================================
// CPU Matrix Multiplication
//
// Used only to verify the Tensor Core result.
// ============================================================

void cpuMatMul(
    half *A,
    half *B,
    float *C)
{
    for (int i = 0; i < N; i++)
    {
        for (int j = 0; j < N; j++)
        {
            float sum = 0.0f;

            for (int k = 0; k < N; k++)
            {
                float a =
                    __half2float(A[i * N + k]);

                float b =
                    __half2float(B[k * N + j]);

                sum += a * b;
            }

            C[i * N + j] = sum;
        }
    }
}


// ============================================================
// Main
// ============================================================

int main()
{
    int sizeHalf =
        N * N * sizeof(half);

    int sizeFloat =
        N * N * sizeof(float);


    // --------------------------------------------------------
    // Host memory
    // --------------------------------------------------------

    half *h_A =
        (half *)malloc(sizeHalf);

    half *h_B =
        (half *)malloc(sizeHalf);

    float *h_C =
        (float *)malloc(sizeFloat);

    float *h_C_reference =
        (float *)malloc(sizeFloat);


    // --------------------------------------------------------
    // Initialize matrices
    // --------------------------------------------------------

    initializeMatrices(h_A, h_B);


    // --------------------------------------------------------
    // Device memory
    // --------------------------------------------------------

    half *d_A;
    half *d_B;
    float *d_C;

    cudaMalloc(&d_A, sizeHalf);
    cudaMalloc(&d_B, sizeHalf);
    cudaMalloc(&d_C, sizeFloat);


    // --------------------------------------------------------
    // Copy A and B from CPU to GPU
    // --------------------------------------------------------

    cudaMemcpy(
        d_A,
        h_A,
        sizeHalf,
        cudaMemcpyHostToDevice
    );

    cudaMemcpy(
        d_B,
        h_B,
        sizeHalf,
        cudaMemcpyHostToDevice
    );


    // --------------------------------------------------------
    // Launch configuration
    //
    // 64 / 16 = 4 tiles per dimension
    //
    // Therefore:
    //
    // grid = 4 x 4 = 16 blocks
    //
    // Each block = 32 threads = 1 warp
    //
    // Each warp computes one 16 x 16 tile.
    // --------------------------------------------------------

    dim3 grid(4, 4);

    dim3 block(32);


    // --------------------------------------------------------
    // Launch Tensor Core kernel
    // --------------------------------------------------------

    tensorCoreMatMul<<<grid, block>>>(
        d_A,
        d_B,
        d_C
    );


    // Check kernel launch
    cudaError_t error =
        cudaGetLastError();

    if (error != cudaSuccess)
    {
        printf(
            "Kernel launch error: %s\n",
            cudaGetErrorString(error)
        );

        return 1;
    }


    // Wait for GPU
    cudaDeviceSynchronize();


    // --------------------------------------------------------
    // Copy result from GPU to CPU
    // --------------------------------------------------------

    cudaMemcpy(
        h_C,
        d_C,
        sizeFloat,
        cudaMemcpyDeviceToHost
    );


    // --------------------------------------------------------
    // Compute reference result on CPU
    // --------------------------------------------------------

    cpuMatMul(
        h_A,
        h_B,
        h_C_reference
    );


    // --------------------------------------------------------
    // Compare GPU and CPU results
    // --------------------------------------------------------

    float maxError = 0.0f;

    int wrongValues = 0;

    for (int i = 0; i < N * N; i++)
    {
        float error =
            fabs(
                h_C[i] -
                h_C_reference[i]
            );

        if (error > maxError)
        {
            maxError = error;
        }

        if (error > 0.5f)
        {
            wrongValues++;
        }
    }


    // --------------------------------------------------------
    // Print information
    // --------------------------------------------------------

    printf("\n");
    printf("========================================\n");
    printf("Tensor Core Matrix Multiplication\n");
    printf("========================================\n");

    printf("Matrix size        : 64 x 64\n");
    printf("Tensor Core tile   : 16 x 16\n");
    printf("Tiles per dimension: 4\n");
    printf("Total output tiles : 16\n");
    printf("Threads per block  : 32\n");
    printf("Grid               : 4 x 4\n");
    printf("Tensor Core MMA ops: 64\n");

    printf("\n");

    printf(
        "Maximum error      : %f\n",
        maxError
    );

    printf(
        "Wrong values       : %d\n",
        wrongValues
    );


    if (wrongValues == 0)
    {
        printf("\nRESULT: CORRECT\n");
    }
    else
    {
        printf("\nRESULT: INCORRECT\n");
    }


    // --------------------------------------------------------
    // Print a small part of C
    // --------------------------------------------------------

    printf("\nFirst 4 x 4 elements of C:\n");

    for (int i = 0; i < 4; i++)
    {
        for (int j = 0; j < 4; j++)
        {
            printf(
                "%8.2f ",
                h_C[i * N + j]
            );
        }

        printf("\n");
    }


    // --------------------------------------------------------
    // Free memory
    // --------------------------------------------------------

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    free(h_A);
    free(h_B);
    free(h_C);
    free(h_C_reference);


    return 0;
}
