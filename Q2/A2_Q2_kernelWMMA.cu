
#include "cuda_runtime.h"
#include "device_launch_parameters.h"

#include <stdio.h>
#include <cstdlib>
#include <stdlib.h>
#include <cstdio>
#include <vector>
#include <random>
#include <sys/time.h>
#include <cmath>

#include <mma.h>
#include <cuda_fp16.h>
using namespace nvcuda;

#define CHECK(call) do {                                 \
    cudaError_t err = (call);                            \
    if (err != cudaSuccess) {                            \
        std::fprintf(stderr, "CUDA error: %s (%s:%d)\n", \
                     cudaGetErrorString(err), __FILE__, __LINE__); \
        std::exit(1);                                    \
    }                                                    \
} while (0)

#ifndef WARPS_PER_SIDE
	#define WARPS_PER_SIDE 2
#endif
#define TILE_DIM (16 * WARPS_PER_SIDE)
#define TILE_K (32)

#if (WARPS_PER_SIDE != 1 && WARPS_PER_SIDE != 2 && WARPS_PER_SIDE != 4)
	#error "WARPS_PER_SIDE must be 1, 2, or 4"
#endif

double cpuSecond() {
   struct timeval tp;
   gettimeofday(&tp,NULL);
   return ((double)tp.tv_sec + (double)tp.tv_usec*1.e-6);
}

__global__ void matmul(float* a, float* b, float* c, int m, int n, int p) {
	int x = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y * blockDim.y + threadIdx.y;

	if (y < m && x < p) {
		float sum = 0.0f;
		for (int j = 0; j < n; j++) {
			sum += a[y * n + j] * b[j * p + x];
		}
		c[y * p + x] = sum;
	}
}

__global__ void wmma_gemm(float* a, float* b, float* c, int m, int n, int p) {
	int warpId = threadIdx.x / 32;
	int warpRow = warpId / WARPS_PER_SIDE;
	int warpColumn = warpId % WARPS_PER_SIDE;

	int blockStartRow = blockIdx.y * TILE_DIM;
	int blockStartColumn = blockIdx.x * TILE_DIM;
	
	//allocate shared memory
	__shared__ half sh_A[TILE_DIM * TILE_K];
	__shared__ half sh_B[TILE_K * TILE_DIM];
	__shared__ float sh_Out[TILE_DIM * TILE_DIM];

	wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> aFrag;

	wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> bFrag;

	wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;

	wmma::fill_fragment(acc, 0.0f);

	for(int phase = 0; phase < (n + TILE_K - 1) / TILE_K; phase++) {
		int kStart = phase * TILE_K;

		for(int i = 0; i < (TILE_DIM * TILE_K / blockDim.x); i++){
			//position this pass on this thread copies into shared data
			int sharedPos = threadIdx.x + i * blockDim.x;

			int globalRow = blockStartRow + sharedPos / TILE_K;

			int globalColumn = kStart + sharedPos % TILE_K;

			if(globalRow < m && globalColumn < n){
				sh_A[sharedPos] = __float2half(a[globalRow * n + globalColumn]);
			} else {
				sh_A[sharedPos] = __float2half(0.0f);
			}
		}

		for(int i = 0; i < (TILE_DIM * TILE_K / blockDim.x); i++){
			//position this pass on this thread copies into shared data
			int sharedPos = threadIdx.x + i * blockDim.x;

			int globalRow = kStart + sharedPos / TILE_DIM;

			int globalColumn = blockStartColumn + sharedPos % TILE_DIM;

			if(globalRow < n && globalColumn < p){
				sh_B[sharedPos] = __float2half(b[globalRow * p + globalColumn]);
			} else {
				sh_B[sharedPos] = __float2half(0.0f);
			}
		}

		//sync to make sure all threads have loaded their data into shared memory
		__syncthreads();

		//compute partial sum for current tile

		for(int i = 0; i < 2; i++){
			half* aFragStart = sh_A + warpRow * 16 * TILE_K + i * 16;

			wmma::load_matrix_sync(aFrag, aFragStart, TILE_K);

			half* bFragStart = sh_B + i * 16 * TILE_DIM + warpColumn * 16;

			wmma::load_matrix_sync(bFrag, bFragStart, TILE_DIM);

			wmma::mma_sync(acc, aFrag, bFrag, acc);
		}

		__syncthreads();
	}

	float* outBufferWarpStart = sh_Out + warpRow * 16 * TILE_DIM + warpColumn * 16;

	wmma::store_matrix_sync(outBufferWarpStart, acc, TILE_DIM, wmma::mem_row_major);

	__syncthreads();

	//write result to global memory
	for(int i = 0; i < (TILE_DIM * TILE_DIM / blockDim.x); i++){
		//position this pass on this thread copies into shared data
		int sharedPos = threadIdx.x + i * blockDim.x;

		int globalRow = blockStartRow + sharedPos / TILE_DIM;

		int globalColumn = blockStartColumn + sharedPos % TILE_DIM;

		if(globalRow < m && globalColumn < p){
			c[globalRow * p + globalColumn] = sh_Out[sharedPos];
		}
	}
}

void reference_implementation(float* a, float* b, float* c, int m, int n, int p) {
	for (int i = 0; i < m; i++) {
		for (int j = 0; j < p; j++) {
			double sum = 0.0;
			for (int k = 0; k < n; k++) {
				sum += (double)a[i * n + k] * (double)b[k * p + j];
			}
			c[i * p + j] = (float)sum;
		}
	}
}

int main(int argc, char** argv) {
	int m = 5;
	int n = 7;
	int p = 3;
	//only used for naive comparison
	const int threadsPerBlock[2] = {16, 16};

	if (argc > 3) {
		m = atoi(argv[1]);
		if (m <= 0) {
			printf("Invalid matrix dimension m: %d\n", m);
			return 1;
		}
		n = atoi(argv[2]);
		if (n <= 0) {
			printf("Invalid matrix dimension n: %d\n", n);
			return 1;
		}
		p = atoi(argv[3]);
		if (p <= 0) {
			printf("Invalid matrix dimension p: %d\n", p);
			return 1;
		}
	}
	int warmupRuns = 5;
	bool profileMode = (argc > 4 && atoi(argv[4]) == 1);
	if (profileMode) {
		warmupRuns = 0;
	}

	const int sizeMN = m * n * sizeof(float);
	const int sizeNP = n * p * sizeof(float);
	const int sizeMP = m * p * sizeof(float);

	cudaEvent_t start, stop;
	CHECK(cudaEventCreate(&start));
	CHECK(cudaEventCreate(&stop));
	float h2d_ms = 0.0f;
	float kernel_ms = 0.0f;
	float d2h_ms = 0.0f;

	std::mt19937 rng(0);
	std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
	std::vector<float> a(m * n), b(n * p), c(m * p, 0.0), c_tiled(m * p, 0.0), c_reference(m * p, 0.0);
	for (int i = 0; i < m * n; i++) {
		a[i] = dist(rng);
	}
	for (int i = 0; i < n * p; i++) {
		b[i] = dist(rng);
	}

	// reference implementation on CPU
	double iStart = cpuSecond();
	//reference_implementation(a.data(), b.data(), c_reference.data(), m, n, p);
	double iElaps = cpuSecond() - iStart;
	printf("Reference implementation time: %.3f ms \n", iElaps * 1000);
	printf("CSV,%s,%d,%d,%d,%.3f\n", "CPU implementation", m, n, p, iElaps * 1000);

	float* d_a, * d_b, * d_c, * d_c_tiled;
	CHECK(cudaMalloc((void**)&d_a, sizeMN));
	CHECK(cudaMalloc((void**)&d_b, sizeNP));
	CHECK(cudaMalloc((void**)&d_c, sizeMP));
	CHECK(cudaMalloc((void**)&d_c_tiled, sizeMP));


	// naive matrix multiplication implementation from assignment 1.
	CHECK(cudaEventRecord(start));
	CHECK(cudaMemcpy(d_a, a.data(), sizeMN,
		cudaMemcpyHostToDevice));
	CHECK(cudaMemcpy(d_b, b.data(), sizeNP,
		cudaMemcpyHostToDevice));
	CHECK(cudaEventRecord(stop));
	CHECK(cudaEventSynchronize(stop));
	CHECK(cudaEventElapsedTime(&h2d_ms, start, stop));

	dim3 grid((p + threadsPerBlock[0] - 1) / threadsPerBlock[0], (m + threadsPerBlock[1] - 1) / threadsPerBlock[1]);
	dim3 tpb(threadsPerBlock[0], threadsPerBlock[1]);
	// warmup
	if(!profileMode) {
		double wStart = cpuSecond();
		while (cpuSecond() - wStart < 1.5) {
			matmul << <grid, tpb >> > (d_a, d_b, d_c, m, n, p);
			CHECK(cudaDeviceSynchronize());
		}
	}
	CHECK(cudaGetLastError());
	CHECK(cudaMemset(d_c, 0, sizeMP));

	//measurement
	CHECK(cudaEventRecord(start));
	matmul << <grid, tpb >> > (d_a, d_b, d_c, m, n, p);
	CHECK(cudaGetLastError());
	CHECK(cudaEventRecord(stop));
	CHECK(cudaEventSynchronize(stop));
	CHECK(cudaEventElapsedTime(&kernel_ms, start, stop));
	CHECK(cudaEventRecord(start));
	CHECK(cudaMemcpy(c.data(), d_c, sizeMP,
		cudaMemcpyDeviceToHost));
	CHECK(cudaEventRecord(stop));
	CHECK(cudaEventSynchronize(stop));
	CHECK(cudaEventElapsedTime(&d2h_ms, start, stop));
	bool equal = true;
	double sumAbsErr = 0.0;
	for (int i = 0; i < m * p; i++) {
		double diff = fabs((double)c_reference[i] - (double)c[i]);
		sumAbsErr += diff;
		if (diff > 1e-5) {
			if (equal) printf("Mismatch at index %d: c = %f, c_tiled = %f\n", i, c_reference[i], c[i]); //print only the first mismatch
			equal = false;
		}
	}
	double avgAbsErr = sumAbsErr / ((double)m * (double)p);
	printf("matmul naive, threadsPerBlock: (%d, %d), grid: (%d, %d) time: %.3f ms avg abs err: %e result: %s\n", threadsPerBlock[0], threadsPerBlock[1], grid.x, grid.y, kernel_ms, avgAbsErr, equal ? " (PASSED)" : " (FAILED)");
	printf("CSV,%s,%d,%d,%d,%.3f,%e,%s\n", "matmul naive", m, n, p, kernel_ms, avgAbsErr, equal ? "PASSED" : "FAILED");

	dim3 grid_tiled((p + TILE_DIM - 1) / TILE_DIM, (m + TILE_DIM - 1) / TILE_DIM);
	dim3 tpb_tiled(32 * WARPS_PER_SIDE * WARPS_PER_SIDE);

	// kernel warmup
	for (int j = 0; j < warmupRuns; j++) {
		wmma_gemm << <grid_tiled, tpb_tiled >> > (d_a, d_b, d_c_tiled, m, n, p);
	}
	CHECK(cudaGetLastError());
	CHECK(cudaDeviceSynchronize());
	CHECK(cudaMemset(d_c_tiled, 0, sizeMP));

	CHECK(cudaEventRecord(start));
	wmma_gemm << <grid_tiled, tpb_tiled >> > (d_a, d_b, d_c_tiled, m, n, p);
	CHECK(cudaGetLastError());
	CHECK(cudaEventRecord(stop));
	CHECK(cudaEventSynchronize(stop));
	CHECK(cudaEventElapsedTime(&kernel_ms, start, stop));

	CHECK(cudaEventRecord(start));
	CHECK(cudaMemcpy(c_tiled.data(), d_c_tiled, sizeMP,
		cudaMemcpyDeviceToHost));
	CHECK(cudaEventRecord(stop));
	CHECK(cudaEventSynchronize(stop));
	CHECK(cudaEventElapsedTime(&d2h_ms, start, stop));

	//check if c and c_tiled are equal
	/*
	bool equal_c_tiled = true;
	for (int j = 0; j < m * p; j++) {
		if (fabsf(c_reference[j] - c_tiled[j]) > 1e-5) {
			if (equal_c_tiled) printf("Mismatch at index %d: c = %f, c_tiled = %f\n", j, c_reference[j], c_tiled[j]);
			equal_c_tiled = false;
		}
	}
	*/
		bool equal_c_tiled = true;
	double sumAbsErr_tiled = 0.0;
	for (int j = 0; j < m * p; j++) {
		double diff = fabs((double)c_reference[j] - (double)c_tiled[j]);
		sumAbsErr_tiled += diff;
		if (diff > 1e-5) {
			if (equal_c_tiled) printf("Mismatch at index %d: c = %f, c_tiled = %f\n", j, c_reference[j], c_tiled[j]);
			equal_c_tiled = false;
		}
	}
	double avgAbsErr_tiled = sumAbsErr_tiled / ((double)m * (double)p);
	printf("matmul WMMA, TILE_DIM: %d, WARPS_PER_SIDE: %d, grid: (%d, %d) time: %.3f ms avg abs err: %e result: %s\n", TILE_DIM, WARPS_PER_SIDE, grid_tiled.x, grid_tiled.y, kernel_ms, avgAbsErr_tiled, equal_c_tiled ? " (PASSED)" : " (FAILED)");
	printf("CSV,%s,%d,%d,%d,%d,%d,%.3f,%e,%s\n", "matmul WMMA", m, n, p, TILE_DIM, WARPS_PER_SIDE, kernel_ms, avgAbsErr_tiled, equal_c_tiled ? "PASSED" : "FAILED");

	CHECK(cudaEventDestroy(start));
	CHECK(cudaEventDestroy(stop));

	CHECK(cudaFree(d_a));
	CHECK(cudaFree(d_b));
	CHECK(cudaFree(d_c));
	CHECK(cudaFree(d_c_tiled));
	return 0;
}
