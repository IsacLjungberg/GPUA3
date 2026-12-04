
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

#define CHECK(call) do {                                 \
    cudaError_t err = (call);                            \
    if (err != cudaSuccess) {                            \
        std::fprintf(stderr, "CUDA error: %s (%s:%d)\n", \
                     cudaGetErrorString(err), __FILE__, __LINE__); \
        std::exit(1);                                    \
    }                                                    \
} while (0)

#define TILE_DIM 32
#define TILE_K   32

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

__global__ void wmma_gemm(float* a, float* b, float* c, int m, int n, int p, int tileX, int tileY) {
	int x = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y * blockDim.y + threadIdx.y;
	
	//allocate shared memory
	extern __shared__ float shmem[];
	int tileK = min(tileX, tileY);
	float* sh_A = (float*)shmem;
	float* sh_B = (float*)&sh_A[tileY * tileK];

	float value = 0.0f;

	for(int phase = 0; phase < (n + tileK - 1) / tileK; phase++) {
		//load A tile into shared memory
		if (threadIdx.x < tileK) {
			//check in case n/tileK doesn't divide evenly
			if (y < m && (phase * tileK + threadIdx.x) < n) {
				sh_A[threadIdx.y * tileK + threadIdx.x] = a[y * n + phase * tileK + threadIdx.x];
			} else {
				sh_A[threadIdx.y * tileK + threadIdx.x] = 0.0f;
			}
		}
		
		// load B tile into shared memory
		if (threadIdx.y < tileK){
			//check in case n/tileK doesn't divide evenly
			if (x < p && (phase * tileK + threadIdx.y) < n) {
				sh_B[threadIdx.y * tileX + threadIdx.x] = b[(phase * tileK + threadIdx.y) * p + x];
			
			} else {
				sh_B[threadIdx.y * tileX + threadIdx.x] = 0.0f;
			}
		}
		//sync to make sure all threads have loaded their data into shared memory
		__syncthreads();

		//compute partial sum for current tile
		for(int k = 0; k < tileK; k++) {
			value += sh_A[threadIdx.y * tileK + k] * sh_B[k * tileX + threadIdx.x];
		}
		__syncthreads();


	}
	//write result to global memory
	if (y < m && x < p) {
		c[y * p + x] = value;
	}
}

__global__ void tiled_gemm(float* a, float* b, float* c, int m, int n, int p, int tileX, int tileY) {
	int x = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y * blockDim.y + threadIdx.y;
	
	//allocate shared memory
	extern __shared__ float shmem[];
	int tileK = min(tileX, tileY);
	float* sh_A = (float*)shmem;
	float* sh_B = (float*)&sh_A[tileY * tileK];

	float value = 0.0f;

	for(int phase = 0; phase < (n + tileK - 1) / tileK; phase++) {
		//load A tile into shared memory
		if (threadIdx.x < tileK) {
			//check in case n/tileK doesn't divide evenly
			if (y < m && (phase * tileK + threadIdx.x) < n) {
				sh_A[threadIdx.y * tileK + threadIdx.x] = a[y * n + phase * tileK + threadIdx.x];
			} else {
				sh_A[threadIdx.y * tileK + threadIdx.x] = 0.0f;
			}
		}
		
		// load B tile into shared memory
		if (threadIdx.y < tileK){
			//check in case n/tileK doesn't divide evenly
			if (x < p && (phase * tileK + threadIdx.y) < n) {
				sh_B[threadIdx.y * tileX + threadIdx.x] = b[(phase * tileK + threadIdx.y) * p + x];
			
			} else {
				sh_B[threadIdx.y * tileX + threadIdx.x] = 0.0f;
			}
		}
		//sync to make sure all threads have loaded their data into shared memory
		__syncthreads();

		//compute partial sum for current tile
		for(int k = 0; k < tileK; k++) {
			value += sh_A[threadIdx.y * tileK + k] * sh_B[k * tileX + threadIdx.x];
		}
		__syncthreads();


	}
	//write result to global memory
	if (y < m && x < p) {
		c[y * p + x] = value;
	}
}

void reference_implementation(float* a, float* b, float* c, int m, int n, int p) {
	for (int i = 0; i < m; i++) {
		for (int j = 0; j < p; j++) {
			float sum = 0.0f;
			for (int k = 0; k < n; k++) {
				sum += a[i * n + k] * b[k * p + j];
			}
			c[i * p + j] = sum;
		}
	}
}

int main(int argc, char** argv) {
	int m = 5;
	int n = 7;
	int p = 3;
	const int threadsPerBlock[2] = {16, 16};
	const int tileConfigs[][2] = { {32, 32} };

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
		a[i] = round(dist(rng));
	}
	for (int i = 0; i < n * p; i++) {
		b[i] = round(dist(rng));
	}

	// reference implementation on CPU
	double iStart = cpuSecond();
	reference_implementation(a.data(), b.data(), c_reference.data(), m, n, p);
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
	for (int i = 0; i < m * p; i++) {
		if (fabsf(c_reference[i] - c[i]) > 1e-5) {
			if (equal) printf("Mismatch at index %d: c = %f, c_tiled = %f\n", i, c_reference[i], c[i]); //print only the first mismatch
			equal = false;
		}
	}
	printf("matmul naive, threadsPerBlock: (%d, %d), grid: (%d, %d) time: %.3f ms result: %s\n", threadsPerBlock[0], threadsPerBlock[1], grid.x, grid.y, kernel_ms, equal ? " (PASSED)" : " (FAILED)");
	printf("CSV,%s,%d,%d,%d,%.3f,%s\n", "matmul naive", m, n, p, kernel_ms, equal ? "PASSED" : "FAILED");

	// tiled matrix multiplication implementation.
	const int numTileConfigs = sizeof(tileConfigs) / sizeof(tileConfigs[0]);
	for(int i = 0; i < numTileConfigs; i++) {
		const int tileX = tileConfigs[i][0];
		const int tileY = tileConfigs[i][1];

		dim3 grid_tiled((p + tileX - 1) / tileX, (m + tileY - 1) / tileY);
		dim3 tpb_tiled(tileX, tileY);
		//shared memory allocation for two tiles (A and B)
		int tileK = min(tileX, tileY);
		int sharedMemSize = (tileK * tileY + tileK * tileX) * sizeof(float);

		// kernel warmup
		for (int j = 0; j < warmupRuns; j++) {
	 		tiled_gemm << <grid_tiled, tpb_tiled, sharedMemSize >> > (d_a, d_b, d_c_tiled, m, n, p, tileX, tileY);
		}
		CHECK(cudaGetLastError());
		CHECK(cudaDeviceSynchronize());
		CHECK(cudaMemset(d_c_tiled, 0, sizeMP));

		CHECK(cudaEventRecord(start));
		tiled_gemm << <grid_tiled, tpb_tiled, sharedMemSize >> > (d_a, d_b, d_c_tiled, m, n, p, tileX, tileY);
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
		bool equal_c_tiled = true;
		for (int j = 0; j < m * p; j++) {
			if (fabsf(c_reference[j] - c_tiled[j]) > 1e-5) {
				if (equal_c_tiled) printf("Mismatch at index %d: c = %f, c_tiled = %f\n", j, c_reference[j], c_tiled[j]);
				equal_c_tiled = false;
			}
		}
		printf("matmul tiled, tileX: %d, tileY: %d, grid: (%d, %d) time: %.3f ms result: %s\n", tileX, tileY, grid_tiled.x, grid_tiled.y, kernel_ms, equal_c_tiled ? " (PASSED)" : " (FAILED)");
		printf("CSV,%s,%d,%d,%d,%d,%d,%.3f,%s\n", "matmul tiled", m, n, p, tileX, tileY, kernel_ms, equal_c_tiled ? "PASSED" : "FAILED");
	}

	CHECK(cudaEventDestroy(start));
	CHECK(cudaEventDestroy(stop));

	CHECK(cudaFree(d_a));
	CHECK(cudaFree(d_b));
	CHECK(cudaFree(d_c));
	CHECK(cudaFree(d_c_tiled));
	return 0;
}
