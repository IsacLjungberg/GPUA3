
#include <stdio.h>
#include <random>
#include <stdlib.h>
#include <nvtx3/nvToolsExt.h>

#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t err = (call);                                          \
        if (err != cudaSuccess) {                                          \
            fprintf(stderr, "CUDA error %s:%d: %s\n",                      \
                    __FILE__, __LINE__, cudaGetErrorString(err));          \
            exit(1);                                                       \
        }                                                                  \
    } while (0)

#define CEIL_DIV(M, N) (((M) + (N)-1) / (N))


#define NUM_BINS 4096

#ifdef USE_GAUSSIAN
  #define GAUSS_MEAN   (NUM_BINS / 2.0)   // centre of the bins: 2048
  #define GAUSS_STDDEV (NUM_BINS / 16.0)   // 512, so ±4σ covers 0..4095
#endif

__global__ void histogram_kernel_improved2ShareMem(unsigned int *input, unsigned int *bins,
                                 unsigned int num_elements,
                                 unsigned int num_bins,
                                 unsigned int inputValuesPerThread) {

//@@ Insert code below to compute histogram of input using shared memory and atomics
  __shared__ unsigned int localBins[NUM_BINS];

  int index = blockIdx.x * blockDim.x + threadIdx.x;

  int binsPerBlock = NUM_BINS / blockDim.x;

  int threadBinStartIndex = threadIdx.x * binsPerBlock;

  //first phase, zero local bins
  for(int i = 0; i < binsPerBlock; i++){
    localBins[threadBinStartIndex + i] = 0;
  }

  __syncthreads();

  int startInputIndex = index * inputValuesPerThread;

  //second phase, add to local bins
  for(int i = 0; i < inputValuesPerThread; i++){
    int currentIndex = startInputIndex + i;
    if(currentIndex < num_elements){
      atomicAdd(&localBins[input[currentIndex]], 1);
    }
  }

  __syncthreads();

  //third phase, add to global bins
  for(int i = 0; i < 16; i++){
    if(localBins[threadBinStartIndex + i] != 0){
      atomicAdd(&bins[threadBinStartIndex + i], localBins[threadBinStartIndex + i]);
    }
  }
}

__global__ void histogram_kernel_improved1ShareMem(unsigned int *input, unsigned int *bins,
                                 unsigned int num_elements,
                                 unsigned int num_bins,
                                 unsigned int inputValuesPerThread) {

//@@ Insert code below to compute histogram of input using shared memory and atomics
  __shared__ unsigned int localBins[NUM_BINS];

  int index = blockIdx.x * blockDim.x + threadIdx.x;

  int binsPerBlock = NUM_BINS / blockDim.x;

  int threadBinStartIndex = threadIdx.x * binsPerBlock;

  //first phase, zero local bins
  for(int i = 0; i < binsPerBlock; i++){
    localBins[threadBinStartIndex + i] = 0;
  }

  __syncthreads();

  int startInputIndex = index * inputValuesPerThread;

  //second phase, add to local bins
  for(int i = 0; i < inputValuesPerThread; i++){
    int currentIndex = startInputIndex + i;
    if(currentIndex < num_elements){
      atomicAdd(&localBins[input[currentIndex]], 1);
    }
  }

  __syncthreads();

  //third phase, add to global bins
  for(int i = 0; i < 16; i++){
    atomicAdd(&bins[threadBinStartIndex + i], localBins[threadBinStartIndex + i]);
  }
}

__global__ void histogram_kernel_shareMem(unsigned int *input, unsigned int *bins,
                                 unsigned int num_elements,
                                 unsigned int num_bins) {

//@@ Insert code below to compute histogram of input using shared memory and atomics
  __shared__ unsigned int localBins[NUM_BINS];

  int index = blockIdx.x * blockDim.x + threadIdx.x;

  int binsPerBlock = NUM_BINS / blockDim.x;

  int threadBinStartIndex = threadIdx.x * binsPerBlock;

  //first phase, zero local bins
  for(int i = 0; i < binsPerBlock; i++){
    localBins[threadBinStartIndex + i] = 0;
  }

  __syncthreads();

  //second phase, add to local bins
  if(index < num_elements){
    atomicAdd(&localBins[input[index]], 1);
  }

  __syncthreads();

  //third phase, add to global bins
  for(int i = 0; i < 16; i++){
    atomicAdd(&bins[threadBinStartIndex + i], localBins[threadBinStartIndex + i]);
  }
}


__global__ void histogram_kernel(unsigned int *input, unsigned int *bins,
                                 unsigned int num_elements,
                                 unsigned int num_bins) {

//@@ Insert code below to compute histogram of input using shared memory and atomics
  int i = blockIdx.x * blockDim.x + threadIdx.x;

  if(i < num_elements){
    atomicAdd(&bins[input[i]], 1);
  }
}


__global__ void convert_kernel(unsigned int *bins, unsigned int num_bins) {

//@@ Insert code below to clean up bins that saturate at 127

  int index = blockIdx.x * blockDim.x + threadIdx.x;

  if(index < num_bins){
    if(bins[index] > 127) bins[index] = 127;
  }
}

void histogram_improved2ShareMem(int inputLength, unsigned int *deviceInput, unsigned int *deviceBins){
    int threadsPerBlock = 256;

    //in this version, each thread runs over several input values
    int inputValuesPerThread = 64;

    //@@ Initialize the grid and block dimensions here
    //fewer equal size blocks, more work per thread
    dim3 gridDimHistogram(CEIL_DIV(inputLength, threadsPerBlock * inputValuesPerThread));
    dim3 blockDimHistogram(threadsPerBlock);

    nvtxRangePushA("Histogram improved share 2");
    //@@ Launch the GPU Kernel here
    histogram_kernel_improved2ShareMem<<<gridDimHistogram, blockDimHistogram>>>(deviceInput, deviceBins, inputLength,
      NUM_BINS, inputValuesPerThread);

    CUDA_CHECK(cudaDeviceSynchronize());
    nvtxRangePop();

    CUDA_CHECK(cudaGetLastError());
}


void histogram_improved1ShareMem(int inputLength, unsigned int *deviceInput, unsigned int *deviceBins){
    int threadsPerBlock = 256;

    //in this version, each thread runs over several input values
    int inputValuesPerThread = 64;

    //@@ Initialize the grid and block dimensions here
    //fewer equal size blocks, more work per thread
    dim3 gridDimHistogram(CEIL_DIV(inputLength, threadsPerBlock * inputValuesPerThread));
    dim3 blockDimHistogram(threadsPerBlock);

    nvtxRangePushA("Histogram improved share 1");
    //@@ Launch the GPU Kernel here
    histogram_kernel_improved1ShareMem<<<gridDimHistogram, blockDimHistogram>>>(deviceInput, deviceBins, inputLength,
      NUM_BINS, inputValuesPerThread);

    CUDA_CHECK(cudaDeviceSynchronize());
    nvtxRangePop();

    CUDA_CHECK(cudaGetLastError());
}


void histogram_shareMem(int inputLength, unsigned int *deviceInput, unsigned int *deviceBins){
    int threadsPerBlock = 256;

    //@@ Initialize the grid and block dimensions here
    dim3 gridDimHistogram(CEIL_DIV(inputLength, threadsPerBlock));
    dim3 blockDimHistogram(threadsPerBlock);

    nvtxRangePushA("Histogram share");
    //@@ Launch the GPU Kernel here
    histogram_kernel_shareMem<<<gridDimHistogram, blockDimHistogram>>>(deviceInput, deviceBins, inputLength, NUM_BINS);

    CUDA_CHECK(cudaDeviceSynchronize());
    nvtxRangePop();

    CUDA_CHECK(cudaGetLastError());
}

void histogram_base(int inputLength, unsigned int *deviceInput, unsigned int *deviceBins){
    int threadsPerBlock = 256;

    //@@ Initialize the grid and block dimensions here
    dim3 gridDimHistogram(CEIL_DIV(inputLength, threadsPerBlock));
    dim3 blockDimHistogram(threadsPerBlock);

    nvtxRangePushA("Histogram base");
    //@@ Launch the GPU Kernel here
    histogram_kernel<<<gridDimHistogram, blockDimHistogram>>>(deviceInput, deviceBins, inputLength, NUM_BINS);

    CUDA_CHECK(cudaDeviceSynchronize());
    nvtxRangePop();

    CUDA_CHECK(cudaGetLastError());
}

int main(int argc, char **argv) {
  
  int inputLength;
  unsigned int *hostInput;
  unsigned int *hostBins;
  unsigned int *resultRef;
  unsigned int *deviceInput;
  unsigned int *deviceBins;

  //@@ Insert code below to read in inputLength from args

  int mode = atoi(argv[1]);
  inputLength = atoi(argv[2]);

  printf("The input length is %d\n", inputLength);
  
  int failCount = 0;

  for(int k = 0; k < 1; k++){
    //@@ Insert code below to allocate Host memory for input and output
    hostInput = (unsigned int *)malloc(inputLength * sizeof(unsigned int));
    hostBins  = (unsigned int *)malloc(NUM_BINS * sizeof(unsigned int));
    resultRef = (unsigned int *)calloc(NUM_BINS, sizeof(unsigned int));

    //@@ Insert code below to initialize hostInput to random numbers whose values range from 0 to (NUM_BINS - 1)
    #ifdef USE_GAUSSIAN
      std::mt19937 gen(67 + k);
      std::normal_distribution<double> dist(GAUSS_MEAN, GAUSS_STDDEV);
      for (int i = 0; i < inputLength; i++) {
        int v;
        do { v = (int)dist(gen); } while (v < 0 || v >= NUM_BINS);
        hostInput[i] = (unsigned int)v;
      }
    #else
        srand(67 + k);
        for (int i = 0; i < inputLength; i++) {
          hostInput[i] = rand() % NUM_BINS;
        }
    #endif

    //@@ Insert code below to create reference result in CPU
    for(int i = 0; i < inputLength; i++){
      if(resultRef[hostInput[i]] < 127){
        resultRef[hostInput[i]]++;
      }
    }


    //@@ Insert code below to allocate GPU memory here
    CUDA_CHECK(cudaMalloc(&deviceInput, inputLength * sizeof(unsigned int)));
    CUDA_CHECK(cudaMalloc(&deviceBins, NUM_BINS * sizeof(unsigned int)));

    //@@ Insert code to Copy memory to the GPU here
    CUDA_CHECK(cudaMemcpy(deviceInput, hostInput, inputLength * sizeof(unsigned int), cudaMemcpyHostToDevice));

    //@@ Insert code to initialize GPU results
    CUDA_CHECK(cudaMemset(deviceBins, 0, NUM_BINS * sizeof(unsigned int)));

    CUDA_CHECK(cudaDeviceSynchronize());

    switch (mode) {
      case 0:
        histogram_base(inputLength, deviceInput, deviceBins);
        break;
      case 1:
        histogram_shareMem(inputLength, deviceInput, deviceBins);
        break;
      case 2:
        histogram_improved1ShareMem(inputLength, deviceInput, deviceBins);
        break;
      case 3:
        histogram_improved2ShareMem(inputLength, deviceInput, deviceBins);
        break;
    }

    //@@ Initialize the second grid and block dimensions here
    int threadsPerBlockConvert = 256;

    dim3 gridDimConvert(CEIL_DIV(NUM_BINS, threadsPerBlockConvert));
    dim3 blockDimConvert(threadsPerBlockConvert);

    nvtxRangePushA("Convert");
    //@@ Launch the second GPU Kernel here
    convert_kernel<<<gridDimConvert, blockDimConvert>>>(deviceBins, NUM_BINS);

    CUDA_CHECK(cudaDeviceSynchronize());
    nvtxRangePop();

    CUDA_CHECK(cudaGetLastError());

    //@@ Copy the GPU memory back to the CPU here
    CUDA_CHECK(cudaMemcpy(hostBins, deviceBins, NUM_BINS * sizeof(unsigned int), cudaMemcpyDeviceToHost));

    //@@ Insert code below to compare the output with the reference
    #ifdef PRINT_BINS
      FILE *f = NULL;
      if (k == 0) f = fopen("bins.txt", "w");
    #endif

    for(int i = 0; i < NUM_BINS; i++){
      #ifdef PRINT_BINS
        if (f) fprintf(f, "%u\n", hostBins[i]);
      #endif

      if(resultRef[i] != hostBins[i]){
        failCount++;
      }
    }

    #ifdef PRINT_BINS
      if (f) fclose(f);
    #endif


    //@@ Free the GPU memory here
    CUDA_CHECK(cudaFree(deviceInput));
    CUDA_CHECK(cudaFree(deviceBins));

    //@@ Free the CPU memory here
    free(hostInput);
    free(hostBins);
    free(resultRef);

  }

  printf("Fails: %d\n", failCount);

  return 0;
}

