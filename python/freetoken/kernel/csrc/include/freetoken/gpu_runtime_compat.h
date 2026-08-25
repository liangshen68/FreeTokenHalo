#pragma once

#if defined(FREETOKEN_USE_HIP)
#include <hip/hip_runtime_api.h>

using ftGpuError_t = hipError_t;
using ftGpuStream_t = hipStream_t;

#define FT_GPU_SUCCESS hipSuccess
#define FT_GPU_CB
#define ftGpuFreeHost hipHostFree
#define ftGpuMallocHost(ptr, size) hipHostMalloc((ptr), (size))
#define ftGpuHostAlloc(ptr, size, flags) hipHostMalloc((ptr), (size), (flags))
#define ftGpuHostAllocPortable hipHostMallocPortable
#define ftGpuHostAllocMapped hipHostMallocMapped
#define ftGpuHostGetDevicePointer hipHostGetDevicePointer
#define ftGpuHostRegister hipHostRegister
#define ftGpuHostRegisterPortable hipHostRegisterPortable
#define ftGpuHostRegisterMapped hipHostRegisterMapped
#define ftGpuGetDevice hipGetDevice
#define ftGpuGetErrorString hipGetErrorString
#define ftGpuLaunchHostFunc hipLaunchHostFunc
#define ftGpuStreamSynchronize hipStreamSynchronize

inline int ftGpuDriverVersion() {
  // HIP has hipDriverGetVersion, but CUDA-only callers interpret this as a CUDA
  // driver version. Return 0 so CUDA feature probes stay disabled on ROCm.
  return 0;
}

inline bool ftGpuHostPointerIdentity() {
  return false;
}

#else
#include <cuda_runtime_api.h>

using ftGpuError_t = cudaError_t;
using ftGpuStream_t = cudaStream_t;

#define FT_GPU_SUCCESS cudaSuccess
#define FT_GPU_CB CUDART_CB
#define ftGpuFreeHost cudaFreeHost
#define ftGpuMallocHost cudaMallocHost
#define ftGpuHostAlloc cudaHostAlloc
#define ftGpuHostAllocPortable cudaHostAllocPortable
#define ftGpuHostAllocMapped cudaHostAllocMapped
#define ftGpuHostGetDevicePointer cudaHostGetDevicePointer
#define ftGpuHostRegister cudaHostRegister
#define ftGpuHostRegisterPortable cudaHostRegisterPortable
#define ftGpuHostRegisterMapped cudaHostRegisterMapped
#define ftGpuGetDevice cudaGetDevice
#define ftGpuGetErrorString cudaGetErrorString
#define ftGpuLaunchHostFunc cudaLaunchHostFunc
#define ftGpuStreamSynchronize cudaStreamSynchronize

inline int ftGpuDriverVersion() {
  int version = 0;
  const ftGpuError_t err = cudaDriverGetVersion(&version);
  return err == FT_GPU_SUCCESS ? version : -1;
}

inline bool ftGpuHostPointerIdentity() {
  int device = 0;
  const ftGpuError_t err = cudaGetDevice(&device);
  if (err != FT_GPU_SUCCESS) {
    return false;
  }
  int uva = 0, reg = 0;
  cudaDeviceGetAttribute(&uva, cudaDevAttrUnifiedAddressing, device);
  cudaDeviceGetAttribute(&reg, cudaDevAttrCanUseHostPointerForRegisteredMem, device);
  return uva == 1 && reg == 1;
}
#endif
