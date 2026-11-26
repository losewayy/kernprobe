#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

extern "C" {

// 1. Clean scale kernel (bounds-checked)
__global__ void k_clean_scale_f32(const float* __restrict__ in, float* __restrict__ out, int64_t n, float scale) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = in[idx] * scale;
    }
}

__declspec(dllexport) int clean_scale_f32(const void* in_ptr, void* out_ptr, int64_t n, double scale) {
    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    if (blocks < 1) blocks = 1;
    k_clean_scale_f32<<<blocks, threads>>>((const float*)in_ptr, (float*)out_ptr, n, (float)scale);
    return (int)cudaGetLastError();
}

__declspec(dllexport) int clean_scale_f32_stream(const void* in_ptr, void* out_ptr, int64_t n, double scale, void* stream_ptr) {
    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    if (blocks < 1) blocks = 1;
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    k_clean_scale_f32<<<blocks, threads, 0, stream>>>((const float*)in_ptr, (float*)out_ptr, n, (float)scale);
    return (int)cudaGetLastError();
}

// 1b. Buggy out-of-bounds write kernel: writes 16 elements past n into canary guard!
__global__ void k_buggy_oob_write_f32(const float* __restrict__ in, float* __restrict__ out, int64_t n, float scale) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n + 16) {
        float v = (idx < n) ? in[idx] : 999.0f;
        out[idx] = v * scale;
    }
}

__declspec(dllexport) int buggy_oob_write_f32(const void* in_ptr, void* out_ptr, int64_t n, double scale) {
    int threads = 256;
    int blocks = (int)((n + 16 + threads - 1) / threads);
    if (blocks < 1) blocks = 1;
    k_buggy_oob_write_f32<<<blocks, threads>>>((const float*)in_ptr, (float*)out_ptr, n, (float)scale);
    return (int)cudaGetLastError();
}

// 2. Clean vs Buggy FP16 accumulation overflow (row reduction)
__global__ void k_buggy_f16_row_sum(const __half* __restrict__ in, __half* __restrict__ out, int64_t rows, int64_t cols) {
    int64_t r = blockIdx.x;
    if (r >= rows) return;
    __half acc = __float2half(0.0f);
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
        acc = __hadd(acc, in[r * cols + c]);
    }
    __shared__ __half smem[256];
    smem[threadIdx.x] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        __half total = __float2half(0.0f);
        for (int i = 0; i < (int)blockDim.x; ++i) {
            total = __hadd(total, smem[i]);
        }
        out[r] = total;
    }
}

__declspec(dllexport) int buggy_f16_row_sum(const void* in_ptr, void* out_ptr, int64_t rows, int64_t cols) {
    k_buggy_f16_row_sum<<<(int)rows, 256>>>((const __half*)in_ptr, (__half*)out_ptr, rows, cols);
    return (int)cudaGetLastError();
}

__global__ void k_clean_f16_row_sum_f32acc(const __half* __restrict__ in, __half* __restrict__ out, int64_t rows, int64_t cols) {
    int64_t r = blockIdx.x;
    if (r >= rows) return;
    float acc = 0.0f;
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
        acc += __half2float(in[r * cols + c]);
    }
    __shared__ float smem[256];
    smem[threadIdx.x] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (int i = 0; i < (int)blockDim.x; ++i) {
            total += smem[i];
        }
        out[r] = __float2half(total);
    }
}

__declspec(dllexport) int clean_f16_row_sum(const void* in_ptr, void* out_ptr, int64_t rows, int64_t cols) {
    k_clean_f16_row_sum_f32acc<<<(int)rows, 256>>>((const __half*)in_ptr, (__half*)out_ptr, rows, cols);
    return (int)cudaGetLastError();
}

// 3. Buggy missing sync: launches work on a separate non-default stream and skips stream sync
// while also running a volatile compute loop so nvcc cannot DCE it away and default stream observes stale output!
__global__ void k_delayed_write_f32(const float* __restrict__ in, float* __restrict__ out, int64_t n, int64_t spin_iters) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    volatile float acc = in[idx];
    for (int64_t k = 0; k < spin_iters; ++k) {
        acc = acc * 1.0000001f + 0.0000001f;
    }
    out[idx] = (acc < -1e30f) ? (float)acc : (in[idx] * 2.0f);
}

__declspec(dllexport) int buggy_missing_sync_f32(const void* in_ptr, void* out_ptr, int64_t n) {
    static cudaStream_t side_stream = nullptr;
    if (!side_stream) {
        cudaError_t err = cudaStreamCreateWithFlags(&side_stream, cudaStreamNonBlocking);
        if (err != cudaSuccess) return (int)err;
    }
    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    if (blocks < 1) blocks = 1;
    k_delayed_write_f32<<<blocks, threads, 0, side_stream>>>((const float*)in_ptr, (float*)out_ptr, n, 40000);
    // Deliberately omit cudaStreamSynchronize(side_stream)!
    return (int)cudaGetLastError();
}

// 4. Buggy stride omission vs clean 2D strided scale
__global__ void k_buggy_stride_omission_f32(const float* __restrict__ in, float* __restrict__ out, int64_t rows, int64_t cols) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = rows * cols;
    if (idx < total) {
        // Assumes contiguous row-major layout, ignoring input strides & storage offset
        out[idx] = in[idx] * 2.0f;
    }
}

__declspec(dllexport) int buggy_stride_omission_f32(const void* in_ptr, void* out_ptr, int64_t rows, int64_t cols) {
    int64_t total = rows * cols;
    int threads = 256;
    int blocks = (int)((total + threads - 1) / threads);
    if (blocks < 1) blocks = 1;
    k_buggy_stride_omission_f32<<<blocks, threads>>>((const float*)in_ptr, (float*)out_ptr, rows, cols);
    return (int)cudaGetLastError();
}

__global__ void k_clean_strided_2d_f32(
    const float* __restrict__ in,
    float* __restrict__ out,
    int64_t rows,
    int64_t cols,
    int64_t stride0,
    int64_t stride1
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = rows * cols;
    if (idx < total) {
        int64_t r = idx / cols;
        int64_t c = idx % cols;
        out[idx] = in[r * stride0 + c * stride1] * 2.0f;
    }
}

__declspec(dllexport) int clean_strided_2d_f32(
    const void* in_ptr,
    void* out_ptr,
    int64_t rows,
    int64_t cols,
    int64_t stride0,
    int64_t stride1
) {
    int64_t total = rows * cols;
    int threads = 256;
    int blocks = (int)((total + threads - 1) / threads);
    if (blocks < 1) blocks = 1;
    k_clean_strided_2d_f32<<<blocks, threads>>>((const float*)in_ptr, (float*)out_ptr, rows, cols, stride0, stride1);
    return (int)cudaGetLastError();
}

// 5. Buggy shared-memory race (missing __syncthreads() across 8 warps in a 256-thread block)
__global__ void k_buggy_shmem_race_sum(const float* __restrict__ in, float* __restrict__ out, int64_t rows, int64_t cols) {
    int64_t r = blockIdx.x;
    if (r >= rows) return;
    __shared__ volatile float smem[256];
    float local = 0.0f;
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
        local += in[r * cols + c];
    }
    smem[threadIdx.x] = local;
    // Deliberately omit __syncthreads() here!
    for (int offset = 128; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) {
            smem[threadIdx.x] = smem[threadIdx.x] + smem[threadIdx.x + offset];
        }
        // Deliberately omit __syncthreads() here too!
    }
    if (threadIdx.x == 0) {
        out[r] = smem[0];
    }
}

__declspec(dllexport) int buggy_shmem_race_sum(const void* in_ptr, void* out_ptr, int64_t rows, int64_t cols) {
    k_buggy_shmem_race_sum<<<(int)rows, 256>>>((const float*)in_ptr, (float*)out_ptr, rows, cols);
    return (int)cudaGetLastError();
}

__global__ void k_clean_shmem_sum(const float* __restrict__ in, float* __restrict__ out, int64_t rows, int64_t cols) {
    int64_t r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float smem[256];
    float local = 0.0f;
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
        local += in[r * cols + c];
    }
    smem[threadIdx.x] = local;
    __syncthreads();
    for (int offset = 128; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) {
            smem[threadIdx.x] += smem[threadIdx.x + offset];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out[r] = smem[0];
    }
}

__declspec(dllexport) int clean_shmem_sum(const void* in_ptr, void* out_ptr, int64_t rows, int64_t cols) {
    k_clean_shmem_sum<<<(int)rows, 256>>>((const float*)in_ptr, (float*)out_ptr, rows, cols);
    return (int)cudaGetLastError();
}

// 6. Buggy CUDA Graph-capture alloc: calls cudaMalloc/cudaFree during stream capture
__declspec(dllexport) int buggy_graph_capture_alloc(const void* in_ptr, void* out_ptr, int64_t n, void* stream_ptr) {
    float* tmp = nullptr;
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    cudaError_t err = cudaMalloc(&tmp, (size_t)n * sizeof(float));
    if (err != cudaSuccess) return (int)err;
    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    if (blocks < 1) blocks = 1;
    k_clean_scale_f32<<<blocks, threads, 0, stream>>>((const float*)in_ptr, tmp, n, 2.0f);
    k_clean_scale_f32<<<blocks, threads, 0, stream>>>(tmp, (float*)out_ptr, n, 1.0f);
    cudaFree(tmp);
    return (int)cudaGetLastError();
}

} // extern "C"
