// networkit-format
#include <algorithm>
#include <cstdint>
#include <cuda_runtime.h>
#include <limits>
#include <stdexcept>
#include <string>

#include "CudaKernels.hpp"

namespace NetworKit::GPU::CudaKernels {

namespace {

constexpr unsigned threadsPerBlock = 256;
constexpr unsigned threadsPerWarp = 32;
constexpr unsigned warpsPerBlock = threadsPerBlock / threadsPerWarp;
constexpr unsigned fullWarp = 0xffffffff;
// Enough blocks to fill any current GPU; the kernels loop over the rest of the elements.
constexpr uint64_t maxBlocks = 4096;
constexpr uint32_t unreachable = std::numeric_limits<uint32_t>::max();

unsigned blocksFor(uint64_t n) {
    return static_cast<unsigned>(
        std::clamp<uint64_t>((n + threadsPerBlock - 1) / threadsPerBlock, 1, maxBlocks));
}

void checkLaunch() {
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA kernel launch failed: ")
                                 + cudaGetErrorString(error));
    }
}

__device__ uint64_t firstIndex() {
    return static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

__device__ uint64_t stride() {
    return static_cast<uint64_t>(gridDim.x) * blockDim.x;
}

__device__ double warpSum(double value) {
    for (unsigned offset = threadsPerWarp / 2; offset > 0; offset /= 2) {
        value += __shfl_down_sync(fullWarp, value, offset);
    }
    return value;
}

// Adds the values of all threads of the block to *result, with one atomic addition per block.
__device__ void addBlockSum(double value, double *result) {
    __shared__ double warpSums[warpsPerBlock];
    const unsigned lane = threadIdx.x % threadsPerWarp;
    const unsigned warp = threadIdx.x / threadsPerWarp;

    value = warpSum(value);
    if (lane == 0) {
        warpSums[warp] = value;
    }
    __syncthreads();

    if (warp == 0) {
        value = warpSum(lane < warpsPerBlock ? warpSums[lane] : 0.);
        if (lane == 0) {
            atomicAdd(result, value);
        }
    }
}

template <class Scalar>
__global__ void fillKernel(Scalar *x, uint64_t n, Scalar value) {
    for (uint64_t i = firstIndex(); i < n; i += stride()) {
        x[i] = value;
    }
}

template <class Scalar>
__global__ void affineKernel(Scalar *x, uint64_t n, Scalar a, Scalar b) {
    for (uint64_t i = firstIndex(); i < n; i += stride()) {
        x[i] = a * x[i] + b;
    }
}

template <class Scalar>
__global__ void axpyKernel(Scalar a, const Scalar *x, Scalar *y, uint64_t n) {
    for (uint64_t i = firstIndex(); i < n; i += stride()) {
        y[i] += a * x[i];
    }
}

template <class Scalar>
__global__ void multiplyKernel(const Scalar *x, const Scalar *y, Scalar *z, uint64_t n) {
    for (uint64_t i = firstIndex(); i < n; i += stride()) {
        z[i] = x[i] * y[i];
    }
}

template <class Scalar>
__global__ void reciprocalKernel(const Scalar *x, Scalar *y, uint64_t n) {
    for (uint64_t i = firstIndex(); i < n; i += stride()) {
        y[i] = x[i] == Scalar{0} ? Scalar{0} : Scalar{1} / x[i];
    }
}

// CSR-vector: a group of lanesPerRow lanes of a warp sums each row, so that the lanes read the
// entries of a row together and long rows are split. The loop runs the same number of times for
// all lanes of a warp, because the shuffles need all of them.
template <class Scalar, unsigned lanesPerRow>
__global__ void spmvKernel(uint64_t rows, const uint64_t *rowBegins, const uint32_t *columns,
                           const Scalar *values, const Scalar *x, Scalar *y) {
    constexpr unsigned rowsPerWarp = threadsPerWarp / lanesPerRow;
    const uint64_t warp = firstIndex() / threadsPerWarp;
    const uint64_t warps = stride() / threadsPerWarp;
    const unsigned lane = threadIdx.x % threadsPerWarp;
    const unsigned laneInRow = lane % lanesPerRow;

    for (uint64_t firstRow = warp * rowsPerWarp; firstRow < rows; firstRow += warps * rowsPerWarp) {
        const uint64_t row = firstRow + lane / lanesPerRow;
        Scalar result{0};
        if (row < rows) {
            for (uint64_t entry = rowBegins[row] + laneInRow; entry < rowBegins[row + 1];
                 entry += lanesPerRow) {
                result += (values == nullptr ? Scalar{1} : values[entry]) * x[columns[entry]];
            }
        }
        for (unsigned offset = lanesPerRow / 2; offset > 0; offset /= 2) {
            result += __shfl_down_sync(fullWarp, result, offset, lanesPerRow);
        }
        if (row < rows && laneInRow == 0) {
            y[row] = result;
        }
    }
}

template <class Scalar, unsigned lanesPerRow>
void launchSpmv(uint64_t rows, const uint64_t *rowBegins, const uint32_t *columns,
                const Scalar *values, const Scalar *x, Scalar *y) {
    spmvKernel<Scalar, lanesPerRow><<<blocksFor(rows * lanesPerRow), threadsPerBlock>>>(
        rows, rowBegins, columns, values, x, y);
}

// The loop must not end early for some threads of a block: addBlockSum synchronizes them.
template <class Scalar>
__global__ void sumKernel(const Scalar *x, uint64_t n, double *result) {
    double value = 0.;
    for (uint64_t i = firstIndex(); i < n; i += stride()) {
        value += static_cast<double>(x[i]);
    }
    addBlockSum(value, result);
}

template <class Scalar>
__global__ void dotKernel(const Scalar *x, const Scalar *y, uint64_t n, double *result) {
    double value = 0.;
    for (uint64_t i = firstIndex(); i < n; i += stride()) {
        value += static_cast<double>(x[i]) * static_cast<double>(y[i]);
    }
    addBlockSum(value, result);
}

template <class Scalar>
__global__ void squaredDistanceKernel(const Scalar *x, const Scalar *y, uint64_t n,
                                      double *result) {
    double value = 0.;
    for (uint64_t i = firstIndex(); i < n; i += stride()) {
        const double difference = static_cast<double>(x[i]) - static_cast<double>(y[i]);
        value += difference * difference;
    }
    addBlockSum(value, result);
}

__global__ void bfsStartKernel(uint32_t *distances, uint64_t n, uint32_t source,
                               uint32_t *frontier) {
    for (uint64_t u = firstIndex(); u < n; u += stride()) {
        distances[u] = u == source ? 0 : unreachable;
    }
    if (firstIndex() == 0) {
        frontier[0] = source;
    }
}

// A warp per frontier node: its lanes read the successors together, and claim the unreached ones
// with atomicCAS. The warp appends the nodes it claims with one atomicAdd. The loops run the same
// number of times for all lanes of a warp, because the ballot and the shuffle need all of them.
__global__ void bfsExpandKernel(const uint64_t *rowBegins, const uint32_t *columns,
                                const uint32_t *frontier, uint64_t frontierSize,
                                uint32_t *distances, uint32_t level, uint32_t *nextFrontier,
                                uint32_t *nextFrontierSize) {
    const uint64_t warp = firstIndex() / threadsPerWarp;
    const uint64_t warps = stride() / threadsPerWarp;
    const unsigned lane = threadIdx.x % threadsPerWarp;
    const unsigned lanesBefore = (1U << lane) - 1;

    for (uint64_t i = warp; i < frontierSize; i += warps) {
        const uint32_t u = frontier[i];
        const uint64_t end = rowBegins[u + 1];
        for (uint64_t first = rowBegins[u]; first < end; first += threadsPerWarp) {
            const uint64_t entry = first + lane;
            uint32_t v = 0;
            bool claimed = false;
            if (entry < end) {
                v = columns[entry];
                claimed = distances[v] == unreachable
                          && atomicCAS(&distances[v], unreachable, level) == unreachable;
            }
            const unsigned claims = __ballot_sync(fullWarp, claimed);
            if (claims == 0) {
                continue;
            }
            uint32_t position = 0;
            if (lane == 0) {
                position = atomicAdd(nextFrontierSize, static_cast<uint32_t>(__popc(claims)));
            }
            position = __shfl_sync(fullWarp, position, 0);
            if (claimed) {
                nextFrontier[position + __popc(claims & lanesBefore)] = v;
            }
        }
    }
}

} // namespace

template <class Scalar>
void fill(Scalar *x, uint64_t n, Scalar value) {
    fillKernel<<<blocksFor(n), threadsPerBlock>>>(x, n, value);
    checkLaunch();
}

template <class Scalar>
void affine(Scalar *x, uint64_t n, Scalar a, Scalar b) {
    affineKernel<<<blocksFor(n), threadsPerBlock>>>(x, n, a, b);
    checkLaunch();
}

template <class Scalar>
void axpy(Scalar a, const Scalar *x, Scalar *y, uint64_t n) {
    axpyKernel<<<blocksFor(n), threadsPerBlock>>>(a, x, y, n);
    checkLaunch();
}

template <class Scalar>
void multiply(const Scalar *x, const Scalar *y, Scalar *z, uint64_t n) {
    multiplyKernel<<<blocksFor(n), threadsPerBlock>>>(x, y, z, n);
    checkLaunch();
}

template <class Scalar>
void reciprocal(const Scalar *x, Scalar *y, uint64_t n) {
    reciprocalKernel<<<blocksFor(n), threadsPerBlock>>>(x, y, n);
    checkLaunch();
}

template <class Scalar>
void spmv(uint64_t rows, uint64_t entries, const uint64_t *rowBegins, const uint32_t *columns,
          const Scalar *values, const Scalar *x, Scalar *y) {
    // As many lanes per row as the average row has entries, up to a warp.
    const uint64_t averageEntries = rows == 0 ? 0 : (entries + rows - 1) / rows;
    if (averageEntries <= 2) {
        launchSpmv<Scalar, 2>(rows, rowBegins, columns, values, x, y);
    } else if (averageEntries <= 4) {
        launchSpmv<Scalar, 4>(rows, rowBegins, columns, values, x, y);
    } else if (averageEntries <= 8) {
        launchSpmv<Scalar, 8>(rows, rowBegins, columns, values, x, y);
    } else if (averageEntries <= 16) {
        launchSpmv<Scalar, 16>(rows, rowBegins, columns, values, x, y);
    } else {
        launchSpmv<Scalar, threadsPerWarp>(rows, rowBegins, columns, values, x, y);
    }
    checkLaunch();
}

template <class Scalar>
void sum(const Scalar *x, uint64_t n, double *result) {
    sumKernel<<<blocksFor(n), threadsPerBlock>>>(x, n, result);
    checkLaunch();
}

template <class Scalar>
void dot(const Scalar *x, const Scalar *y, uint64_t n, double *result) {
    dotKernel<<<blocksFor(n), threadsPerBlock>>>(x, y, n, result);
    checkLaunch();
}

template <class Scalar>
void squaredDistance(const Scalar *x, const Scalar *y, uint64_t n, double *result) {
    squaredDistanceKernel<<<blocksFor(n), threadsPerBlock>>>(x, y, n, result);
    checkLaunch();
}

void bfsStart(uint32_t *distances, uint64_t n, uint32_t source, uint32_t *frontier) {
    bfsStartKernel<<<blocksFor(n), threadsPerBlock>>>(distances, n, source, frontier);
    checkLaunch();
}

void bfsExpand(const uint64_t *rowBegins, const uint32_t *columns, const uint32_t *frontier,
               uint64_t frontierSize, uint32_t *distances, uint32_t level, uint32_t *nextFrontier,
               uint32_t *nextFrontierSize) {
    bfsExpandKernel<<<blocksFor(frontierSize * threadsPerWarp), threadsPerBlock>>>(
        rowBegins, columns, frontier, frontierSize, distances, level, nextFrontier,
        nextFrontierSize);
    checkLaunch();
}

#define NETWORKIT_INSTANTIATE_CUDA_KERNELS(Scalar) \
    template void fill<Scalar>(Scalar *, uint64_t, Scalar); \
    template void affine<Scalar>(Scalar *, uint64_t, Scalar, Scalar); \
    template void axpy<Scalar>(Scalar, const Scalar *, Scalar *, uint64_t); \
    template void multiply<Scalar>(const Scalar *, const Scalar *, Scalar *, uint64_t); \
    template void reciprocal<Scalar>(const Scalar *, Scalar *, uint64_t); \
    template void spmv<Scalar>(uint64_t, uint64_t, const uint64_t *, const uint32_t *, \
                               const Scalar *, const Scalar *, Scalar *); \
    template void sum<Scalar>(const Scalar *, uint64_t, double *); \
    template void dot<Scalar>(const Scalar *, const Scalar *, uint64_t, double *); \
    template void squaredDistance<Scalar>(const Scalar *, const Scalar *, uint64_t, double *);

NETWORKIT_INSTANTIATE_CUDA_KERNELS(float)
NETWORKIT_INSTANTIATE_CUDA_KERNELS(double)

#undef NETWORKIT_INSTANTIATE_CUDA_KERNELS

} // namespace NetworKit::GPU::CudaKernels
