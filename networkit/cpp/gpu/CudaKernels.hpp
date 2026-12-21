// networkit-format
#ifndef NETWORKIT_GPU_CUDA_KERNELS_HPP_
#define NETWORKIT_GPU_CUDA_KERNELS_HPP_

#include <cstdint>

// Launches the CUDA kernels of the operations of Device, for float and double, on the default
// stream. All pointers are in device memory. Each throws std::runtime_error if the launch fails.
namespace NetworKit::GPU::CudaKernels {

template <class Scalar>
void fill(Scalar *x, uint64_t n, Scalar value);

template <class Scalar>
void affine(Scalar *x, uint64_t n, Scalar a, Scalar b);

template <class Scalar>
void axpy(Scalar a, const Scalar *x, Scalar *y, uint64_t n);

template <class Scalar>
void multiply(const Scalar *x, const Scalar *y, Scalar *z, uint64_t n);

template <class Scalar>
void reciprocal(const Scalar *x, Scalar *y, uint64_t n);

// The matrix has rows rows and entries entries. values may be nullptr, then each entry is 1.
template <class Scalar>
void spmv(uint64_t rows, uint64_t entries, const uint64_t *rowBegins, const uint32_t *columns,
          const Scalar *values, const Scalar *x, Scalar *y);

// The reductions add their result to *result, which the caller sets to 0 first.
template <class Scalar>
void sum(const Scalar *x, uint64_t n, double *result);

template <class Scalar>
void dot(const Scalar *x, const Scalar *y, uint64_t n, double *result);

template <class Scalar>
void squaredDistance(const Scalar *x, const Scalar *y, uint64_t n, double *result);

// Starts a BFS: sets each of the n distances to unreachable, the one of source to 0, and
// frontier[0] to source.
void bfsStart(uint32_t *distances, uint64_t n, uint32_t source, uint32_t *frontier);

// Expands a BFS by one level: gives each unreached successor of the frontierSize nodes of frontier
// the distance level, appends it to nextFrontier, and adds 1 to *nextFrontierSize, which the
// caller sets to 0 first.
void bfsExpand(const uint64_t *rowBegins, const uint32_t *columns, const uint32_t *frontier,
               uint64_t frontierSize, uint32_t *distances, uint32_t level, uint32_t *nextFrontier,
               uint32_t *nextFrontierSize);

} // namespace NetworKit::GPU::CudaKernels

#endif // NETWORKIT_GPU_CUDA_KERNELS_HPP_
