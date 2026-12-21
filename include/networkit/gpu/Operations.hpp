// networkit-format
#ifndef NETWORKIT_GPU_OPERATIONS_HPP_
#define NETWORKIT_GPU_OPERATIONS_HPP_

#include <initializer_list>
#include <stdexcept>
#include <string>
#include <utility>

#include <networkit/Globals.hpp>
#include <networkit/gpu/Device.hpp>
#include <networkit/gpu/DeviceBuffer.hpp>

/**
 * @ingroup gpu
 * The operations that GPU algorithms are built from, for float and double. Each backend implements
 * them once in its Device, so that an algorithm written with them runs on every backend. The
 * operations of a buffer run on the device that holds it; all buffers of an operation must be on
 * the same device and have the sizes it states.
 *
 * Reductions such as dot return a double, which they also accumulate in. bfs traverses a graph.
 */
namespace NetworKit::GPU {

namespace OperationsDetails {

template <class... BufferTypes>
Device &commonDevice(const char *operation, count size, const BufferTypes &...owningDevice) {
    Device *expectedDevice = nullptr;
    for (const auto &[buffer, bufferSize] :
         {std::pair{owningDevice.owner().get(), owningDevice.size()}...}) {
        if (buffer == nullptr) {
            throw std::invalid_argument(std::string(operation) + ": a buffer is on no device");
        }
        if (expectedDevice != nullptr && buffer != expectedDevice) {
            throw std::invalid_argument(std::string(operation)
                                        + ": the buffers are on different devices");
        }
        if (bufferSize != size) {
            throw std::invalid_argument(std::string(operation) + ": expected a buffer of "
                                        + std::to_string(size) + " elements, got "
                                        + std::to_string(bufferSize));
        }
        expectedDevice = buffer;
    }
    return *expectedDevice;
}

} // namespace OperationsDetails

/**
 * Sets each element of @a x to @a value.
 */
template <class Scalar>
void fill(DeviceBuffer<Scalar> &x, Scalar value) {
    OperationsDetails::commonDevice("fill", x.size(), x).fill(x.span(), value);
}

/**
 * Sets each element of @a x to a * x + b.
 */
template <class Scalar>
void affine(DeviceBuffer<Scalar> &x, Scalar a, Scalar b) {
    OperationsDetails::commonDevice("affine", x.size(), x).affine(x.span(), a, b);
}

/**
 * Adds a * x to @a y.
 */
template <class Scalar>
void axpy(Scalar a, const DeviceBuffer<Scalar> &x, DeviceBuffer<Scalar> &y) {
    OperationsDetails::commonDevice("axpy", x.size(), x, y).axpy(a, x.span(), y.span());
}

/**
 * Sets @a z to the elementwise product of @a x and @a y.
 */
template <class Scalar>
void multiply(const DeviceBuffer<Scalar> &x, const DeviceBuffer<Scalar> &y,
              DeviceBuffer<Scalar> &z) {
    OperationsDetails::commonDevice("multiply", x.size(), x, y, z)
        .multiply(x.span(), y.span(), z.span());
}

/**
 * Sets @a y to the elementwise reciprocal of @a x, with 0 where @a x is 0.
 */
template <class Scalar>
void reciprocal(const DeviceBuffer<Scalar> &x, DeviceBuffer<Scalar> &y) {
    OperationsDetails::commonDevice("reciprocal", x.size(), x, y).reciprocal(x.span(), y.span());
}

/**
 * Sets @a y to matrix * x. The matrix must be on the device of @a x and @a y, see GPUGraph.
 *
 * @param[in] matrix A square matrix, such as GPUGraph::inEdges().
 * @param[in] x A vector of matrix.rows elements.
 * @param[out] y A vector of matrix.rows elements, other than @a x.
 */
template <class Scalar>
void spmv(const DeviceCsr<Scalar> &matrix, const DeviceBuffer<Scalar> &x, DeviceBuffer<Scalar> &y) {
    auto &device = OperationsDetails::commonDevice("spmv", matrix.rows, x, y);
    if (&x == &y) {
        throw std::invalid_argument("spmv: x and y must be different buffers");
    }
    device.spmv(matrix, x.span(), y.span());
}

/**
 * Returns the sum of the elements of @a x.
 */
template <class Scalar>
double sum(const DeviceBuffer<Scalar> &x) {
    return OperationsDetails::commonDevice("sum", x.size(), x).sum(x.span());
}

/**
 * Returns the dot product of @a x and @a y.
 */
template <class Scalar>
double dot(const DeviceBuffer<Scalar> &x, const DeviceBuffer<Scalar> &y) {
    return OperationsDetails::commonDevice("dot", x.size(), x, y).dot(x.span(), y.span());
}

/**
 * Returns the squared L2 distance of @a x and @a y.
 */
template <class Scalar>
double squaredDistance(const DeviceBuffer<Scalar> &x, const DeviceBuffer<Scalar> &y) {
    return OperationsDetails::commonDevice("squaredDistance", x.size(), x, y)
        .squaredDistance(x.span(), y.span());
}

/**
 * Runs a breadth-first search from @a source along the rows of @a adjacency: row u lists the
 * successors of node u, as in GPUGraph::outEdges(). The search expands the frontier of each level
 * in parallel. The values of the matrix are ignored.
 *
 * @param[in] adjacency A square matrix with fewer than 2^32 - 1 rows.
 * @param[in] source The row to start from.
 * @param[out] distances A vector of adjacency.rows elements: the number of edges on a shortest
 * path from @a source to each node, or unreachable.
 * @return The number of nodes reached and the largest distance.
 * @throws std::invalid_argument if @a source is not a row of @a adjacency.
 */
template <class Scalar>
BfsResult bfs(const DeviceCsr<Scalar> &adjacency, index source, DeviceBuffer<uint32_t> &distances) {
    auto &device = OperationsDetails::commonDevice("bfs", adjacency.rows, distances);
    if (adjacency.rows >= unreachable) {
        throw std::invalid_argument("bfs: supports fewer than 2^32 - 1 rows, got "
                                    + std::to_string(adjacency.rows));
    }
    if (source >= adjacency.rows) {
        throw std::invalid_argument("bfs: the source " + std::to_string(source)
                                    + " is not a row of the matrix, which has "
                                    + std::to_string(adjacency.rows) + " rows");
    }
    return device.bfs(adjacency.rows, adjacency.rowBegins, adjacency.columns,
                      static_cast<uint32_t>(source), distances.span());
}

} // namespace NetworKit::GPU

#endif // NETWORKIT_GPU_OPERATIONS_HPP_
