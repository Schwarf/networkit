// networkit-format
#ifndef NETWORKIT_GPU_DEVICE_HPP_
#define NETWORKIT_GPU_DEVICE_HPP_

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include <networkit/Globals.hpp>
#include <networkit/gpu/GPUBackend.hpp>

namespace NetworKit::GPU {

/**
 * @ingroup gpu
 * A view of an array of @a size elements of type @a T in the memory of a device. The handle is
 * opaque: a pointer on CUDA and on the CPU, a buffer object on Metal. Only the device that owns the
 * memory can read it. DeviceBuffer creates views, which do not own the memory.
 */
template <class T>
struct DeviceSpan {
    std::conditional_t<std::is_const_v<T>, const void *, void *> handle = nullptr;
    count size = 0;

    // A view of mutable elements is also a view of constant elements.
    operator DeviceSpan<const T>() const { return {handle, size}; }
};

/**
 * @ingroup gpu
 * A view of a sparse matrix in the memory of a device, in CSR format. Row r holds the entries
 * rowBegins[r] to rowBegins[r + 1] - 1, with their column in columns and their value in values. If
 * values is empty, each entry is 1.
 */
template <class Scalar>
struct DeviceCsr {
    count rows = 0;
    DeviceSpan<const uint64_t> rowBegins;
    DeviceSpan<const uint32_t> columns;
    DeviceSpan<const Scalar> values;
};

/**
 * @ingroup gpu
 * The distance that bfs gives the nodes it does not reach.
 */
inline constexpr uint32_t unreachable = std::numeric_limits<uint32_t>::max();

/**
 * @ingroup gpu
 * What a bfs reached.
 */
struct BfsResult {
    count reached = 0; ///< The number of nodes reached, including the source.
    count depth = 0;   ///< The largest distance of a reached node.
    /// The number of nodes at each distance from 0 to depth; the first is the source. Algorithms
    /// such as closeness need only these sums, not the distances.
    std::vector<count> nodesAtDistance;
};

/**
 * @ingroup gpu
 * A device that runs GPU operations: a GPU, or the CPU. It allocates memory, copies data between
 * the host and the device, and runs the operations of Operations.hpp, which check their arguments
 * and call the methods below. Algorithms use DeviceBuffer and Operations.hpp, not these methods.
 *
 * Each backend implements this interface once, for float and double. An algorithm written against
 * it runs on every backend.
 *
 * The operations of a device run in the order they are called. A method that returns a value or
 * copies to the host waits for the operations before it. A device is not thread-safe.
 */
class Device {
public:
    /**
     * Opens the device of the given backend: the first GPU of CUDA or Metal, or the CPU.
     *
     * @param[in] backend The backend. AUTO opens the first backend that finds a GPU, in the order
     * CUDA, Metal.
     * @return The device, or nullptr if the backend finds no GPU.
     * @throws std::invalid_argument if NetworKit is built without @a backend.
     */
    static std::shared_ptr<Device> open(GPUBackend backend);

    /**
     * Opens the device of the given backend if it finds a GPU with @a bytes bytes of free memory,
     * and the CPU device otherwise, so that an algorithm runs whether or not there is a GPU.
     *
     * @param[in] backend The backend, as for open().
     * @param[in] bytes The memory the algorithm needs on the device.
     * @return The device, never nullptr.
     * @throws std::invalid_argument if NetworKit is built without @a backend.
     */
    static std::shared_ptr<Device> openWithFallback(GPUBackend backend, count bytes);

    Device() = default;
    Device(const Device &) = delete;
    Device &operator=(const Device &) = delete;
    Device(Device &&) = delete;
    Device &operator=(Device &&) = delete;
    virtual ~Device() = default;

    /**
     * Returns the backend of this device: CUDA, METAL or CPU.
     */
    virtual GPUBackend backend() const = 0;

    /**
     * Returns the name of this device, such as the model of the GPU.
     */
    virtual std::string name() const = 0;

    /**
     * Returns whether the operations of this device support double.
     */
    virtual bool supportsDouble() const = 0;

    /**
     * Returns how many bytes this device can still allocate.
     */
    virtual count freeMemory() const = 0;

    /**
     * Allocates @a bytes bytes on this device.
     *
     * @return The handle of the memory, nullptr if @a bytes is 0.
     * @throws std::runtime_error if the device has not enough memory.
     */
    virtual void *allocate(count bytes) = 0;

    /**
     * Frees memory that allocate returned. Does nothing for nullptr.
     */
    virtual void release(void *memory) noexcept = 0;

    /**
     * Copies @a bytes bytes from the host to the memory of this device.
     */
    virtual void copyToDevice(void *memory, const void *host, count bytes) = 0;

    /**
     * Copies @a bytes bytes from the memory of this device to the host.
     */
    virtual void copyToHost(void *host, const void *memory, count bytes) = 0;

    // Operations, see Operations.hpp. The arguments are checked there.
    virtual void fill(DeviceSpan<float> x, float value) = 0;
    virtual void fill(DeviceSpan<double> x, double value) = 0;
    virtual void affine(DeviceSpan<float> x, float a, float b) = 0;
    virtual void affine(DeviceSpan<double> x, double a, double b) = 0;
    virtual void axpy(float a, DeviceSpan<const float> x, DeviceSpan<float> y) = 0;
    virtual void axpy(double a, DeviceSpan<const double> x, DeviceSpan<double> y) = 0;
    virtual void multiply(DeviceSpan<const float> x, DeviceSpan<const float> y,
                          DeviceSpan<float> z) = 0;
    virtual void multiply(DeviceSpan<const double> x, DeviceSpan<const double> y,
                          DeviceSpan<double> z) = 0;
    virtual void reciprocal(DeviceSpan<const float> x, DeviceSpan<float> y) = 0;
    virtual void reciprocal(DeviceSpan<const double> x, DeviceSpan<double> y) = 0;
    virtual void spmv(const DeviceCsr<float> &matrix, DeviceSpan<const float> x,
                      DeviceSpan<float> y) = 0;
    virtual void spmv(const DeviceCsr<double> &matrix, DeviceSpan<const double> x,
                      DeviceSpan<double> y) = 0;
    virtual double sum(DeviceSpan<const float> x) = 0;
    virtual double sum(DeviceSpan<const double> x) = 0;
    virtual double dot(DeviceSpan<const float> x, DeviceSpan<const float> y) = 0;
    virtual double dot(DeviceSpan<const double> x, DeviceSpan<const double> y) = 0;
    virtual double squaredDistance(DeviceSpan<const float> x, DeviceSpan<const float> y) = 0;
    virtual double squaredDistance(DeviceSpan<const double> x, DeviceSpan<const double> y) = 0;
    // A BFS over rows nodes, where row u of rowBegins and columns lists the successors of u.
    virtual BfsResult bfs(count rows, DeviceSpan<const uint64_t> rowBegins,
                          DeviceSpan<const uint32_t> columns, uint32_t source,
                          DeviceSpan<uint32_t> distances) = 0;
};

} // namespace NetworKit::GPU

#endif // NETWORKIT_GPU_DEVICE_HPP_
