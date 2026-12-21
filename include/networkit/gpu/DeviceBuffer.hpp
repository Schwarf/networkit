// networkit-format
#ifndef NETWORKIT_GPU_DEVICE_BUFFER_HPP_
#define NETWORKIT_GPU_DEVICE_BUFFER_HPP_

#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <networkit/Globals.hpp>
#include <networkit/gpu/Device.hpp>

namespace NetworKit::GPU {

/**
 * @ingroup gpu
 * An array of @a size elements of type @a T in the memory of a device, which it owns. It keeps the
 * device open as long as it exists. Copy it to and from the host with upload and download.
 */
template <class T>
class DeviceBuffer final {
    static_assert(std::is_trivially_copyable_v<T>,
                  "A device can only hold trivially copyable types");

public:
    /**
     * Creates an empty buffer, on no device.
     */
    DeviceBuffer() = default;

    /**
     * Allocates @a size elements on @a device. Their values are undefined.
     *
     * @param[in] device The device.
     * @param[in] size The number of elements.
     * @throws std::invalid_argument if @a device is nullptr.
     * @throws std::runtime_error if the device has not enough memory.
     */
    DeviceBuffer(std::shared_ptr<Device> device, count size)
        : device(std::move(device)), numberOfElements(size) {
        if (!this->device) {
            throw std::invalid_argument("DeviceBuffer needs a device, not nullptr.");
        }
        handle = this->device->allocate(size * sizeof(T));
    }

    /**
     * Allocates the elements of @a host on @a device and copies them there.
     *
     * @param[in] device The device.
     * @param[in] host The elements.
     * @throws std::invalid_argument if @a device is nullptr.
     * @throws std::runtime_error if the device has not enough memory.
     */
    DeviceBuffer(std::shared_ptr<Device> device, const std::vector<T> &host)
        : DeviceBuffer(std::move(device), host.size()) {
        upload(host);
    }

    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;

    DeviceBuffer(DeviceBuffer &&other) noexcept
        : device(std::move(other.device)), handle(std::exchange(other.handle, nullptr)),
          numberOfElements(std::exchange(other.numberOfElements, 0)) {}

    DeviceBuffer &operator=(DeviceBuffer &&other) noexcept {
        if (this != &other) {
            free();
            device = std::move(other.device);
            handle = std::exchange(other.handle, nullptr);
            numberOfElements = std::exchange(other.numberOfElements, 0);
        }
        return *this;
    }

    ~DeviceBuffer() { free(); }

    /**
     * Returns the number of elements.
     */
    count size() const noexcept { return numberOfElements; }

    /**
     * Returns the device that holds the elements, nullptr for an empty buffer.
     */
    const std::shared_ptr<Device> &owner() const noexcept { return device; }

    /**
     * Copies the elements of @a host to the device.
     *
     * @param[in] host The elements, as many as the buffer has.
     * @throws std::invalid_argument if @a host has a different number of elements.
     */
    void upload(const std::vector<T> &host) {
        if (host.size() != numberOfElements) {
            throw std::invalid_argument("DeviceBuffer::upload: got " + std::to_string(host.size())
                                        + " elements for a buffer of "
                                        + std::to_string(numberOfElements));
        }
        if (numberOfElements > 0) {
            device->copyToDevice(handle, host.data(), numberOfElements * sizeof(T));
        }
    }

    /**
     * Copies the elements from the device to the host.
     *
     * @return The elements.
     */
    std::vector<T> download() const {
        std::vector<T> host(numberOfElements);
        if (numberOfElements > 0) {
            device->copyToHost(host.data(), handle, numberOfElements * sizeof(T));
        }
        return host;
    }

    /**
     * Returns a view of the elements, for the operations of a device.
     */
    DeviceSpan<T> span() noexcept { return {handle, numberOfElements}; }

    /**
     * Returns a view of the elements, for the operations of a device.
     */
    DeviceSpan<const T> span() const noexcept { return {handle, numberOfElements}; }

private:
    void free() noexcept {
        if (device) {
            device->release(handle);
        }
        handle = nullptr;
    }

    std::shared_ptr<Device> device;
    void *handle = nullptr;
    count numberOfElements = 0;
};

} // namespace NetworKit::GPU

#endif // NETWORKIT_GPU_DEVICE_BUFFER_HPP_
