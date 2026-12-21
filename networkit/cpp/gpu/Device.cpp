// networkit-format
#include <memory>
#include <stdexcept>
#include <string>

#include <networkit/gpu/Device.hpp>
#include <networkit/gpu/GPUBackend.hpp>

#include "Backends.hpp"

// The build defines NETWORKIT_WITH_CUDA and NETWORKIT_WITH_METAL for this file only.
namespace NetworKit::GPU {

bool isBuilt(GPUBackend backend) {
    switch (backend) {
    case GPUBackend::CUDA:
#ifdef NETWORKIT_WITH_CUDA
        return true;
#else
        return false;
#endif
    case GPUBackend::METAL:
#ifdef NETWORKIT_WITH_METAL
        return true;
#else
        return false;
#endif
    default:
        return true;
    }
}

std::string backendName(GPUBackend backend) {
    switch (backend) {
    case GPUBackend::AUTO:
        return "AUTO";
    case GPUBackend::CUDA:
        return "CUDA";
    case GPUBackend::METAL:
        return "Metal";
    case GPUBackend::CPU:
        return "CPU";
    }
    throw std::invalid_argument("Unknown GPU backend");
}

std::shared_ptr<Device> Device::open(GPUBackend backend) {
    if (!isBuilt(backend)) {
        throw std::invalid_argument("NetworKit is built without the " + backendName(backend)
                                    + " backend");
    }
    switch (backend) {
    case GPUBackend::AUTO:
        // Metal has no Device yet, see the description of the backend.
        return isBuilt(GPUBackend::CUDA) ? open(GPUBackend::CUDA) : nullptr;
    case GPUBackend::CUDA:
#ifdef NETWORKIT_WITH_CUDA
        return openCudaDevice();
#else
        return nullptr;
#endif
    case GPUBackend::METAL:
        throw std::runtime_error("The Metal backend has no Device yet");
    case GPUBackend::CPU:
        return openHostDevice();
    }
    throw std::invalid_argument("Unknown GPU backend");
}

std::shared_ptr<Device> Device::openWithFallback(GPUBackend backend, count bytes) {
    if (!isBuilt(backend)) {
        throw std::invalid_argument("NetworKit is built without the " + backendName(backend)
                                    + " backend");
    }
    // Metal has no Device yet, see the description of the backend.
    if (backend != GPUBackend::METAL) {
        auto device = open(backend);
        if (device && device->freeMemory() >= bytes) {
            return device;
        }
    }
    return openHostDevice();
}

} // namespace NetworKit::GPU
