// networkit-format
#ifndef NETWORKIT_GPU_BACKENDS_HPP_
#define NETWORKIT_GPU_BACKENDS_HPP_

#include <memory>

#include <networkit/gpu/Device.hpp>

// Opens the device of each backend. Each is only defined if NetworKit is built with its backend.
namespace NetworKit::GPU {

// The CPU, through OpenMP. Always built.
std::shared_ptr<Device> openHostDevice();

// The first CUDA GPU, or nullptr if there is none.
std::shared_ptr<Device> openCudaDevice();

} // namespace NetworKit::GPU

#endif // NETWORKIT_GPU_BACKENDS_HPP_
