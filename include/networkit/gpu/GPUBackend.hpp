// networkit-format
#ifndef NETWORKIT_GPU_GPU_BACKEND_HPP_
#define NETWORKIT_GPU_GPU_BACKEND_HPP_

#include <string>

namespace NetworKit {

/**
 * @ingroup gpu
 * The backends that GPU algorithms and devices run on.
 */
enum class GPUBackend {
    // The first backend that finds a GPU, in the order CUDA, Metal, then the CPU.
    AUTO,
    // NVIDIA GPUs, in single and double precision. Needs NETWORKIT_WITH_CUDA=ON.
    CUDA,
    // Apple GPUs, in single precision. Needs NETWORKIT_WITH_METAL=ON, on macOS only.
    METAL,
    // The CPU. GPU algorithms run their CPU version, and GPU::Device::open gives a device that
    // runs the GPU operations with OpenMP.
    CPU
};

} // namespace NetworKit

namespace NetworKit::GPU {

/**
 * Returns whether NetworKit is built with the given backend. AUTO and CPU are always built.
 *
 * @param[in] backend The backend.
 * @return True if NetworKit is built with @a backend.
 */
bool isBuilt(GPUBackend backend);

/**
 * Returns the name of the given backend, such as "CUDA".
 *
 * @param[in] backend The backend.
 * @return The name of @a backend.
 */
std::string backendName(GPUBackend backend);

} // namespace NetworKit::GPU

#endif // NETWORKIT_GPU_GPU_BACKEND_HPP_
