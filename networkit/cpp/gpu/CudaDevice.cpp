// networkit-format
#include <cstdint>
#include <cuda_runtime.h>
#include <memory>
#include <stdexcept>
#include <string>

#include <networkit/Globals.hpp>
#include <networkit/gpu/Device.hpp>

#include "Backends.hpp"
#include "CudaKernels.hpp"
#include "DeviceImpl.hpp"

namespace NetworKit::GPU {

namespace {

void check(cudaError_t error, const char *what) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA: ") + what + ": " + cudaGetErrorString(error));
    }
}

template <class T>
T *data(DeviceSpan<T> x) {
    return static_cast<T *>(x.handle);
}

template <class T>
const T *data(DeviceSpan<const T> x) {
    return static_cast<const T *>(x.handle);
}

// The first CUDA GPU. The operations run on its default stream, so they run in order; the
// reductions and the copies to the host wait for them.
class CudaDevice final : public DeviceImpl<CudaDevice> {
public:
    CudaDevice() {
        check(cudaSetDevice(0), "cudaSetDevice");
        cudaDeviceProp properties{};
        check(cudaGetDeviceProperties(&properties, 0), "cudaGetDeviceProperties");
        deviceName = properties.name;
        check(cudaMalloc(&reductionResult, sizeof(double)), "cudaMalloc");
    }

    // Static devices are destroyed after the CUDA runtime may have shut down, so errors are
    // ignored here.
    ~CudaDevice() override { cudaFree(reductionResult); }

    GPUBackend backend() const override { return GPUBackend::CUDA; }

    std::string name() const override { return deviceName; }

    bool supportsDouble() const override { return true; }

    count freeMemory() const override {
        size_t freeBytes = 0;
        size_t totalBytes = 0;
        check(cudaMemGetInfo(&freeBytes, &totalBytes), "cudaMemGetInfo");
        return freeBytes;
    }

    void *allocate(count bytes) override {
        if (bytes == 0) {
            return nullptr;
        }
        void *memory = nullptr;
        const cudaError_t error = cudaMalloc(&memory, bytes);
        if (error != cudaSuccess) {
            // Clears the error, so that it does not show up in later calls.
            cudaGetLastError();
            throw std::runtime_error("CUDA: could not allocate " + std::to_string(bytes)
                                     + " bytes: " + cudaGetErrorString(error));
        }
        return memory;
    }

    void release(void *memory) noexcept override { cudaFree(memory); }

    void copyToDevice(void *memory, const void *host, count bytes) override {
        check(cudaMemcpy(memory, host, bytes, cudaMemcpyHostToDevice), "copy to the device");
    }

    void copyToHost(void *host, const void *memory, count bytes) override {
        check(cudaMemcpy(host, memory, bytes, cudaMemcpyDeviceToHost), "copy to the host");
    }

    template <class Scalar>
    void fillImpl(DeviceSpan<Scalar> x, Scalar value) {
        CudaKernels::fill(data(x), x.size, value);
    }

    template <class Scalar>
    void affineImpl(DeviceSpan<Scalar> x, Scalar a, Scalar b) {
        CudaKernels::affine(data(x), x.size, a, b);
    }

    template <class Scalar>
    void axpyImpl(Scalar a, DeviceSpan<const Scalar> x, DeviceSpan<Scalar> y) {
        CudaKernels::axpy(a, data(x), data(y), x.size);
    }

    template <class Scalar>
    void multiplyImpl(DeviceSpan<const Scalar> x, DeviceSpan<const Scalar> y,
                      DeviceSpan<Scalar> z) {
        CudaKernels::multiply(data(x), data(y), data(z), x.size);
    }

    template <class Scalar>
    void reciprocalImpl(DeviceSpan<const Scalar> x, DeviceSpan<Scalar> y) {
        CudaKernels::reciprocal(data(x), data(y), x.size);
    }

    template <class Scalar>
    void spmvImpl(const DeviceCsr<Scalar> &matrix, DeviceSpan<const Scalar> x,
                  DeviceSpan<Scalar> y) {
        const Scalar *values = matrix.values.size == 0 ? nullptr : data(matrix.values);
        CudaKernels::spmv(matrix.rows, matrix.columns.size, data(matrix.rowBegins),
                          data(matrix.columns), values, data(x), data(y));
    }

    template <class Scalar>
    double sumImpl(DeviceSpan<const Scalar> x) {
        return reduce([&]() -> void { CudaKernels::sum(data(x), x.size, reductionResult); });
    }

    template <class Scalar>
    double dotImpl(DeviceSpan<const Scalar> x, DeviceSpan<const Scalar> y) {
        return reduce(
            [&]() -> void { CudaKernels::dot(data(x), data(y), x.size, reductionResult); });
    }

    template <class Scalar>
    double squaredDistanceImpl(DeviceSpan<const Scalar> x, DeviceSpan<const Scalar> y) {
        return reduce([&]() -> void {
            CudaKernels::squaredDistance(data(x), data(y), x.size, reductionResult);
        });
    }

private:
    // Runs a reduction kernel, which adds to reductionResult, and returns the result.
    template <class Launch>
    double reduce(Launch &&launch) {
        check(cudaMemsetAsync(reductionResult, 0, sizeof(double)), "cudaMemsetAsync");
        launch();
        double result = 0.;
        copyToHost(&result, reductionResult, sizeof(double));
        return result;
    }

    std::string deviceName;
    double *reductionResult = nullptr;
};

bool hasCudaDevice() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess) {
        // Clears the error, so that it does not show up in later calls.
        cudaGetLastError();
        return false;
    }
    return devices > 0;
}

} // namespace

std::shared_ptr<Device> openCudaDevice() {
    static const std::shared_ptr<Device> device =
        hasCudaDevice() ? std::make_shared<CudaDevice>() : nullptr;
    return device;
}

} // namespace NetworKit::GPU
