// networkit-format
#ifndef NETWORKIT_GPU_DEVICE_IMPL_HPP_
#define NETWORKIT_GPU_DEVICE_IMPL_HPP_

#include <networkit/gpu/Device.hpp>

namespace NetworKit::GPU {

/**
 * Implements the float and double overloads of the operations of Device with the templates of
 * @a Backend, so that each backend writes each operation once:
 *
 *   template <class Scalar> void fillImpl(DeviceSpan<Scalar> x, Scalar value);
 *   template <class Scalar> void affineImpl(DeviceSpan<Scalar> x, Scalar a, Scalar b);
 *   ...
 */
template <class Backend>
class DeviceImpl : public Device {
public:
    void fill(DeviceSpan<float> x, float value) final { self().fillImpl(x, value); }
    void fill(DeviceSpan<double> x, double value) final { self().fillImpl(x, value); }

    void affine(DeviceSpan<float> x, float a, float b) final { self().affineImpl(x, a, b); }
    void affine(DeviceSpan<double> x, double a, double b) final { self().affineImpl(x, a, b); }

    void axpy(float a, DeviceSpan<const float> x, DeviceSpan<float> y) final {
        self().axpyImpl(a, x, y);
    }
    void axpy(double a, DeviceSpan<const double> x, DeviceSpan<double> y) final {
        self().axpyImpl(a, x, y);
    }

    void multiply(DeviceSpan<const float> x, DeviceSpan<const float> y, DeviceSpan<float> z) final {
        self().multiplyImpl(x, y, z);
    }
    void multiply(DeviceSpan<const double> x, DeviceSpan<const double> y,
                  DeviceSpan<double> z) final {
        self().multiplyImpl(x, y, z);
    }

    void reciprocal(DeviceSpan<const float> x, DeviceSpan<float> y) final {
        self().reciprocalImpl(x, y);
    }
    void reciprocal(DeviceSpan<const double> x, DeviceSpan<double> y) final {
        self().reciprocalImpl(x, y);
    }

    void spmv(const DeviceCsr<float> &matrix, DeviceSpan<const float> x,
              DeviceSpan<float> y) final {
        self().spmvImpl(matrix, x, y);
    }
    void spmv(const DeviceCsr<double> &matrix, DeviceSpan<const double> x,
              DeviceSpan<double> y) final {
        self().spmvImpl(matrix, x, y);
    }

    double sum(DeviceSpan<const float> x) final { return self().sumImpl(x); }
    double sum(DeviceSpan<const double> x) final { return self().sumImpl(x); }

    double dot(DeviceSpan<const float> x, DeviceSpan<const float> y) final {
        return self().dotImpl(x, y);
    }
    double dot(DeviceSpan<const double> x, DeviceSpan<const double> y) final {
        return self().dotImpl(x, y);
    }

    double squaredDistance(DeviceSpan<const float> x, DeviceSpan<const float> y) final {
        return self().squaredDistanceImpl(x, y);
    }
    double squaredDistance(DeviceSpan<const double> x, DeviceSpan<const double> y) final {
        return self().squaredDistanceImpl(x, y);
    }

private:
    Backend &self() { return static_cast<Backend &>(*this); }
};

} // namespace NetworKit::GPU

#endif // NETWORKIT_GPU_DEVICE_IMPL_HPP_
