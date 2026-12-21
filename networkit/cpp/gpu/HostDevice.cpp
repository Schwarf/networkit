// networkit-format
#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <omp.h>
#include <string>
#include <vector>

#include <networkit/Globals.hpp>
#include <networkit/gpu/Device.hpp>

#include "Backends.hpp"
#include "DeviceImpl.hpp"

namespace NetworKit::GPU {

namespace {

// The alignment of an AVX-512 register, so that vector loads do not straddle cache lines.
constexpr std::align_val_t hostAlignment{64};

template <class T>
T *data(DeviceSpan<T> x) {
    return static_cast<T *>(x.handle);
}

template <class T>
const T *data(DeviceSpan<const T> x) {
    return static_cast<const T *>(x.handle);
}

// Runs the operations on the CPU, in parallel with OpenMP. Its memory is host memory.
class HostDevice final : public DeviceImpl<HostDevice> {
public:
    GPUBackend backend() const override { return GPUBackend::CPU; }

    std::string name() const override {
        return "CPU, " + std::to_string(omp_get_max_threads()) + " threads";
    }

    bool supportsDouble() const override { return true; }

    // The memory of the host is not tracked: allocate throws when it runs out.
    count freeMemory() const override { return std::numeric_limits<count>::max(); }

    void *allocate(count bytes) override {
        if (bytes == 0) {
            return nullptr;
        }
        return ::operator new(bytes, hostAlignment);
    }

    void release(void *memory) noexcept override {
        if (memory != nullptr) {
            ::operator delete(memory, hostAlignment);
        }
    }

    void copyToDevice(void *memory, const void *host, count bytes) override {
        std::memcpy(memory, host, bytes);
    }

    void copyToHost(void *host, const void *memory, count bytes) override {
        std::memcpy(host, memory, bytes);
    }

    template <class Scalar>
    void fillImpl(DeviceSpan<Scalar> x, Scalar value) {
        auto *xs = data(x);
#pragma omp parallel for
        for (omp_index i = 0; i < static_cast<omp_index>(x.size); ++i) {
            xs[i] = value;
        }
    }

    template <class Scalar>
    void affineImpl(DeviceSpan<Scalar> x, Scalar a, Scalar b) {
        auto *xs = data(x);
#pragma omp parallel for
        for (omp_index i = 0; i < static_cast<omp_index>(x.size); ++i) {
            xs[i] = a * xs[i] + b;
        }
    }

    template <class Scalar>
    void axpyImpl(Scalar a, DeviceSpan<const Scalar> x, DeviceSpan<Scalar> y) {
        const auto *xs = data(x);
        auto *ys = data(y);
#pragma omp parallel for
        for (omp_index i = 0; i < static_cast<omp_index>(x.size); ++i) {
            ys[i] += a * xs[i];
        }
    }

    template <class Scalar>
    void multiplyImpl(DeviceSpan<const Scalar> x, DeviceSpan<const Scalar> y,
                      DeviceSpan<Scalar> z) {
        const auto *xs = data(x);
        const auto *ys = data(y);
        auto *zs = data(z);
#pragma omp parallel for
        for (omp_index i = 0; i < static_cast<omp_index>(x.size); ++i) {
            zs[i] = xs[i] * ys[i];
        }
    }

    template <class Scalar>
    void reciprocalImpl(DeviceSpan<const Scalar> x, DeviceSpan<Scalar> y) {
        const auto *xs = data(x);
        auto *ys = data(y);
#pragma omp parallel for
        for (omp_index i = 0; i < static_cast<omp_index>(x.size); ++i) {
            ys[i] = xs[i] == Scalar{0} ? Scalar{0} : Scalar{1} / xs[i];
        }
    }

    template <class Scalar>
    void spmvImpl(const DeviceCsr<Scalar> &matrix, DeviceSpan<const Scalar> x,
                  DeviceSpan<Scalar> y) {
        const auto *rowBegins = data(matrix.rowBegins);
        const auto *columns = data(matrix.columns);
        const auto *values = data(matrix.values);
        const bool unweighted = matrix.values.size == 0;
        const auto *xs = data(x);
        auto *ys = data(y);
#pragma omp parallel for schedule(guided)
        for (omp_index row = 0; row < static_cast<omp_index>(matrix.rows); ++row) {
            Scalar result{0};
            for (auto entry = rowBegins[row]; entry < rowBegins[row + 1]; ++entry) {
                result += (unweighted ? Scalar{1} : values[entry]) * xs[columns[entry]];
            }
            ys[row] = result;
        }
    }

    template <class Scalar>
    double sumImpl(DeviceSpan<const Scalar> x) {
        const auto *xs = data(x);
        double result = 0.;
#pragma omp parallel for reduction(+ : result)
        for (omp_index i = 0; i < static_cast<omp_index>(x.size); ++i) {
            result += static_cast<double>(xs[i]);
        }
        return result;
    }

    template <class Scalar>
    double dotImpl(DeviceSpan<const Scalar> x, DeviceSpan<const Scalar> y) {
        const auto *xs = data(x);
        const auto *ys = data(y);
        double result = 0.;
#pragma omp parallel for reduction(+ : result)
        for (omp_index i = 0; i < static_cast<omp_index>(x.size); ++i) {
            result += static_cast<double>(xs[i]) * static_cast<double>(ys[i]);
        }
        return result;
    }

    template <class Scalar>
    double squaredDistanceImpl(DeviceSpan<const Scalar> x, DeviceSpan<const Scalar> y) {
        const auto *xs = data(x);
        const auto *ys = data(y);
        double result = 0.;
#pragma omp parallel for reduction(+ : result)
        for (omp_index i = 0; i < static_cast<omp_index>(x.size); ++i) {
            const double difference = static_cast<double>(xs[i]) - static_cast<double>(ys[i]);
            result += difference * difference;
        }
        return result;
    }

    // Expands the frontier of each level in parallel. A node joins the next frontier of the thread
    // that sets its distance first.
    BfsResult bfs(count rows, DeviceSpan<const uint64_t> rowBegins,
                  DeviceSpan<const uint32_t> columns, uint32_t source,
                  DeviceSpan<uint32_t> distances) override {
        const auto *begins = data(rowBegins);
        const auto *successors = data(columns);
        auto *distance = data(distances);
#pragma omp parallel for
        for (omp_index u = 0; u < static_cast<omp_index>(rows); ++u) {
            distance[u] = unreachable;
        }
        distance[source] = 0;

        BfsResult result{1, 0, {1}};
        std::vector<uint32_t> frontier{source};
        std::vector<uint32_t> nextFrontier;
        for (uint32_t level = 1;; ++level) {
            nextFrontier.clear();
#pragma omp parallel
            {
                std::vector<uint32_t> reached;
#pragma omp for schedule(guided) nowait
                for (omp_index i = 0; i < static_cast<omp_index>(frontier.size()); ++i) {
                    const uint32_t u = frontier[i];
                    for (auto entry = begins[u]; entry < begins[u + 1]; ++entry) {
                        const uint32_t v = successors[entry];
                        std::atomic_ref<uint32_t> distanceOfV(distance[v]);
                        uint32_t expected = unreachable;
                        if (distanceOfV.load(std::memory_order_relaxed) == unreachable
                            && distanceOfV.compare_exchange_strong(expected, level,
                                                                   std::memory_order_relaxed)) {
                            reached.push_back(v);
                        }
                    }
                }
#pragma omp critical
                nextFrontier.insert(nextFrontier.end(), reached.begin(), reached.end());
            }
            if (nextFrontier.empty()) {
                return result;
            }
            result.reached += nextFrontier.size();
            result.depth = level;
            result.nodesAtDistance.push_back(nextFrontier.size());
            frontier.swap(nextFrontier);
        }
    }
};

} // namespace

std::shared_ptr<Device> openHostDevice() {
    static const auto device = std::make_shared<HostDevice>();
    return device;
}

} // namespace NetworKit::GPU
