// networkit-format
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <networkit/Globals.hpp>
#include <networkit/gpu/GPUGraph.hpp>

namespace NetworKit::GPU {

namespace GPUGraphDetails {

std::shared_ptr<Device> checkedDevice(std::shared_ptr<Device> device, bool needsDouble) {
    if (!device) {
        throw std::invalid_argument("GPUGraph needs a device, not nullptr");
    }
    if (needsDouble && !device->supportsDouble()) {
        throw std::invalid_argument("GPUGraph<double>: the device " + device->name()
                                    + " does not support double, use GPUGraph<float>");
    }
    return device;
}

void checkNumberOfNodes(count numberOfNodes) {
    // The device numbers nodes with 32 bits, and none is the largest of them.
    if (numberOfNodes >= std::numeric_limits<uint32_t>::max()) {
        throw std::invalid_argument("GPUGraph supports fewer than 2^32 - 1 nodes, got "
                                    + std::to_string(numberOfNodes));
    }
}

void throwMissingEdges(const char *method) {
    throw std::runtime_error(std::string("GPUGraph::") + method
                             + ": the graph was copied without these edges, see GPUGraphEdges");
}

} // namespace GPUGraphDetails

template <class Scalar>
std::vector<double> GPUGraph<Scalar>::toNodeValues(const DeviceBuffer<Scalar> &values) const {
    if (values.size() != numberOfNodes()) {
        throw std::invalid_argument("GPUGraph::toNodeValues: expected "
                                    + std::to_string(numberOfNodes()) + " values, got "
                                    + std::to_string(values.size()));
    }
    const auto hostValues = values.download();
    std::vector<double> result(indices.size(), 0.);
#pragma omp parallel for
    for (omp_index i = 0; i < static_cast<omp_index>(nodeIds.size()); ++i) {
        result[nodeIds[i]] = static_cast<double>(hostValues[i]);
    }
    return result;
}

template class GPUGraph<float>;
template class GPUGraph<double>;

} // namespace NetworKit::GPU
