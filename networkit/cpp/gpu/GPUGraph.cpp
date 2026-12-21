// networkit-format
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <networkit/Globals.hpp>
#include <networkit/gpu/GPUGraph.hpp>

namespace NetworKit::GPU {

namespace {

// The device numbers nodes with 32 bits, and none is the largest of them.
constexpr count maxNodes = std::numeric_limits<uint32_t>::max();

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

// Numbers the nodes in the order of their ids.
std::pair<std::vector<node>, std::vector<index>> numberNodes(const Graph &G) {
    if (G.numberOfNodes() >= maxNodes) {
        throw std::invalid_argument("GPUGraph supports fewer than 2^32 - 1 nodes, got "
                                    + std::to_string(G.numberOfNodes()));
    }
    std::vector<node> nodeIds;
    nodeIds.reserve(G.numberOfNodes());
    std::vector<index> indices(G.upperNodeIdBound(), none);
    G.forNodes([&](node u) -> void {
        indices[u] = nodeIds.size();
        nodeIds.push_back(u);
    });
    return {std::move(nodeIds), std::move(indices)};
}

} // namespace

template <class Scalar>
GPUGraph<Scalar>::GPUGraph(const Graph &G, std::shared_ptr<Device> device)
    : directed(G.isDirected()) {
    device = checkedDevice(std::move(device), std::is_same_v<Scalar, double>);
    std::tie(nodeIds, indices) = numberNodes(G);
    const count n = nodeIds.size();

    std::vector<uint64_t> rowBegins(n + 1, 0);
    for (index i = 0; i < n; ++i) {
        rowBegins[i + 1] = rowBegins[i] + G.degreeIn(nodeIds[i]);
    }
    const count entries = rowBegins[n];

    std::vector<uint32_t> columns(entries);
    std::vector<Scalar> weights(G.isWeighted() ? entries : 0);
    std::vector<Scalar> outDegrees(n);
#pragma omp parallel for schedule(guided)
    for (omp_index i = 0; i < static_cast<omp_index>(n); ++i) {
        const node u = nodeIds[i];
        outDegrees[i] = static_cast<Scalar>(G.weightedDegree(u));
        auto entry = rowBegins[i];
        G.forInEdgesOf(u, [&](node, node v, edgeweight weight) -> void {
            columns[entry] = static_cast<uint32_t>(indices[v]);
            if (!weights.empty()) {
                weights[entry] = static_cast<Scalar>(weight);
            }
            ++entry;
        });
    }

    rowBeginBuffer = DeviceBuffer<uint64_t>(device, rowBegins);
    columnBuffer = DeviceBuffer<uint32_t>(device, columns);
    weightBuffer = DeviceBuffer<Scalar>(device, weights);
    outDegreeBuffer = DeviceBuffer<Scalar>(device, outDegrees);
}

template <class Scalar>
count GPUGraph<Scalar>::bytesNeeded(const Graph &G) {
    const count n = G.numberOfNodes();
    const count entries = G.isDirected() ? G.numberOfEdges() : 2 * G.numberOfEdges();
    // An upper bound: an undirected self-loop takes one entry, not two.
    return (n + 1) * sizeof(uint64_t) + n * sizeof(Scalar)
           + entries * (sizeof(uint32_t) + (G.isWeighted() ? sizeof(Scalar) : 0));
}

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
