// networkit-format
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <networkit/centrality/GPUApproxCloseness.hpp>
#include <networkit/gpu/Device.hpp>
#include <networkit/gpu/DeviceBuffer.hpp>
#include <networkit/gpu/GPUGraph.hpp>
#include <networkit/gpu/Operations.hpp>

namespace NetworKit {

GPUApproxCloseness::GPUApproxCloseness(const Graph &G, count nSamples, double epsilon,
                                       bool normalized, ClosenessType type, GPUBackend backend)
    : ApproxCloseness(G, nSamples, epsilon, normalized, type), backend(backend) {
    if (!GPU::isBuilt(backend)) {
        throw std::invalid_argument("GPUApproxCloseness: NetworKit is built without the "
                                    + GPU::backendName(backend) + " backend");
    }
}

GPUApproxCloseness::~GPUApproxCloseness() = default;

void GPUApproxCloseness::run() {
    used = GPUBackend::CPU;
    // The directed estimator runs pruned searches, and weighted graphs need Dijkstra.
    if (G.isDirected() || G.isWeighted() || G.numberOfNodes() == 0) {
        ApproxCloseness::run();
        return;
    }

    const count n = G.numberOfNodes();
    const auto device = GPU::Device::openWithFallback(
        backend,
        GPU::GPUGraph<float>::bytesNeeded(G, GPU::GPUGraphEdges::OUT) + n * sizeof(uint32_t));
    used = device->backend();
    graph = std::make_unique<GPU::GPUGraph<float>>(G, device, GPU::GPUGraphEdges::OUT);
    distances = std::make_unique<GPU::DeviceBuffer<uint32_t>>(device, n);
    try {
        ApproxCloseness::run();
    } catch (...) {
        graph.reset();
        distances.reset();
        throw;
    }
    graph.reset();
    distances.reset();
}

// A BFS on the device, then a counting sort of the reached nodes by distance on the host.
void GPUApproxCloseness::orderNodesByIncreasingDistance(node pivot, std::vector<node> &order,
                                                        std::vector<edgeweight> &pivotDist) {
    if (!graph) {
        ApproxCloseness::orderNodesByIncreasingDistance(pivot, order, pivotDist);
        return;
    }
    const auto result = GPU::bfs(graph->outEdges(), graph->indexOf(pivot), *distances);
    const auto hostDistances = distances->download();

    std::vector<count> next(result.nodesAtDistance.size(), 0);
    for (index distance = 1; distance < next.size(); ++distance) {
        next[distance] = next[distance - 1] + result.nodesAtDistance[distance - 1];
    }
    pivotDist.assign(G.upperNodeIdBound(), infDist);
    order.assign(result.reached, none);
    const auto &nodes = graph->nodes();
    for (index i = 0; i < hostDistances.size(); ++i) {
        const uint32_t distance = hostDistances[i];
        if (distance != GPU::unreachable) {
            order[next[distance]++] = nodes[i];
            pivotDist[nodes[i]] = static_cast<edgeweight>(distance);
        }
    }
}

} // namespace NetworKit
