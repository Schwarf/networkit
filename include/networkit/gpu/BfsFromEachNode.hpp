// networkit-format
#ifndef NETWORKIT_GPU_BFS_FROM_EACH_NODE_HPP_
#define NETWORKIT_GPU_BFS_FROM_EACH_NODE_HPP_

#include <cstdint>
#include <utility>

#include <networkit/Globals.hpp>
#include <networkit/auxiliary/SignalHandling.hpp>
#include <networkit/gpu/Device.hpp>
#include <networkit/gpu/DeviceBuffer.hpp>
#include <networkit/gpu/GPUBackend.hpp>
#include <networkit/gpu/GPUGraph.hpp>
#include <networkit/gpu/Operations.hpp>
#include <networkit/graph/Graph.hpp>

namespace NetworKit::GPU {

/**
 * @ingroup gpu
 * Runs a BFS from each node of @a G along its out-edges, on the device of @a backend, or on the CPU
 * device if it finds no GPU or the graph does not fit, and calls handle(u, result) with the
 * BfsResult of each source u. The searches run one after another; each runs in parallel.
 *
 * @return The backend the searches ran on.
 */
template <class Handle>
GPUBackend bfsFromEachNode(const Graph &G, GPUBackend backend, Handle &&handle) {
    const count n = G.numberOfNodes();
    // BFS ignores weights, so float serves every device.
    const auto device = Device::openWithFallback(
        backend, GPUGraph<float>::bytesNeeded(G, GPUGraphEdges::OUT) + n * sizeof(uint32_t));
    const GPUGraph<float> graph(G, device, GPUGraphEdges::OUT);
    DeviceBuffer<uint32_t> distances(device, n);

    Aux::SignalHandler handler;
    for (index source = 0; source < n; ++source) {
        handler.assureRunning();
        handle(graph.nodes()[source], bfs(graph.outEdges(), source, distances));
    }
    return device->backend();
}

} // namespace NetworKit::GPU

#endif // NETWORKIT_GPU_BFS_FROM_EACH_NODE_HPP_
