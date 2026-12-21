// networkit-format
#include <numeric>
#include <stdexcept>
#include <string>

#include <networkit/components/ConnectedComponents.hpp>
#include <networkit/distance/GPUNeighborhoodFunction.hpp>
#include <networkit/gpu/BfsFromEachNode.hpp>
#include <networkit/gpu/Device.hpp>

namespace NetworKit {

namespace {

// The checks of NeighborhoodFunction, as std::invalid_argument.
void checkGraph(const char *algorithm, const Graph &G, GPUBackend backend) {
    if (G.isDirected()) {
        throw std::invalid_argument(std::string(algorithm) + ": supports undirected graphs only");
    }
    ConnectedComponents components(G);
    components.run();
    if (components.numberOfComponents() > 1) {
        throw std::invalid_argument(std::string(algorithm) + ": supports connected graphs only");
    }
    if (!GPU::isBuilt(backend)) {
        throw std::invalid_argument(std::string(algorithm) + ": NetworKit is built without the "
                                    + GPU::backendName(backend) + " backend");
    }
}

} // namespace

GPUNeighborhoodFunction::GPUNeighborhoodFunction(const Graph &G, GPUBackend backend)
    : G(&G), backend(backend) {
    checkGraph("GPUNeighborhoodFunction", G, backend);
}

void GPUNeighborhoodFunction::run() {
    result.clear();
    used = GPUBackend::CPU;
    if (G->numberOfNodes() > 0) {
        used = GPU::bfsFromEachNode(*G, backend, [&](node, const GPU::BfsResult &search) -> void {
            if (result.size() < search.depth) {
                result.resize(search.depth, 0);
            }
            for (count h = 1; h <= search.depth; ++h) {
                result[h - 1] += search.nodesAtDistance[h];
            }
        });
    }
    std::partial_sum(result.begin(), result.end(), result.begin());
    hasRun = true;
}

} // namespace NetworKit
