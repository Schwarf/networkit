// networkit-format
#include <stdexcept>
#include <string>

#include <networkit/centrality/GPUHarmonicCloseness.hpp>
#include <networkit/gpu/BfsFromEachNode.hpp>
#include <networkit/gpu/Device.hpp>

namespace NetworKit {

GPUHarmonicCloseness::GPUHarmonicCloseness(const Graph &G, bool normalized, GPUBackend backend)
    : Centrality(G, normalized), backend(backend) {
    if (G.isWeighted()) {
        throw std::invalid_argument(
            "GPUHarmonicCloseness: supports unweighted graphs only, use HarmonicCloseness");
    }
    if (!GPU::isBuilt(backend)) {
        throw std::invalid_argument("GPUHarmonicCloseness: NetworKit is built without the "
                                    + GPU::backendName(backend) + " backend");
    }
}

void GPUHarmonicCloseness::run() {
    scoreData.assign(G.upperNodeIdBound(), 0.);
    used = GPUBackend::CPU;
    if (G.numberOfNodes() == 0) {
        hasRun = true;
        return;
    }

    const double divisor =
        normalized && G.numberOfNodes() > 1 ? static_cast<double>(G.numberOfNodes() - 1) : 1.;
    used = GPU::bfsFromEachNode(G, backend, [&](node u, const GPU::BfsResult &result) -> void {
        double sum = 0.;
        for (count distance = 1; distance < result.nodesAtDistance.size(); ++distance) {
            sum += static_cast<double>(result.nodesAtDistance[distance])
                   / static_cast<double>(distance);
        }
        scoreData[u] = sum / divisor;
    });
    hasRun = true;
}

double GPUHarmonicCloseness::maximum() {
    if (G.numberOfNodes() <= 1) {
        return 0.;
    }
    return normalized ? 1. : static_cast<double>(G.numberOfNodes() - 1);
}

} // namespace NetworKit
