// networkit-format
#include <stdexcept>
#include <string>

#include <networkit/centrality/GPUCloseness.hpp>
#include <networkit/components/ConnectedComponents.hpp>
#include <networkit/components/StronglyConnectedComponents.hpp>
#include <networkit/gpu/BfsFromEachNode.hpp>
#include <networkit/gpu/Device.hpp>

namespace NetworKit {

namespace {

bool isConnected(const Graph &G) {
    if (G.isDirected()) {
        StronglyConnectedComponents components(G);
        components.run();
        return components.numberOfComponents() <= 1;
    }
    ConnectedComponents components(G);
    components.run();
    return components.numberOfComponents() <= 1;
}

} // namespace

GPUCloseness::GPUCloseness(const Graph &G, bool normalized, ClosenessVariant variant,
                           GPUBackend backend)
    : Centrality(G, normalized), variant(variant), backend(backend) {
    if (G.isWeighted()) {
        throw std::invalid_argument("GPUCloseness: supports unweighted graphs only, use Closeness");
    }
    if (!GPU::isBuilt(backend)) {
        throw std::invalid_argument("GPUCloseness: NetworKit is built without the "
                                    + GPU::backendName(backend) + " backend");
    }
    if (variant == ClosenessVariant::STANDARD && !isConnected(G)) {
        throw std::invalid_argument("GPUCloseness: the standard variant is not defined on "
                                    "disconnected graphs, use the generalized variant");
    }
}

void GPUCloseness::run() {
    scoreData.assign(G.upperNodeIdBound(), 0.);
    used = GPUBackend::CPU;
    const auto n = static_cast<double>(G.numberOfNodes());
    if (G.numberOfNodes() == 0) {
        hasRun = true;
        return;
    }

    used = GPU::bfsFromEachNode(G, backend, [&](node u, const GPU::BfsResult &result) -> void {
        double sum = 0.;
        for (count distance = 1; distance < result.nodesAtDistance.size(); ++distance) {
            sum += static_cast<double>(distance * result.nodesAtDistance[distance]);
        }
        const auto reached = static_cast<double>(result.reached);
        // The scores of Closeness::updateScoreData.
        double score = 0.;
        if (sum > 0.) {
            score =
                variant == ClosenessVariant::STANDARD ? 1. / sum : (reached - 1.) / sum / (n - 1.);
        }
        if (normalized) {
            score *= (variant == ClosenessVariant::STANDARD ? n : reached) - 1.;
        }
        scoreData[u] = score;
    });
    hasRun = true;
}

} // namespace NetworKit
