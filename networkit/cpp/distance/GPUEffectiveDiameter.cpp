// networkit-format
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include <networkit/components/ConnectedComponents.hpp>
#include <networkit/distance/GPUEffectiveDiameter.hpp>
#include <networkit/gpu/BfsFromEachNode.hpp>
#include <networkit/gpu/Device.hpp>

namespace NetworKit {

namespace {

// The checks of EffectiveDiameter, as std::invalid_argument.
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

GPUEffectiveDiameter::GPUEffectiveDiameter(const Graph &G, double ratio, GPUBackend backend)
    : G(&G), ratio(ratio), backend(backend) {
    if (!(ratio > 0. && ratio <= 1.)) {
        throw std::invalid_argument("GPUEffectiveDiameter: ratio must be in (0, 1], got "
                                    + std::to_string(ratio));
    }
    checkGraph("GPUEffectiveDiameter", G, backend);
}

void GPUEffectiveDiameter::run() {
    effectiveDiameter = 0.;
    used = GPUBackend::CPU;
    const count n = G->numberOfNodes();
    if (n == 0) {
        hasRun = true;
        return;
    }

    const auto threshold = static_cast<count>(std::ceil(ratio * static_cast<double>(n)));
    count sum = 0;
    used = GPU::bfsFromEachNode(*G, backend, [&](node, const GPU::BfsResult &search) -> void {
        // As in EffectiveDiameter, the first round is h = 1, even if the node alone suffices.
        count reached = search.nodesAtDistance[0];
        count h = 1;
        for (; h < search.nodesAtDistance.size(); ++h) {
            reached += search.nodesAtDistance[h];
            if (reached >= threshold) {
                break;
            }
        }
        sum += std::max<count>(h, 1);
    });
    effectiveDiameter = static_cast<double>(sum) / static_cast<double>(n);
    hasRun = true;
}

} // namespace NetworKit
