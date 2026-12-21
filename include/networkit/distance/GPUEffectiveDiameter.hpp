// networkit-format
#ifndef NETWORKIT_DISTANCE_GPU_EFFECTIVE_DIAMETER_HPP_
#define NETWORKIT_DISTANCE_GPU_EFFECTIVE_DIAMETER_HPP_

#include <networkit/base/Algorithm.hpp>
#include <networkit/gpu/GPUBackend.hpp>
#include <networkit/graph/Graph.hpp>

namespace NetworKit {

/**
 * @ingroup distance
 * Prototype of EffectiveDiameter that runs one BFS per node on a GPU: the average over all nodes v
 * of the smallest h >= 1 such that at least ceil(ratio * n) nodes, v included, are at distance at
 * most h from v. If the backend finds no GPU, or the graph does not fit in its memory, it runs on
 * the CPU device.
 */
class GPUEffectiveDiameter final : public Algorithm {
public:
    /**
     * @param[in] G An undirected connected graph, as for EffectiveDiameter.
     * @param[in] ratio The share of the nodes to reach, in (0, 1].
     * @param[in] backend The backend to run on.
     * @throws std::invalid_argument if @a G is directed or not connected, if @a ratio is not in
     * (0, 1], or if NetworKit is built without @a backend.
     */
    explicit GPUEffectiveDiameter(const Graph &G, double ratio = 0.9,
                                  GPUBackend backend = GPUBackend::AUTO);

    /**
     * Computes the effective diameter.
     */
    void run() override;

    /**
     * Returns the effective diameter.
     */
    double getEffectiveDiameter() const {
        assureFinished();
        return effectiveDiameter;
    }

    /**
     * Returns the backend the last run ran on: CPU if it fell back to the CPU device.
     */
    GPUBackend usedBackend() const {
        assureFinished();
        return used;
    }

private:
    const Graph *G;
    double ratio;
    GPUBackend backend;
    GPUBackend used = GPUBackend::CPU;
    double effectiveDiameter = 0.;
};

} // namespace NetworKit

#endif // NETWORKIT_DISTANCE_GPU_EFFECTIVE_DIAMETER_HPP_
