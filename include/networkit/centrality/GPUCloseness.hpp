// networkit-format
#ifndef NETWORKIT_CENTRALITY_GPU_CLOSENESS_HPP_
#define NETWORKIT_CENTRALITY_GPU_CLOSENESS_HPP_

#include <networkit/centrality/Centrality.hpp>
#include <networkit/centrality/Closeness.hpp>
#include <networkit/gpu/GPUBackend.hpp>

namespace NetworKit {

/**
 * @ingroup centrality
 * Prototype of Closeness that runs on a GPU, for unweighted graphs, with the same variants and
 * normalization. It runs one BFS per node on the device; each BFS runs in parallel, so the GPU
 * pays off only if a single BFS has enough work.
 *
 * If the backend finds no GPU, or the graph does not fit in its memory, it runs the same code on
 * the CPU device.
 */
class GPUCloseness final : public Centrality {
public:
    /**
     * @param[in] G An unweighted graph; connected (strongly, if directed) for the standard
     * variant.
     * @param[in] normalized Whether to normalize the scores to [0, 1], as in Closeness.
     * @param[in] variant The variant of closeness, as in Closeness.
     * @param[in] backend The backend to run on.
     * @throws std::invalid_argument if @a G is weighted, if the variant is standard and @a G is
     * not connected, or if NetworKit is built without @a backend.
     */
    GPUCloseness(const Graph &G, bool normalized = true,
                 ClosenessVariant variant = ClosenessVariant::STANDARD,
                 GPUBackend backend = GPUBackend::AUTO);

    /**
     * Computes the closeness of each node.
     */
    void run() override;

    /**
     * Returns the largest closeness possible in a graph with as many nodes (a star).
     */
    double maximum() override {
        return normalized ? 1. : 1. / static_cast<double>(G.upperNodeIdBound() - 1);
    }

    /**
     * Returns the backend the last run ran on: CPU if it fell back to the CPU device.
     */
    GPUBackend usedBackend() const {
        assureFinished();
        return used;
    }

private:
    ClosenessVariant variant;
    GPUBackend backend;
    GPUBackend used = GPUBackend::CPU;
};

} // namespace NetworKit

#endif // NETWORKIT_CENTRALITY_GPU_CLOSENESS_HPP_
