// networkit-format
#ifndef NETWORKIT_CENTRALITY_GPU_HARMONIC_CLOSENESS_HPP_
#define NETWORKIT_CENTRALITY_GPU_HARMONIC_CLOSENESS_HPP_

#include <networkit/centrality/Centrality.hpp>
#include <networkit/gpu/GPUBackend.hpp>

namespace NetworKit {

/**
 * @ingroup centrality
 * Prototype of HarmonicCloseness that runs on a GPU, for unweighted graphs: the score of a node u
 * is the sum of 1 / d(u, v) over the nodes v that u reaches, divided by n - 1 if normalized. It
 * runs one BFS per node on the device; each BFS runs in parallel, so the GPU pays off only if a
 * single BFS has enough work.
 *
 * If the backend finds no GPU, or the graph does not fit in its memory, it runs the same code on
 * the CPU device.
 */
class GPUHarmonicCloseness final : public Centrality {
public:
    /**
     * @param[in] G An unweighted graph.
     * @param[in] normalized Whether to divide the scores by n - 1, as in HarmonicCloseness.
     * @param[in] backend The backend to run on.
     * @throws std::invalid_argument if @a G is weighted, or if NetworKit is built without
     * @a backend.
     */
    GPUHarmonicCloseness(const Graph &G, bool normalized = true,
                         GPUBackend backend = GPUBackend::AUTO);

    /**
     * Computes the harmonic closeness of each node.
     */
    void run() override;

    /**
     * Returns the largest harmonic closeness possible in a graph with as many nodes.
     */
    double maximum() override;

    /**
     * Returns the backend the last run ran on: CPU if it fell back to the CPU device.
     */
    GPUBackend usedBackend() const {
        assureFinished();
        return used;
    }

private:
    GPUBackend backend;
    GPUBackend used = GPUBackend::CPU;
};

} // namespace NetworKit

#endif // NETWORKIT_CENTRALITY_GPU_HARMONIC_CLOSENESS_HPP_
