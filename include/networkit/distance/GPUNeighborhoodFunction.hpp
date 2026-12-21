// networkit-format
#ifndef NETWORKIT_DISTANCE_GPU_NEIGHBORHOOD_FUNCTION_HPP_
#define NETWORKIT_DISTANCE_GPU_NEIGHBORHOOD_FUNCTION_HPP_

#include <vector>

#include <networkit/base/Algorithm.hpp>
#include <networkit/gpu/GPUBackend.hpp>
#include <networkit/graph/Graph.hpp>

namespace NetworKit {

/**
 * @ingroup distance
 * Prototype of NeighborhoodFunction that runs one BFS per node on a GPU: entry h - 1 of the result
 * is the number of ordered pairs of distinct nodes at distance at most h. If the backend finds no
 * GPU, or the graph does not fit in its memory, it runs on the CPU device.
 */
class GPUNeighborhoodFunction final : public Algorithm {
public:
    /**
     * @param[in] G An undirected connected graph, as for NeighborhoodFunction.
     * @param[in] backend The backend to run on.
     * @throws std::invalid_argument if @a G is directed or not connected, or if NetworKit is built
     * without @a backend.
     */
    explicit GPUNeighborhoodFunction(const Graph &G, GPUBackend backend = GPUBackend::AUTO);

    /**
     * Computes the neighborhood function.
     */
    void run() override;

    /**
     * Returns the neighborhood function, see the class description.
     */
    const std::vector<count> &getNeighborhoodFunction() const {
        assureFinished();
        return result;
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
    GPUBackend backend;
    GPUBackend used = GPUBackend::CPU;
    std::vector<count> result;
};

} // namespace NetworKit

#endif // NETWORKIT_DISTANCE_GPU_NEIGHBORHOOD_FUNCTION_HPP_
