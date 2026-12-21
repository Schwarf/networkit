// networkit-format
#ifndef NETWORKIT_CENTRALITY_GPU_APPROX_CLOSENESS_HPP_
#define NETWORKIT_CENTRALITY_GPU_APPROX_CLOSENESS_HPP_

#include <memory>
#include <vector>

#include <networkit/centrality/ApproxCloseness.hpp>
#include <networkit/gpu/GPUBackend.hpp>

namespace NetworKit {

namespace GPU {
class Device;
template <class Scalar>
class GPUGraph;
template <class T>
class DeviceBuffer;
} // namespace GPU

/**
 * @ingroup centrality
 * Prototype of ApproxCloseness that runs the searches from the sampled nodes on a GPU. On an
 * undirected unweighted graph it computes the same estimator as ApproxCloseness: only the BFS from
 * each sample runs on the device, the estimator runs on the CPU. Nodes at the same distance from a
 * sample may be visited in another order than by ApproxCloseness, which can change the estimate if
 * epsilon is not 0.
 *
 * On directed or weighted graphs it runs ApproxCloseness on the CPU. If the backend finds no GPU,
 * or the graph does not fit in its memory, it runs the searches on the CPU device.
 */
class GPUApproxCloseness final : public ApproxCloseness {
public:
    /**
     * @param[in] G The graph, connected.
     * @param[in] nSamples The number of samples, as for ApproxCloseness.
     * @param[in] epsilon The switch between sampling and pivoting, as for ApproxCloseness.
     * @param[in] normalized Whether to normalize the scores, as for ApproxCloseness.
     * @param[in] type The closeness of a directed graph, as for ApproxCloseness.
     * @param[in] backend The backend to run on.
     * @throws std::invalid_argument if @a nSamples is 0, @a epsilon is negative, or NetworKit is
     * built without @a backend.
     */
    GPUApproxCloseness(const Graph &G, count nSamples, double epsilon = 0.1,
                       bool normalized = false, ClosenessType type = OUTBOUND,
                       GPUBackend backend = GPUBackend::AUTO);

    ~GPUApproxCloseness() override;

    /**
     * Computes the approximation.
     */
    void run() override;

    /**
     * Returns the backend the searches of the last run ran on: CPU if they ran in ApproxCloseness
     * or on the CPU device.
     */
    GPUBackend usedBackend() const {
        assureFinished();
        return used;
    }

protected:
    void orderNodesByIncreasingDistance(node pivot, std::vector<node> &order,
                                        std::vector<edgeweight> &pivotDist) override;

private:
    GPUBackend backend;
    GPUBackend used = GPUBackend::CPU;
    // Only during run on an undirected unweighted graph.
    std::unique_ptr<GPU::GPUGraph<float>> graph;
    std::unique_ptr<GPU::DeviceBuffer<uint32_t>> distances;
};

} // namespace NetworKit

#endif // NETWORKIT_CENTRALITY_GPU_APPROX_CLOSENESS_HPP_
