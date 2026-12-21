// networkit-format
#ifndef NETWORKIT_CENTRALITY_GPU_KATZ_CENTRALITY_HPP_
#define NETWORKIT_CENTRALITY_GPU_KATZ_CENTRALITY_HPP_

#include <networkit/Globals.hpp>
#include <networkit/centrality/Centrality.hpp>
#include <networkit/centrality/KatzCentrality.hpp>
#include <networkit/gpu/GPUBackend.hpp>

namespace NetworKit {

/**
 * @ingroup centrality
 * Prototype of KatzCentrality that runs on a GPU, with the same definition, parameters and
 * stopping criterion: the iteration x = alpha * A (1 + x) + beta, where A sums over the in-edges
 * or out-edges of a node, stops once the L2 norm of x changes by at most the tolerance, and the
 * scores are x divided by its L2 norm.
 *
 * It is written with the operations of the gpu module only. If the backend finds no GPU, or the
 * graph does not fit in its memory, it runs the same code on the CPU device. It computes in double,
 * or in float on devices without double.
 */
class GPUKatzCentrality final : public Centrality {
public:
    /**
     * @param[in] G The graph.
     * @param[in] alpha Damping of the matrix vector product, non-negative; 0 means the default
     * 1 / (maximum degree + 1).
     * @param[in] beta Constant value added to the centrality of each node.
     * @param[in] tol The tolerance for convergence.
     * @param[in] backend The backend to run on.
     * @throws std::invalid_argument if @a alpha is negative or NetworKit is built without
     * @a backend.
     */
    GPUKatzCentrality(const Graph &G, double alpha = 0, double beta = 0.1, double tol = 1e-8,
                      GPUBackend backend = GPUBackend::AUTO);

    /**
     * Computes the Katz centrality.
     *
     * @throws std::invalid_argument if edgeDirection is neither IN_EDGES nor OUT_EDGES.
     */
    void run() override;

    /**
     * Returns the number of iterations of the last run.
     */
    count numberOfIterations() const {
        assureFinished();
        return iterations;
    }

    /**
     * Returns the backend the last run ran on: CPU if it fell back to the CPU device.
     */
    GPUBackend usedBackend() const {
        assureFinished();
        return used;
    }

    /// Whether to sum over the in-edges or the out-edges of a node, as in KatzCentrality.
    EdgeDirection edgeDirection = EdgeDirection::IN_EDGES;

private:
    double alpha;
    double beta;
    double tol;
    GPUBackend backend;
    count iterations = 0;
    GPUBackend used = GPUBackend::CPU;
};

} // namespace NetworKit

#endif // NETWORKIT_CENTRALITY_GPU_KATZ_CENTRALITY_HPP_
