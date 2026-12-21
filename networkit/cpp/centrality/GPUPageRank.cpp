// networkit-format
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include <networkit/auxiliary/Log.hpp>
#include <networkit/auxiliary/SignalHandling.hpp>
#include <networkit/centrality/GPUPageRank.hpp>
#include <networkit/centrality/PageRank.hpp>
#include <networkit/gpu/Device.hpp>
#include <networkit/gpu/DeviceBuffer.hpp>
#include <networkit/gpu/GPUGraph.hpp>
#include <networkit/gpu/Operations.hpp>

#include "gpu/PageRankBackends.hpp"
#include "gpu/PageRankMatrix.hpp"

namespace NetworKit {

namespace {

struct DeviceRun {
    // Indexed by node id.
    std::vector<double> scores;
    count iterations = 0;
    GPUBackend backend = GPUBackend::CPU;
};

// The buffers of the iteration besides the graph: the scores before and after an iteration, the
// reciprocal out-degrees, and the scores divided by the out-degrees.
constexpr count vectorsPerNode = 4;

// PageRank on any GPU::Device: an algorithm written with the operations of the gpu module only.
// Returns nothing if the graph does not fit in the memory of the device.
template <class Scalar>
std::optional<DeviceRun> runOnDevice(const Graph &G, const std::shared_ptr<GPU::Device> &device,
                                     double damp, double tol, count maxIterations) {
    const count n = G.numberOfNodes();
    if (GPU::GPUGraph<Scalar>::bytesNeeded(G) + vectorsPerNode * n * sizeof(Scalar)
        > device->freeMemory()) {
        return std::nullopt;
    }

    Aux::SignalHandler handler;
    INFO("GPUPageRank: running on ", GPU::backendName(device->backend()), ", device ",
         device->name());
    const GPU::GPUGraph<Scalar> graph(G, device);

    GPU::DeviceBuffer<Scalar> inverseDegrees(device, n);
    GPU::reciprocal(graph.weightedOutDegrees(), inverseDegrees);
    GPU::DeviceBuffer<Scalar> scores(device, n);
    GPU::fill(scores, static_cast<Scalar>(1. / static_cast<double>(n)));
    GPU::DeviceBuffer<Scalar> nextScores(device, n);
    GPU::DeviceBuffer<Scalar> scaledScores(device, n);

    const auto teleport = static_cast<Scalar>((1. - damp) / static_cast<double>(n));
    count iterations = 0;
    bool isConverged = false;
    do {
        handler.assureRunning();
        // nextScores = damp * A * (scores / outDegrees) + teleport
        GPU::multiply(scores, inverseDegrees, scaledScores);
        GPU::spmv(graph.inEdges(), scaledScores, nextScores);
        GPU::affine(nextScores, static_cast<Scalar>(damp), teleport);

        const double change = std::sqrt(GPU::squaredDistance(scores, nextScores));
        std::swap(scores, nextScores);
        ++iterations;
        isConverged = iterations >= maxIterations || change <= tol;
    } while (!isConverged);

    return DeviceRun{graph.toNodeValues(scores), iterations, device->backend()};
}

std::optional<DeviceRun> runOnBackend(GPUBackend backend, const Graph &G, double damp, double tol,
                                      count maxIterations) {
#ifdef NETWORKIT_WITH_METAL
    if (backend == GPUBackend::METAL || backend == GPUBackend::AUTO) {
        const auto rows = GPU::matrixRows(G);
        auto run = GPU::metalPageRank(G, rows, damp, tol, maxIterations);
        if (run) {
            DeviceRun result{std::vector<double>(G.upperNodeIdBound(), 0.), run->iterations,
                             GPUBackend::METAL};
            G.forNodes([&](node u) -> void { result.scores[u] = run->scores[rows[u]]; });
            return result;
        }
        if (backend == GPUBackend::METAL) {
            return std::nullopt;
        }
    }
#endif
    if (backend == GPUBackend::METAL) {
        return std::nullopt;
    }

    const auto device = GPU::Device::open(backend);
    if (!device) {
        return std::nullopt;
    }
    // Metal will need float here, once it has a GPU::Device.
    if (!device->supportsDouble()) {
        return runOnDevice<float>(G, device, damp, tol, maxIterations);
    }
    return runOnDevice<double>(G, device, damp, tol, maxIterations);
}

} // namespace

GPUPageRank::GPUPageRank(const Graph &G, double damp, double tol, GPUBackend backend)
    : Centrality(G, true), damp(damp), tol(tol), backend(backend) {
    if (!isBuilt(backend)) {
        throw std::runtime_error("NetworKit is built without this GPU backend.");
    }
}

bool GPUPageRank::isBuilt(GPUBackend backend) {
    return GPU::isBuilt(backend);
}

void GPUPageRank::run() {
    const count n = G.numberOfNodes();

    scoreData.assign(G.upperNodeIdBound(), 0.);
    max = 0.;
    iterations = 0;
    used = GPUBackend::CPU;

    if (n == 0) {
        hasRun = true;
        return;
    }

    // The devices number the nodes with 32 bits.
    std::optional<DeviceRun> result;
    if (backend != GPUBackend::CPU && n < std::numeric_limits<uint32_t>::max()) {
        result = runOnBackend(backend, G, damp, tol, maxIterations);
    }

    if (!result) {
        if (backend == GPUBackend::CPU) {
            INFO("GPUPageRank: running on the CPU");
        } else {
            INFO("GPUPageRank: no usable GPU, running on the CPU");
        }
        runOnCpu();
        return;
    }

    used = result->backend;
    iterations = result->iterations;
    scoreData = std::move(result->scores);

    // Without sink handling, the scores of a directed graph do not sum to 1.
    if (G.isDirected()) {
        const double sum = G.parallelSumForNodes([&](node u) -> double { return scoreData[u]; });
        G.parallelForNodes([&](node u) -> void { scoreData[u] /= sum; });
    }

    max = *std::max_element(scoreData.begin(), scoreData.end());
    hasRun = true;
}

void GPUPageRank::runOnCpu() {
    PageRank pageRank(G, damp, tol);
    pageRank.maxIterations = maxIterations;
    pageRank.run();

    scoreData = pageRank.scores();
    max = pageRank.maximum();
    iterations = pageRank.numberOfIterations();
    hasRun = true;
}

double GPUPageRank::maximum() {
    return max;
}

} /* namespace NetworKit */
