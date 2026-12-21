// networkit-format
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <networkit/auxiliary/NumericTools.hpp>
#include <networkit/auxiliary/SignalHandling.hpp>
#include <networkit/centrality/GPUKatzCentrality.hpp>
#include <networkit/gpu/Device.hpp>
#include <networkit/gpu/DeviceBuffer.hpp>
#include <networkit/gpu/GPUGraph.hpp>
#include <networkit/gpu/Operations.hpp>
#include <networkit/graph/GraphTools.hpp>

namespace NetworKit {

namespace {

// The iteration of KatzCentrality::run on any GPU::Device; returns the scores by node id.
template <class Scalar>
std::vector<double> katzOnDevice(const Graph &G, const std::shared_ptr<GPU::Device> &device,
                                 GPU::GPUGraphEdges edges, double alpha, double beta, double tol,
                                 count &iterations) {
    const count n = G.numberOfNodes();
    const GPU::GPUGraph<Scalar> graph(G, device, edges);
    const auto matrix = edges == GPU::GPUGraphEdges::IN ? graph.inEdges() : graph.outEdges();

    GPU::DeviceBuffer<Scalar> scores(device, n);
    GPU::DeviceBuffer<Scalar> nextScores(device, n);
    GPU::fill(scores, Scalar{1});

    Aux::SignalHandler handler;
    double length = 0.;
    double oldLength = 0.;
    iterations = 0;
    do {
        handler.assureRunning();
        oldLength = length;
        // nextScores = alpha * A (1 + scores) + beta; scores is overwritten next iteration.
        GPU::affine(scores, Scalar{1}, Scalar{1});
        GPU::spmv(matrix, scores, nextScores);
        GPU::affine(nextScores, static_cast<Scalar>(alpha), static_cast<Scalar>(beta));
        length = std::sqrt(GPU::dot(nextScores, nextScores));
        std::swap(scores, nextScores);
        ++iterations;
    } while (!Aux::NumericTools::equal(length, oldLength, tol));

    GPU::affine(scores, static_cast<Scalar>(1. / length), Scalar{0});
    return graph.toNodeValues(scores);
}

} // namespace

GPUKatzCentrality::GPUKatzCentrality(const Graph &G, double alpha, double beta, double tol,
                                     GPUBackend backend)
    : Centrality(G, true), alpha(alpha == 0 ? 1. / (1. + GraphTools::maxDegree(G)) : alpha),
      beta(beta), tol(tol), backend(backend) {
    if (alpha < 0) {
        throw std::invalid_argument("GPUKatzCentrality: alpha must be non-negative, got "
                                    + std::to_string(alpha));
    }
    if (!GPU::isBuilt(backend)) {
        throw std::invalid_argument("GPUKatzCentrality: NetworKit is built without the "
                                    + GPU::backendName(backend) + " backend");
    }
}

void GPUKatzCentrality::run() {
    GPU::GPUGraphEdges edges = GPU::GPUGraphEdges::IN;
    if (edgeDirection == EdgeDirection::OUT_EDGES) {
        edges = GPU::GPUGraphEdges::OUT;
    } else if (edgeDirection != EdgeDirection::IN_EDGES) {
        throw std::invalid_argument("GPUKatzCentrality: unsupported edge direction");
    }

    scoreData.assign(G.upperNodeIdBound(), 0.);
    iterations = 0;
    used = GPUBackend::CPU;
    const count n = G.numberOfNodes();
    if (n == 0) {
        hasRun = true;
        return;
    }

    // Two vectors of scores besides the graph.
    const auto device = GPU::Device::openWithFallback(
        backend, GPU::GPUGraph<double>::bytesNeeded(G, edges) + 2 * n * sizeof(double));
    used = device->backend();
    scoreData = device->supportsDouble()
                    ? katzOnDevice<double>(G, device, edges, alpha, beta, tol, iterations)
                    : katzOnDevice<float>(G, device, edges, alpha, beta, tol, iterations);
    hasRun = true;
}

} // namespace NetworKit
