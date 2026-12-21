// networkit-format
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <networkit/auxiliary/Random.hpp>
#include <networkit/auxiliary/Timer.hpp>
#include <networkit/components/ConnectedComponents.hpp>
#include <networkit/distance/EffectiveDiameter.hpp>
#include <networkit/distance/GPUEffectiveDiameter.hpp>
#include <networkit/distance/GPUNeighborhoodFunction.hpp>
#include <networkit/distance/NeighborhoodFunction.hpp>
#include <networkit/generators/ErdosRenyiGenerator.hpp>
#include <networkit/generators/RmatGenerator.hpp>
#include <networkit/gpu/GPUBackend.hpp>
#include <networkit/graph/BFS.hpp>
#include <networkit/graph/Graph.hpp>

namespace NetworKit {

using ::testing::HasSubstr;
using ::testing::ThrowsMessage;

namespace {

// The backends NetworKit is built with, except Metal, which has no GPU::Device yet.
std::vector<GPUBackend> backends() {
    std::vector<GPUBackend> result{GPUBackend::AUTO, GPUBackend::CPU};
    if (GPU::isBuilt(GPUBackend::CUDA)) {
        result.push_back(GPUBackend::CUDA);
    }
    return result;
}

// A random graph with a path through all nodes, so that it is connected.
Graph connectedGraph(count n, double probability) {
    Aux::Random::setSeed(42, false);
    Graph G = ErdosRenyiGenerator(n, probability).generate();
    for (node u = 0; u + 1 < n; ++u) {
        if (!G.hasEdge(u, u + 1)) {
            G.addEdge(u, u + 1);
        }
    }
    return G;
}

// The effective diameter from one sequential BFS per node, in parallel over the nodes: the
// definition of GPUEffectiveDiameter, as fast CPU code.
double effectiveDiameterByBfs(const Graph &G, double ratio) {
    const auto threshold =
        static_cast<count>(std::ceil(ratio * static_cast<double>(G.numberOfNodes())));
    count sum = 0;
#pragma omp parallel for reduction(+ : sum) schedule(dynamic)
    for (omp_index u = 0; u < static_cast<omp_index>(G.upperNodeIdBound()); ++u) {
        if (!G.hasNode(static_cast<node>(u))) {
            continue;
        }
        count reached = 0;
        count h = 1;
        Traversal::BFSfrom(G, static_cast<node>(u), [&](node, count distance) -> void {
            if (reached < threshold) {
                ++reached;
                if (reached >= threshold) {
                    h = std::max<count>(distance, 1);
                }
            }
        });
        sum += h;
    }
    return static_cast<double>(sum) / static_cast<double>(G.numberOfNodes());
}

} // namespace

class GPUDistanceGTest : public testing::Test {};

TEST_F(GPUDistanceGTest, testNeighborhoodFunction) {
    for (const double probability : {0.002, 0.02}) {
        const auto G = connectedGraph(300, probability);
        NeighborhoodFunction expected(G);
        expected.run();
        for (const auto backend : backends()) {
            SCOPED_TRACE(GPU::backendName(backend));
            GPUNeighborhoodFunction actual(G, backend);
            actual.run();
            EXPECT_EQ(actual.getNeighborhoodFunction(), expected.getNeighborhoodFunction());
        }
    }
}

TEST_F(GPUDistanceGTest, testEffectiveDiameter) {
    for (const double probability : {0.002, 0.02}) {
        const auto G = connectedGraph(300, probability);
        for (const double ratio : {0.5, 0.9, 1.}) {
            EffectiveDiameter expected(G, ratio);
            expected.run();
            EXPECT_DOUBLE_EQ(effectiveDiameterByBfs(G, ratio), expected.getEffectiveDiameter());
            for (const auto backend : backends()) {
                SCOPED_TRACE(GPU::backendName(backend));
                GPUEffectiveDiameter actual(G, ratio, backend);
                actual.run();
                EXPECT_DOUBLE_EQ(actual.getEffectiveDiameter(), expected.getEffectiveDiameter());
            }
        }
    }
}

TEST_F(GPUDistanceGTest, testArguments) {
    const Graph directed(3, false, true);
    const Graph disconnected(3);
    EXPECT_THAT([&]() { GPUNeighborhoodFunction{directed}; },
                ThrowsMessage<std::invalid_argument>(HasSubstr("undirected graphs only")));
    EXPECT_THAT([&]() { GPUNeighborhoodFunction{disconnected}; },
                ThrowsMessage<std::invalid_argument>(HasSubstr("connected graphs only")));
    EXPECT_THAT([&]() { GPUEffectiveDiameter{disconnected}; },
                ThrowsMessage<std::invalid_argument>(HasSubstr("connected graphs only")));
    const Graph single(1);
    EXPECT_THAT([&]() { GPUEffectiveDiameter(single, 0.); },
                ThrowsMessage<std::invalid_argument>(HasSubstr("ratio must be in (0, 1]")));
    GPUEffectiveDiameter alone(single);
    alone.run();
    EXPECT_DOUBLE_EQ(alone.getEffectiveDiameter(), 1.);
}

namespace {

double milliseconds(const std::function<void()> &algorithm) {
    Aux::Timer timer;
    timer.start();
    algorithm();
    timer.stop();
    return static_cast<double>(timer.elapsedMicroseconds()) / 1000.;
}

count maxScale(count fallback) {
    const char *variable = std::getenv("NETWORKIT_GPU_BENCHMARK_MAX_SCALE");
    return variable == nullptr ? fallback : std::stoul(variable);
}

} // namespace

// The largest components of RMAT graphs with 2^scale nodes and 16 * 2^scale edges, one run each,
// transfers included. EffectiveDiameter needs n^2 bits and O(h m n) time, so it runs only up to
// 2^12 nodes; the parallel BFS baseline computes the same value.
TEST(GPUDistanceBenchmark, DISABLED_allSources) {
    std::cout << "algorithm,scale,nodes,edges,backend,cpu_ms,cpu_bfs_ms,cpu_device_ms,gpu_ms,"
                 "cpu/gpu,cpu_bfs/gpu\n";
    for (count scale = 10; scale <= maxScale(16); scale += 2) {
        Aux::Random::setSeed(42, true);
        const auto G = ConnectedComponents::extractLargestConnectedComponent(
            RmatGenerator(scale, 16, 0.57, 0.19, 0.19, 0.05).generate(), true);

        NeighborhoodFunction neighborhood(G);
        GPUNeighborhoodFunction neighborhoodOnCpuDevice(G, GPUBackend::CPU);
        GPUNeighborhoodFunction gpuNeighborhood(G);
        const double nfCpu = milliseconds([&]() -> void { neighborhood.run(); });
        const double nfCpuDevice = milliseconds([&]() -> void { neighborhoodOnCpuDevice.run(); });
        const double nfGpu = milliseconds([&]() -> void { gpuNeighborhood.run(); });
        EXPECT_EQ(gpuNeighborhood.getNeighborhoodFunction(),
                  neighborhood.getNeighborhoodFunction());
        // NeighborhoodFunction is already one BFS per node in parallel, so it is its own baseline.
        std::cout << "neighborhood," << scale << ',' << G.numberOfNodes() << ','
                  << G.numberOfEdges() << ',' << GPU::backendName(gpuNeighborhood.usedBackend())
                  << ',' << nfCpu << ',' << nfCpu << ',' << nfCpuDevice << ',' << nfGpu << ','
                  << nfCpu / nfGpu << ',' << nfCpu / nfGpu << std::endl;

        double edCpu = 0.;
        double expected = 0.;
        if (scale <= 12) {
            EffectiveDiameter effective(G);
            edCpu = milliseconds([&]() -> void { effective.run(); });
            expected = effective.getEffectiveDiameter();
        }
        double byBfs = 0.;
        const double edCpuBfs =
            milliseconds([&]() -> void { byBfs = effectiveDiameterByBfs(G, 0.9); });
        GPUEffectiveDiameter effectiveOnCpuDevice(G, 0.9, GPUBackend::CPU);
        GPUEffectiveDiameter gpuEffective(G);
        const double edCpuDevice = milliseconds([&]() -> void { effectiveOnCpuDevice.run(); });
        const double edGpu = milliseconds([&]() -> void { gpuEffective.run(); });
        EXPECT_DOUBLE_EQ(gpuEffective.getEffectiveDiameter(), byBfs);
        if (scale <= 12) {
            EXPECT_DOUBLE_EQ(gpuEffective.getEffectiveDiameter(), expected);
        }
        std::cout << "effective_diameter," << scale << ',' << G.numberOfNodes() << ','
                  << G.numberOfEdges() << ',' << GPU::backendName(gpuEffective.usedBackend()) << ','
                  << edCpu << ',' << edCpuBfs << ',' << edCpuDevice << ',' << edGpu << ','
                  << edCpu / edGpu << ',' << edCpuBfs / edGpu << std::endl;
    }
}

} // namespace NetworKit
