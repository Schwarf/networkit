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
#include <networkit/centrality/ApproxCloseness.hpp>
#include <networkit/centrality/Closeness.hpp>
#include <networkit/centrality/GPUApproxCloseness.hpp>
#include <networkit/centrality/GPUCloseness.hpp>
#include <networkit/centrality/GPUHarmonicCloseness.hpp>
#include <networkit/centrality/GPUKatzCentrality.hpp>
#include <networkit/centrality/HarmonicCloseness.hpp>
#include <networkit/centrality/KatzCentrality.hpp>
#include <networkit/components/ConnectedComponents.hpp>
#include <networkit/generators/ErdosRenyiGenerator.hpp>
#include <networkit/generators/RmatGenerator.hpp>
#include <networkit/gpu/GPUBackend.hpp>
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

// A random graph, with node 3 removed so that node ids have a gap.
Graph randomGraph(count n, double probability, bool directed) {
    Aux::Random::setSeed(42, false);
    Graph G = ErdosRenyiGenerator(n, probability, directed).generate();
    G.removeNode(3);
    return G;
}

// A random graph with a cycle through all nodes, so that it is (strongly) connected.
Graph connectedGraph(count n, bool directed) {
    Aux::Random::setSeed(42, false);
    Graph G = ErdosRenyiGenerator(n, 0.01, directed).generate();
    for (node u = 0; u < n; ++u) {
        if (!G.hasEdge(u, (u + 1) % n)) {
            G.addEdge(u, (u + 1) % n);
        }
    }
    return G;
}

void expectSameScores(const Graph &G, Centrality &expected, Centrality &actual, double tolerance) {
    expected.run();
    actual.run();
    G.forNodes(
        [&](node u) -> void { EXPECT_NEAR(actual.score(u), expected.score(u), tolerance) << u; });
}

} // namespace

class GPUCentralityGTest : public testing::Test {};

TEST_F(GPUCentralityGTest, testKatzMatchesKatzCentrality) {
    const auto directed = randomGraph(300, 0.03, true);
    Graph weighted(directed.upperNodeIdBound(), true, true);
    weighted.removeNode(3);
    directed.forEdges([&](node u, node v) -> void {
        weighted.addEdge(u, v, static_cast<edgeweight>((u + v) % 5 + 1));
    });
    const std::vector<Graph> graphs{randomGraph(300, 0.03, false), directed, weighted};
    for (const auto &G : graphs) {
        for (const auto direction : {EdgeDirection::IN_EDGES, EdgeDirection::OUT_EDGES}) {
            for (const auto backend : backends()) {
                SCOPED_TRACE(GPU::backendName(backend));
                KatzCentrality expected(G);
                expected.edgeDirection = direction;
                GPUKatzCentrality actual(G, 0, 0.1, 1e-8, backend);
                actual.edgeDirection = direction;
                expectSameScores(G, expected, actual, 1e-10);
                EXPECT_GT(actual.numberOfIterations(), 1);
            }
        }
    }
}

TEST_F(GPUCentralityGTest, testKatzArguments) {
    const Graph G(3);
    EXPECT_THAT([&]() { GPUKatzCentrality(G, -1.); },
                ThrowsMessage<std::invalid_argument>(HasSubstr("alpha must be non-negative")));
    if (!GPU::isBuilt(GPUBackend::CUDA)) {
        EXPECT_THAT([&]() { GPUKatzCentrality(G, 0, 0.1, 1e-8, GPUBackend::CUDA); },
                    ThrowsMessage<std::invalid_argument>(HasSubstr("built without the CUDA")));
    }
    const Graph emptyGraph;
    GPUKatzCentrality empty(emptyGraph);
    empty.run();
    EXPECT_TRUE(empty.scores().empty());
}

TEST_F(GPUCentralityGTest, testClosenessStandard) {
    for (const bool directed : {false, true}) {
        const auto G = connectedGraph(300, directed);
        for (const bool normalized : {false, true}) {
            for (const auto backend : backends()) {
                SCOPED_TRACE(GPU::backendName(backend));
                Closeness expected(G, normalized, ClosenessVariant::STANDARD);
                GPUCloseness actual(G, normalized, ClosenessVariant::STANDARD, backend);
                expectSameScores(G, expected, actual, 1e-12);
                EXPECT_DOUBLE_EQ(actual.maximum(), expected.maximum());
            }
        }
    }
}

TEST_F(GPUCentralityGTest, testClosenessGeneralized) {
    for (const bool directed : {false, true}) {
        // Sparse enough for isolated nodes and several components.
        const auto G = randomGraph(300, 0.005, directed);
        for (const bool normalized : {false, true}) {
            for (const auto backend : backends()) {
                SCOPED_TRACE(GPU::backendName(backend));
                Closeness expected(G, normalized, ClosenessVariant::GENERALIZED);
                GPUCloseness actual(G, normalized, ClosenessVariant::GENERALIZED, backend);
                expectSameScores(G, expected, actual, 1e-12);
            }
        }
    }
}

TEST_F(GPUCentralityGTest, testClosenessArguments) {
    Graph weighted(3, true);
    weighted.addEdge(0, 1, 2.);
    weighted.addEdge(1, 2, 2.);
    EXPECT_THAT([&]() { GPUCloseness(weighted, true, ClosenessVariant::GENERALIZED); },
                ThrowsMessage<std::invalid_argument>(HasSubstr("unweighted graphs only")));
    const Graph disconnected(3);
    EXPECT_THAT([&]() { GPUCloseness(disconnected, true, ClosenessVariant::STANDARD); },
                ThrowsMessage<std::invalid_argument>(HasSubstr("not defined on disconnected")));
    const Graph emptyGraph;
    GPUCloseness empty(emptyGraph, true, ClosenessVariant::GENERALIZED);
    empty.run();
    EXPECT_TRUE(empty.scores().empty());
}

TEST_F(GPUCentralityGTest, testHarmonicCloseness) {
    for (const bool directed : {false, true}) {
        const auto G = randomGraph(300, 0.005, directed);
        for (const bool normalized : {false, true}) {
            for (const auto backend : backends()) {
                SCOPED_TRACE(GPU::backendName(backend));
                HarmonicCloseness expected(G, normalized);
                GPUHarmonicCloseness actual(G, normalized, backend);
                expectSameScores(G, expected, actual, 1e-12);
                EXPECT_DOUBLE_EQ(actual.maximum(), expected.maximum());
            }
        }
    }
}

TEST_F(GPUCentralityGTest, testHarmonicClosenessArguments) {
    Graph weighted(2, true);
    weighted.addEdge(0, 1, 2.);
    EXPECT_THAT([&]() { GPUHarmonicCloseness{weighted}; },
                ThrowsMessage<std::invalid_argument>(HasSubstr("unweighted graphs only")));
    const Graph singleNode(1);
    GPUHarmonicCloseness single(singleNode);
    single.run();
    EXPECT_EQ(single.score(0), 0.);
}

TEST_F(GPUCentralityGTest, testApproxClosenessMatchesApproxCloseness) {
    const auto G = connectedGraph(500, false);
    // With epsilon 0 the estimator does not depend on the order of nodes at the same distance.
    for (const double epsilon : {0., 0.1}) {
        for (const auto backend : backends()) {
            SCOPED_TRACE(GPU::backendName(backend));
            Aux::Random::setSeed(7, false);
            ApproxCloseness expected(G, 20, epsilon, true);
            expected.run();
            Aux::Random::setSeed(7, false);
            GPUApproxCloseness actual(G, 20, epsilon, true, ApproxCloseness::OUTBOUND, backend);
            actual.run();
            const auto expectedErrors = expected.getSquareErrorEstimates();
            const auto actualErrors = actual.getSquareErrorEstimates();
            G.forNodes([&](node u) -> void {
                EXPECT_NEAR(actual.score(u), expected.score(u), 1e-12 * expected.score(u)) << u;
                EXPECT_NEAR(actualErrors[u], expectedErrors[u], 1e-9 * (1 + expectedErrors[u]))
                    << u;
            });
            if (backend == GPUBackend::CPU) {
                EXPECT_EQ(actual.usedBackend(), GPUBackend::CPU);
            }
        }
    }
}

TEST_F(GPUCentralityGTest, testApproxClosenessFallsBackOnDirectedGraphs) {
    const auto G = connectedGraph(200, true);
    Aux::Random::setSeed(7, false);
    ApproxCloseness expected(G, 10);
    expected.run();
    Aux::Random::setSeed(7, false);
    GPUApproxCloseness actual(G, 10);
    actual.run();
    EXPECT_EQ(actual.usedBackend(), GPUBackend::CPU);
    G.forNodes([&](node u) -> void { EXPECT_DOUBLE_EQ(actual.score(u), expected.score(u)); });
}

TEST_F(GPUCentralityGTest, testApproxClosenessArguments) {
    const Graph G(3);
    EXPECT_THAT([&]() { GPUApproxCloseness(G, 0); },
                ThrowsMessage<std::invalid_argument>(HasSubstr("at least one sample")));
    if (!GPU::isBuilt(GPUBackend::CUDA)) {
        EXPECT_THAT(
            [&]() {
                GPUApproxCloseness(G, 1, 0.1, false, ApproxCloseness::OUTBOUND, GPUBackend::CUDA);
            },
            ThrowsMessage<std::invalid_argument>(HasSubstr("built without the CUDA")));
    }
}

namespace {

// The median of three runs, in milliseconds.
double medianMilliseconds(const std::function<void()> &algorithm, count repetitions = 3) {
    std::vector<double> times;
    for (count repetition = 0; repetition < repetitions; ++repetition) {
        Aux::Timer timer;
        timer.start();
        algorithm();
        timer.stop();
        times.push_back(static_cast<double>(timer.elapsedMicroseconds()) / 1000.);
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

count maxScale(count fallback) {
    const char *variable = std::getenv("NETWORKIT_GPU_BENCHMARK_MAX_SCALE");
    return variable == nullptr ? fallback : std::stoul(variable);
}

double maxRelativeError(const Graph &G, Centrality &expected, Centrality &actual) {
    double result = 0.;
    G.forNodes([&](node u) -> void {
        if (expected.score(u) != 0.) {
            result =
                std::max(result, std::abs(actual.score(u) - expected.score(u)) / expected.score(u));
        }
    });
    return result;
}

} // namespace

// The time of each algorithm, transfers to the device included, on RMAT graphs with 2^scale nodes
// and 16 * 2^scale edges; NETWORKIT_GPU_BENCHMARK_MAX_SCALE sets the largest scale.
TEST(GPUCentralityBenchmark, DISABLED_katz) {
    std::cout << "scale,nodes,edges,iterations,backend,cpu_ms,cpu_device_ms,gpu_ms,cpu/gpu,"
                 "max_error\n";
    for (count scale = 10; scale <= maxScale(22); scale += 2) {
        Aux::Random::setSeed(42, true);
        const auto G = RmatGenerator(scale, 16, 0.57, 0.19, 0.19, 0.05).generate();
        KatzCentrality cpu(G);
        GPUKatzCentrality cpuDevice(G, 0, 0.1, 1e-8, GPUBackend::CPU);
        GPUKatzCentrality gpu(G);
        const double cpuMilliseconds = medianMilliseconds([&]() -> void { cpu.run(); });
        const double cpuDeviceMilliseconds = medianMilliseconds([&]() -> void { cpuDevice.run(); });
        const double gpuMilliseconds = medianMilliseconds([&]() -> void { gpu.run(); });
        std::cout << scale << ',' << G.numberOfNodes() << ',' << G.numberOfEdges() << ','
                  << gpu.numberOfIterations() << ',' << GPU::backendName(gpu.usedBackend()) << ','
                  << cpuMilliseconds << ',' << cpuDeviceMilliseconds << ',' << gpuMilliseconds
                  << ',' << cpuMilliseconds / gpuMilliseconds << ','
                  << maxRelativeError(G, cpu, gpu) << '\n';
    }
}

TEST(GPUCentralityBenchmark, DISABLED_closeness) {
    std::cout << "algorithm,scale,nodes,edges,backend,cpu_ms,cpu_device_ms,gpu_ms,cpu/gpu,"
                 "max_error\n";
    for (count scale = 10; scale <= maxScale(16); scale += 2) {
        Aux::Random::setSeed(42, true);
        const auto G = RmatGenerator(scale, 16, 0.57, 0.19, 0.19, 0.05).generate();
        const auto report = [&](const char *name, Centrality &cpu, Centrality &cpuDevice,
                                Centrality &gpu,
                                const std::function<GPUBackend()> &usedBackend) -> void {
            const double cpuMilliseconds = medianMilliseconds([&]() -> void { cpu.run(); }, 1);
            const double cpuDeviceMilliseconds =
                medianMilliseconds([&]() -> void { cpuDevice.run(); }, 1);
            const double gpuMilliseconds = medianMilliseconds([&]() -> void { gpu.run(); }, 1);
            std::cout << name << ',' << scale << ',' << G.numberOfNodes() << ','
                      << G.numberOfEdges() << ',' << GPU::backendName(usedBackend()) << ','
                      << cpuMilliseconds << ',' << cpuDeviceMilliseconds << ',' << gpuMilliseconds
                      << ',' << cpuMilliseconds / gpuMilliseconds << ','
                      << maxRelativeError(G, cpu, gpu) << std::endl;
        };

        Closeness closeness(G, true, ClosenessVariant::GENERALIZED);
        GPUCloseness closenessOnCpuDevice(G, true, ClosenessVariant::GENERALIZED, GPUBackend::CPU);
        GPUCloseness gpuCloseness(G, true, ClosenessVariant::GENERALIZED);
        report("closeness", closeness, closenessOnCpuDevice, gpuCloseness,
               [&]() -> GPUBackend { return gpuCloseness.usedBackend(); });

        HarmonicCloseness harmonic(G);
        GPUHarmonicCloseness harmonicOnCpuDevice(G, true, GPUBackend::CPU);
        GPUHarmonicCloseness gpuHarmonic(G);
        report("harmonic", harmonic, harmonicOnCpuDevice, gpuHarmonic,
               [&]() -> GPUBackend { return gpuHarmonic.usedBackend(); });
    }
}

// ApproxCloseness on the largest component of RMAT graphs, 64 samples, epsilon 0.1.
TEST(GPUCentralityBenchmark, DISABLED_approxCloseness) {
    std::cout << "scale,nodes,edges,backend,cpu_ms,cpu_device_ms,gpu_ms,cpu/gpu,max_error\n";
    constexpr count samples = 64;
    for (count scale = 14; scale <= maxScale(20); scale += 2) {
        Aux::Random::setSeed(42, true);
        const auto G = ConnectedComponents::extractLargestConnectedComponent(
            RmatGenerator(scale, 16, 0.57, 0.19, 0.19, 0.05).generate(), true);
        ApproxCloseness cpu(G, samples);
        GPUApproxCloseness cpuDevice(G, samples, 0.1, false, ApproxCloseness::OUTBOUND,
                                     GPUBackend::CPU);
        GPUApproxCloseness gpu(G, samples);
        // The same samples for all three.
        const auto seeded = [](Centrality &algorithm) -> std::function<void()> {
            return [&algorithm]() -> void {
                Aux::Random::setSeed(7, true);
                algorithm.run();
            };
        };
        const double cpuMilliseconds = medianMilliseconds(seeded(cpu));
        const double cpuDeviceMilliseconds = medianMilliseconds(seeded(cpuDevice));
        const double gpuMilliseconds = medianMilliseconds(seeded(gpu));
        std::cout << scale << ',' << G.numberOfNodes() << ',' << G.numberOfEdges() << ','
                  << GPU::backendName(gpu.usedBackend()) << ',' << cpuMilliseconds << ','
                  << cpuDeviceMilliseconds << ',' << gpuMilliseconds << ','
                  << cpuMilliseconds / gpuMilliseconds << ',' << maxRelativeError(G, cpu, gpu)
                  << std::endl;
    }
}

} // namespace NetworKit
