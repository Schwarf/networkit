// networkit-format
#include <algorithm>
#include <cstdint>
#include <memory>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <networkit/gpu/Device.hpp>
#include <networkit/gpu/DeviceBuffer.hpp>
#include <networkit/gpu/GPUBackend.hpp>
#include <networkit/gpu/GPUGraph.hpp>
#include <networkit/gpu/Operations.hpp>
#include <networkit/graph/BFS.hpp>
#include <networkit/graph/Graph.hpp>

namespace NetworKit {

using ::testing::DoubleEq;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::ThrowsMessage;

namespace {

// The CPU device, and the CUDA device if there is a GPU.
std::vector<std::shared_ptr<GPU::Device>> devices() {
    std::vector<std::shared_ptr<GPU::Device>> result{GPU::Device::open(GPUBackend::CPU)};
    if (GPU::isBuilt(GPUBackend::CUDA)) {
        if (auto cuda = GPU::Device::open(GPUBackend::CUDA)) {
            result.push_back(std::move(cuda));
        }
    }
    return result;
}

template <class Scalar>
GPU::DeviceBuffer<Scalar> buffer(const std::shared_ptr<GPU::Device> &device,
                                 const std::vector<Scalar> &values) {
    return GPU::DeviceBuffer<Scalar>(device, values);
}

// Copies an array of a DeviceCsr to the host.
template <class T>
std::vector<std::remove_const_t<T>> download(GPU::Device &device, GPU::DeviceSpan<T> array) {
    std::vector<std::remove_const_t<T>> result(array.size);
    if (array.size > 0) {
        device.copyToHost(result.data(), array.handle, array.size * sizeof(T));
    }
    return result;
}

// The distances of a bfs from source over the out-edges of graph.
template <class Scalar>
std::pair<std::vector<uint32_t>, GPU::BfsResult> bfs(const GPU::GPUGraph<Scalar> &graph,
                                                     node source) {
    GPU::DeviceBuffer<uint32_t> distances(graph.device(), graph.numberOfNodes());
    const auto result = GPU::bfs(graph.outEdges(), graph.indexOf(source), distances);
    return {distances.download(), result};
}

// 0 -> 1 (weight 2), 0 -> 2 (weight 3), 2 -> 1 (weight 4), 3 -> 0 (weight 5), node 1 removed
// later in some tests.
Graph weightedDirectedGraph() {
    Graph G(4, true, true);
    G.addEdge(0, 1, 2.);
    G.addEdge(0, 2, 3.);
    G.addEdge(2, 1, 4.);
    G.addEdge(3, 0, 5.);
    return G;
}

} // namespace

template <class Scalar>
class GPUOperationsGTest : public testing::Test {};

using Scalars = testing::Types<float, double>;
TYPED_TEST_SUITE(GPUOperationsGTest, Scalars, );

TYPED_TEST(GPUOperationsGTest, testElementwise) {
    using Scalar = TypeParam;
    for (const auto &device : devices()) {
        SCOPED_TRACE(device->name());
        auto x = buffer<Scalar>(device, {1, 2, 0, 4});
        auto y = buffer<Scalar>(device, {0, 0, 0, 0});

        GPU::fill(y, Scalar{3});
        EXPECT_THAT(y.download(), ElementsAre(3, 3, 3, 3));

        GPU::affine(y, Scalar{2}, Scalar{-1});
        EXPECT_THAT(y.download(), ElementsAre(5, 5, 5, 5));

        GPU::axpy(Scalar{2}, x, y);
        EXPECT_THAT(y.download(), ElementsAre(7, 9, 5, 13));

        auto z = buffer<Scalar>(device, {0, 0, 0, 0});
        GPU::multiply(x, y, z);
        EXPECT_THAT(z.download(), ElementsAre(7, 18, 0, 52));

        GPU::reciprocal(x, z);
        EXPECT_THAT(z.download(), ElementsAre(1, 0.5, 0, 0.25));
    }
}

TYPED_TEST(GPUOperationsGTest, testReductions) {
    using Scalar = TypeParam;
    for (const auto &device : devices()) {
        SCOPED_TRACE(device->name());
        const auto x = buffer<Scalar>(device, {1, 2, 3, 4});
        const auto y = buffer<Scalar>(device, {2, 0, 1, 8});
        EXPECT_THAT(GPU::sum(x), DoubleEq(10.));
        EXPECT_THAT(GPU::dot(x, y), DoubleEq(37.));
        EXPECT_THAT(GPU::squaredDistance(x, y), DoubleEq(1. + 4. + 4. + 16.));

        const GPU::DeviceBuffer<Scalar> empty(device, 0);
        EXPECT_THAT(GPU::sum(empty), DoubleEq(0.));
    }
}

TYPED_TEST(GPUOperationsGTest, testReductionsOverManyBlocks) {
    using Scalar = TypeParam;
    // More elements than the CUDA kernels have threads, so that each thread adds several.
    constexpr count n = 3'000'000;
    for (const auto &device : devices()) {
        SCOPED_TRACE(device->name());
        GPU::DeviceBuffer<Scalar> x(device, n);
        GPU::fill(x, Scalar{1});
        EXPECT_THAT(GPU::sum(x), DoubleEq(static_cast<double>(n)));
    }
}

TYPED_TEST(GPUOperationsGTest, testSpmv) {
    using Scalar = TypeParam;
    for (const auto &device : devices()) {
        SCOPED_TRACE(device->name());
        // [[0 2 0]
        //  [1 0 3]
        //  [0 0 0]]
        const auto rowBegins = GPU::DeviceBuffer<uint64_t>(device, {0, 1, 3, 3});
        const auto columns = GPU::DeviceBuffer<uint32_t>(device, {1, 0, 2});
        const auto values = buffer<Scalar>(device, {2, 1, 3});
        const auto x = buffer<Scalar>(device, {1, 10, 100});
        auto y = buffer<Scalar>(device, {-1, -1, -1});

        GPU::spmv(GPU::DeviceCsr<Scalar>{3, rowBegins.span(), columns.span(), values.span()}, x, y);
        EXPECT_THAT(y.download(), ElementsAre(20, 301, 0));

        // Without values, each entry is 1.
        GPU::spmv(GPU::DeviceCsr<Scalar>{3, rowBegins.span(), columns.span(), {}}, x, y);
        EXPECT_THAT(y.download(), ElementsAre(10, 101, 0));
    }
}

TYPED_TEST(GPUOperationsGTest, testSpmvLongRows) {
    using Scalar = TypeParam;
    // A full matrix with more entries per row than a warp has lanes, so that CUDA splits rows.
    constexpr count n = 40;
    std::vector<uint64_t> rowBegins(n + 1);
    std::vector<uint32_t> columns;
    std::vector<Scalar> x(n);
    for (count row = 0; row < n; ++row) {
        rowBegins[row + 1] = rowBegins[row] + n;
        x[row] = static_cast<Scalar>(row + 1);
        for (count column = 0; column < n; ++column) {
            columns.push_back(static_cast<uint32_t>(column));
        }
    }
    for (const auto &device : devices()) {
        SCOPED_TRACE(device->name());
        const GPU::DeviceBuffer<uint64_t> rowBeginBuffer(device, rowBegins);
        const GPU::DeviceBuffer<uint32_t> columnBuffer(device, columns);
        const auto xBuffer = buffer<Scalar>(device, x);
        GPU::DeviceBuffer<Scalar> y(device, n);
        GPU::spmv(GPU::DeviceCsr<Scalar>{n, rowBeginBuffer.span(), columnBuffer.span(), {}},
                  xBuffer, y);
        // 1 + 2 + ... + 40
        EXPECT_THAT(y.download(), Each(Scalar{820}));
    }
}

TYPED_TEST(GPUOperationsGTest, testGraphWithRemovedNode) {
    using Scalar = TypeParam;
    auto G = weightedDirectedGraph();
    G.removeNode(1);
    for (const auto &device : devices()) {
        SCOPED_TRACE(device->name());
        const GPU::GPUGraph<Scalar> graph(G, device);

        EXPECT_THAT(graph.nodes(), ElementsAre(0, 2, 3));
        EXPECT_EQ(graph.indexOf(3), 2);
        EXPECT_THAT([&]() { graph.indexOf(1); },
                    ThrowsMessage<std::invalid_argument>(HasSubstr("1 is not a node")));
        EXPECT_TRUE(graph.isDirected());
        EXPECT_TRUE(graph.isWeighted());
        // In-edges: 0 <- 3, 2 <- 0, none for 3.
        EXPECT_THAT(download(*device, graph.inEdges().rowBegins), ElementsAre(0, 1, 2, 2));
        EXPECT_THAT(download(*device, graph.inEdges().columns), ElementsAre(2, 0));
        EXPECT_THAT(download(*device, graph.inEdges().values), ElementsAre(5, 3));
        EXPECT_THAT(graph.weightedOutDegrees().download(), ElementsAre(3, 0, 5));

        EXPECT_THAT(graph.toNodeValues(graph.weightedOutDegrees()), ElementsAre(3, 0, 0, 5));
        const GPU::DeviceBuffer<Scalar> tooShort(device, 2);
        EXPECT_THAT([&]() { graph.toNodeValues(tooShort); },
                    ThrowsMessage<std::invalid_argument>(HasSubstr("expected 3 values, got 2")));
    }
}

TYPED_TEST(GPUOperationsGTest, testUndirectedUnweightedGraph) {
    using Scalar = TypeParam;
    // A path 0 - 1 - 2, and a self-loop at 2.
    Graph G(3);
    G.addEdge(0, 1);
    G.addEdge(1, 2);
    G.addEdge(2, 2);
    for (const auto &device : devices()) {
        SCOPED_TRACE(device->name());
        const GPU::GPUGraph<Scalar> graph(G, device);
        EXPECT_FALSE(graph.isWeighted());
        EXPECT_THAT(download(*device, graph.inEdges().values), IsEmpty());
        EXPECT_THAT(download(*device, graph.inEdges().rowBegins), ElementsAre(0, 1, 3, 5));
        EXPECT_THAT(download(*device, graph.inEdges().columns), ElementsAre(1, 0, 2, 1, 2));

        // The spmv of the in-edges sums the values of the neighbors.
        const auto x = buffer<Scalar>(device, {1, 10, 100});
        auto y = buffer<Scalar>(device, {0, 0, 0});
        GPU::spmv(graph.inEdges(), x, y);
        EXPECT_THAT(y.download(), ElementsAre(10, 101, 110));
    }
}

TYPED_TEST(GPUOperationsGTest, testEmptyGraph) {
    using Scalar = TypeParam;
    for (const auto &device : devices()) {
        SCOPED_TRACE(device->name());
        const GPU::GPUGraph<Scalar> graph(Graph(), device);
        EXPECT_EQ(graph.numberOfNodes(), 0);
        EXPECT_THAT(download(*device, graph.inEdges().rowBegins), ElementsAre(0));
        EXPECT_THAT(download(*device, graph.inEdges().columns), IsEmpty());
    }
}

TYPED_TEST(GPUOperationsGTest, testBfsUndirected) {
    using Scalar = TypeParam;
    constexpr uint32_t unreached = GPU::unreachable;
    // A path 0 - 1 - 2 - 3, and node 4 alone.
    Graph G(5);
    G.addEdge(0, 1);
    G.addEdge(1, 2);
    G.addEdge(2, 3);
    for (const auto &device : devices()) {
        SCOPED_TRACE(device->name());
        const GPU::GPUGraph<Scalar> graph(G, device);
        EXPECT_TRUE(graph.hasOutEdges());

        const auto [distances, result] = bfs(graph, 1);
        EXPECT_THAT(distances, ElementsAre(1, 0, 1, 2, unreached));
        EXPECT_EQ(result.reached, 4);
        EXPECT_EQ(result.depth, 2);
        EXPECT_THAT(result.nodesAtDistance, ElementsAre(1, 2, 1));

        const auto [alone, aloneResult] = bfs(graph, 4);
        EXPECT_THAT(alone, ElementsAre(unreached, unreached, unreached, unreached, 0));
        EXPECT_EQ(aloneResult.reached, 1);
        EXPECT_EQ(aloneResult.depth, 0);
        EXPECT_THAT(aloneResult.nodesAtDistance, ElementsAre(1));
    }
}

TYPED_TEST(GPUOperationsGTest, testBfsDirected) {
    using Scalar = TypeParam;
    constexpr uint32_t unreached = GPU::unreachable;
    auto G = weightedDirectedGraph();
    for (const auto &device : devices()) {
        SCOPED_TRACE(device->name());
        const GPU::GPUGraph<Scalar> graph(G, device, GPU::GPUGraphEdges::OUT);
        // 3 -> 0 -> 1, 2: the search follows the edges, not their reverse.
        const auto [distances, result] = bfs(graph, 3);
        EXPECT_THAT(distances, ElementsAre(1, 2, 2, 0));
        EXPECT_EQ(result.reached, 4);
        EXPECT_EQ(result.depth, 2);
        EXPECT_THAT(bfs(graph, 1).first, ElementsAre(unreached, 0, unreached, unreached));
    }

    // Without node 0, the device numbers the nodes 1, 2, 3 as 0, 1, 2.
    G.removeNode(0);
    for (const auto &device : devices()) {
        SCOPED_TRACE(device->name());
        const GPU::GPUGraph<Scalar> graph(G, device, GPU::GPUGraphEdges::OUT);
        EXPECT_THAT(bfs(graph, 2).first, ElementsAre(1, 0, unreached));
    }
}

TYPED_TEST(GPUOperationsGTest, testBfsHighDegree) {
    using Scalar = TypeParam;
    // A star with center 0 and leaves 1 to 100, more than a warp has lanes, and an edge 100 - 101.
    Graph G(102);
    for (node leaf = 1; leaf <= 100; ++leaf) {
        G.addEdge(0, leaf);
    }
    G.addEdge(100, 101);
    for (const auto &device : devices()) {
        SCOPED_TRACE(device->name());
        const GPU::GPUGraph<Scalar> graph(G, device);
        const auto [distances, result] = bfs(graph, 1);
        EXPECT_EQ(distances[0], 1);
        EXPECT_THAT(std::vector<uint32_t>(distances.begin() + 2, distances.begin() + 101), Each(2));
        EXPECT_EQ(distances[101], 3);
        EXPECT_EQ(result.reached, 102);
        EXPECT_EQ(result.depth, 3);
    }
}

template <class GraphT>
class GPUGraphTypesGTest : public testing::Test {};

using GraphTypes = testing::Types<Graph, AdjListGraph<uint32_t, float>, AdjListGraph<int, int>,
                                  AdjListGraph<uint16_t, double>>;
TYPED_TEST_SUITE(GPUGraphTypesGTest, GraphTypes, );

static_assert(GPU::GPUGraphInput<Graph>);
static_assert(!GPU::GPUGraphInput<std::vector<node>>);

TYPED_TEST(GPUGraphTypesGTest, testWeightedDirectedGraphWithRemovedNode) {
    using GraphT = TypeParam;
    using NodeT = typename GraphT::NodeT;
    using EdgeWeightT = typename GraphT::EdgeWeightT;
    // The graph of weightedDirectedGraph(), with node 1 removed.
    GraphT G(4, true, true);
    G.addEdge(NodeT{0}, NodeT{1}, EdgeWeightT{2});
    G.addEdge(NodeT{0}, NodeT{2}, EdgeWeightT{3});
    G.addEdge(NodeT{2}, NodeT{1}, EdgeWeightT{4});
    G.addEdge(NodeT{3}, NodeT{0}, EdgeWeightT{5});
    G.removeNode(NodeT{1});
    for (const auto &device : devices()) {
        SCOPED_TRACE(device->name());
        // 4 row begins, 3 out-degrees, 2 columns and 2 weights.
        EXPECT_EQ(GPU::GPUGraph<double>::bytesNeeded(G), 4 * 8 + 3 * 8 + 2 * (4 + 8));
        const GPU::GPUGraph<double> graph(G, device);
        EXPECT_THAT(graph.nodes(), ElementsAre(0, 2, 3));
        EXPECT_THAT(download(*device, graph.inEdges().rowBegins), ElementsAre(0, 1, 2, 2));
        EXPECT_THAT(download(*device, graph.inEdges().columns), ElementsAre(2, 0));
        EXPECT_THAT(download(*device, graph.inEdges().values), ElementsAre(5, 3));
        EXPECT_THAT(graph.weightedOutDegrees().download(), ElementsAre(3, 0, 5));
        EXPECT_THAT(graph.toNodeValues(graph.weightedOutDegrees()), ElementsAre(3, 0, 0, 5));
    }
}

class GPUGTest : public testing::Test {};

TEST_F(GPUGTest, testOpenCpu) {
    const auto device = GPU::Device::open(GPUBackend::CPU);
    ASSERT_NE(device, nullptr);
    EXPECT_EQ(device->backend(), GPUBackend::CPU);
    EXPECT_TRUE(device->supportsDouble());
    // The same device every time.
    EXPECT_EQ(GPU::Device::open(GPUBackend::CPU), device);
}

TEST_F(GPUGTest, testOpenUnbuiltBackend) {
    for (const auto backend : {GPUBackend::CUDA, GPUBackend::METAL}) {
        if (!GPU::isBuilt(backend)) {
            EXPECT_THAT([&]() { GPU::Device::open(backend); },
                        ThrowsMessage<std::invalid_argument>(HasSubstr("built without the")));
        }
    }
}

TEST_F(GPUGTest, testOpenCuda) {
    if (!GPU::isBuilt(GPUBackend::CUDA)) {
        GTEST_SKIP() << "NetworKit is built without CUDA";
    }
    const auto device = GPU::Device::open(GPUBackend::CUDA);
    if (!device) {
        GTEST_SKIP() << "No CUDA GPU";
    }
    EXPECT_EQ(device->backend(), GPUBackend::CUDA);
    EXPECT_EQ(GPU::Device::open(GPUBackend::AUTO), device);
    EXPECT_GT(device->freeMemory(), 0);

    // Operations on buffers of two devices.
    auto onCuda = GPU::DeviceBuffer<double>(device, std::vector<double>{1.});
    auto onCpu =
        GPU::DeviceBuffer<double>(GPU::Device::open(GPUBackend::CPU), std::vector<double>{1.});
    EXPECT_THAT([&]() { GPU::axpy(1., onCuda, onCpu); },
                ThrowsMessage<std::invalid_argument>(HasSubstr("different devices")));
}

TEST_F(GPUGTest, testOpenWithFallback) {
    const auto cpu = GPU::Device::open(GPUBackend::CPU);
    EXPECT_EQ(GPU::Device::openWithFallback(GPUBackend::CPU, 1), cpu);
    // No GPU has this much memory, so every backend falls back to the CPU device.
    for (const auto backend : {GPUBackend::AUTO, GPUBackend::CUDA}) {
        if (GPU::isBuilt(backend)) {
            EXPECT_EQ(GPU::Device::openWithFallback(backend, count{1} << 62), cpu);
        } else {
            EXPECT_THAT([&]() { GPU::Device::openWithFallback(backend, 1); },
                        ThrowsMessage<std::invalid_argument>(HasSubstr("built without the")));
        }
    }
    if (const auto cuda =
            GPU::isBuilt(GPUBackend::CUDA) ? GPU::Device::open(GPUBackend::CUDA) : nullptr) {
        EXPECT_EQ(GPU::Device::openWithFallback(GPUBackend::AUTO, 1), cuda);
    }
}

TEST_F(GPUGTest, testBuffer) {
    for (const auto &device : devices()) {
        SCOPED_TRACE(device->name());
        auto x = GPU::DeviceBuffer<int>(device, std::vector<int>{1, 2, 3});
        EXPECT_EQ(x.owner(), device);
        EXPECT_THAT(x.download(), ElementsAre(1, 2, 3));
        x.upload({4, 5, 6});
        EXPECT_THAT(x.download(), ElementsAre(4, 5, 6));
        EXPECT_THAT([&]() { x.upload({1}); }, ThrowsMessage<std::invalid_argument>(
                                                  HasSubstr("got 1 elements for a buffer of 3")));

        // Moving leaves an empty buffer on no device.
        const auto y = std::move(x);
        EXPECT_THAT(y.download(), ElementsAre(4, 5, 6));
        // NOLINTNEXTLINE(bugprone-use-after-move)
        EXPECT_EQ(x.size(), 0);
        EXPECT_EQ(x.owner(), nullptr);

        EXPECT_THAT(GPU::DeviceBuffer<int>(device, 0).download(), IsEmpty());
    }
    EXPECT_THAT([]() { GPU::DeviceBuffer<int>(nullptr, 1); },
                ThrowsMessage<std::invalid_argument>(HasSubstr("needs a device")));
}

TEST_F(GPUGTest, testOperationsCheckArguments) {
    const auto device = GPU::Device::open(GPUBackend::CPU);
    auto x = GPU::DeviceBuffer<double>(device, std::vector<double>{1., 2.});
    auto y = GPU::DeviceBuffer<double>(device, std::vector<double>{1.});
    EXPECT_THAT([&]() { GPU::axpy(1., x, y); },
                ThrowsMessage<std::invalid_argument>(
                    HasSubstr("axpy: expected a buffer of 2 elements, got 1")));

    GPU::DeviceBuffer<double> nowhere;
    EXPECT_THAT([&]() { GPU::fill(nowhere, 1.); },
                ThrowsMessage<std::invalid_argument>(HasSubstr("fill: a buffer is on no device")));

    const auto rowBegins = GPU::DeviceBuffer<uint64_t>(device, {0, 0, 0});
    const GPU::DeviceCsr<double> zero{2, rowBegins.span(), {}, {}};
    EXPECT_THAT([&]() { GPU::spmv(zero, x, x); },
                ThrowsMessage<std::invalid_argument>(HasSubstr("must be different buffers")));
}

TEST_F(GPUGTest, testGraphNeedsDevice) {
    EXPECT_THAT([]() { GPU::GPUGraph<double>(Graph(1), nullptr); },
                ThrowsMessage<std::invalid_argument>(HasSubstr("needs a device")));
}

TEST_F(GPUGTest, testBfsMatchesSequentialBfs) {
    // Random graphs with many nodes per level, so that the frontiers span many blocks.
    constexpr count n = 20'000;
    std::mt19937_64 random(42);
    std::uniform_int_distribution<node> randomNode(0, n - 1);
    for (const bool directed : {false, true}) {
        SCOPED_TRACE(directed ? "directed" : "undirected");
        Graph G(n, false, directed);
        for (count edge = 0; edge < 3 * n; ++edge) {
            G.addEdge(randomNode(random), randomNode(random));
        }
        for (const auto &device : devices()) {
            SCOPED_TRACE(device->name());
            const GPU::GPUGraph<float> graph(G, device, GPU::GPUGraphEdges::OUT);
            for (const node source : {node{0}, node{1234}, node{n - 1}}) {
                std::vector<uint32_t> expected(n, GPU::unreachable);
                count expectedReached = 0;
                count expectedDepth = 0;
                Traversal::BFSfrom(G, source, [&](node u, count distance) -> void {
                    expected[u] = static_cast<uint32_t>(distance);
                    ++expectedReached;
                    expectedDepth = std::max(expectedDepth, distance);
                });
                const auto [distances, result] = bfs(graph, source);
                EXPECT_EQ(distances, expected);
                EXPECT_EQ(result.reached, expectedReached);
                EXPECT_EQ(result.depth, expectedDepth);
            }
        }
    }
}

TEST_F(GPUGTest, testBfsCheckArguments) {
    const auto device = GPU::Device::open(GPUBackend::CPU);
    const GPU::GPUGraph<double> graph(Graph(3), device);
    GPU::DeviceBuffer<uint32_t> distances(device, 3);
    EXPECT_THAT([&]() { GPU::bfs(graph.outEdges(), 3, distances); },
                ThrowsMessage<std::invalid_argument>(
                    HasSubstr("bfs: the source 3 is not a row of the matrix, which has 3 rows")));
    GPU::DeviceBuffer<uint32_t> tooShort(device, 2);
    EXPECT_THAT([&]() { GPU::bfs(graph.outEdges(), 0, tooShort); },
                ThrowsMessage<std::invalid_argument>(
                    HasSubstr("bfs: expected a buffer of 3 elements, got 2")));
}

TEST_F(GPUGTest, testGraphEdges) {
    const auto device = GPU::Device::open(GPUBackend::CPU);
    const auto G = weightedDirectedGraph();

    const GPU::GPUGraph<double> in(G, device);
    EXPECT_TRUE(in.hasInEdges());
    EXPECT_FALSE(in.hasOutEdges());
    EXPECT_THAT([&]() { in.outEdges(); },
                ThrowsMessage<std::runtime_error>(HasSubstr("GPUGraph::outEdges: the graph was "
                                                            "copied without these edges")));

    const GPU::GPUGraph<double> out(G, device, GPU::GPUGraphEdges::OUT);
    EXPECT_FALSE(out.hasInEdges());
    EXPECT_THAT([&]() { out.inEdges(); },
                ThrowsMessage<std::runtime_error>(HasSubstr("GPUGraph::inEdges")));
    // Out-edges: 0 -> 1, 2; 2 -> 1; 3 -> 0.
    EXPECT_THAT(download(*device, out.outEdges().rowBegins), ElementsAre(0, 2, 2, 3, 4));
    EXPECT_THAT(download(*device, out.outEdges().columns), ElementsAre(1, 2, 1, 0));
    EXPECT_THAT(download(*device, out.outEdges().values), ElementsAre(2, 3, 4, 5));
    EXPECT_EQ(out.numberOfEntries(), 4);

    const GPU::GPUGraph<double> both(G, device, GPU::GPUGraphEdges::IN_AND_OUT);
    EXPECT_THAT(download(*device, both.inEdges().columns), ElementsAre(3, 0, 2, 0));
    EXPECT_THAT(download(*device, both.outEdges().columns), ElementsAre(1, 2, 1, 0));
    EXPECT_EQ(GPU::GPUGraph<double>::bytesNeeded(G, GPU::GPUGraphEdges::IN_AND_OUT),
              2 * GPU::GPUGraph<double>::bytesNeeded(G) - 4 * sizeof(double));

    // An undirected graph has both, whatever the constructor asks for.
    const GPU::GPUGraph<double> undirected(Graph(2), device, GPU::GPUGraphEdges::OUT);
    EXPECT_TRUE(undirected.hasInEdges());
    EXPECT_TRUE(undirected.hasOutEdges());
}

} // namespace NetworKit
