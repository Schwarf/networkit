/*  ShortestSuccessivePath.hpp
 *
 *	Created on: 05.08.2025
 *  Authors: Andreas Scharf (andreas.b.scharf@gmail.com)
 *
 */
#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <networkit/auxiliary/Random.hpp>
#include <networkit/flow/SuccessiveShortestPath.hpp>
#include <networkit/graph/Graph.hpp>

namespace NetworKit {

using ::testing::Each;
using ::testing::Ge;

class SuccessiveShortestPathGTest : public ::testing::Test {
protected:
    const std::string capacityName = "capacity";
    const std::string supplyName = "supply";

    // Reduced costs of all arcs of the residual network of solver that have residual capacity.
    static std::vector<double> residualReducedCosts(const SuccessiveShortestPathMinCostFlow &solver,
                                                    const std::vector<double> &potentials) {
        std::vector<double> reducedCosts;
        for (node u = 0; u + 1 < solver.arcBegin.size(); ++u) {
            for (index a = solver.arcBegin[u]; a < solver.arcBegin[u + 1]; ++a) {
                if (solver.residualCapacity[a] > 0.0) {
                    reducedCosts.push_back(solver.arcCost[a] + potentials[u]
                                           - potentials[solver.arcHead[a]]);
                }
            }
        }
        return reducedCosts;
    }

    void checkPotentialUpdate(SuccessiveShortestPathMinCostFlow &solver) {
        solver.initializeResidualNetwork();
        auto potentials = solver.computeNodePotentials();
        // No node has a demand, so Dijkstra settles every reachable node.
        ASSERT_EQ(solver.dijkstraToNearestDemand(0, potentials), none);
        const auto &distances = solver.distances;
        ASSERT_TRUE(std::isinf(distances[1]));
        ASSERT_GT(distances[3], distances[2]);

        EXPECT_THAT(residualReducedCosts(solver, potentials), Each(Ge(0.0)));
        solver.updateNodePotentials(potentials, 2);
        EXPECT_THAT(residualReducedCosts(solver, potentials), Each(Ge(0.0)));
        // Augment along the shortest path: its new reverse residual arc must
        // also have a non-negative reduced cost.
        const index arc = solver.parentArc[2];
        ASSERT_EQ(solver.arcHead[solver.reverseArc[arc]], node{0});
        solver.residualCapacity[arc] -= 1.0;
        solver.residualCapacity[solver.reverseArc[arc]] += 1.0;
        EXPECT_THAT(residualReducedCosts(solver, potentials), Each(Ge(0.0)));
    }

    template <typename CapacityAttr>
    static void addCostAndCapacity(Graph &G, CapacityAttr &capacities, node u, node v, double cost,
                                   double capacity) {
        G.addEdge(u, v, cost);
        capacities.set(G.edgeId(u, v), capacity);
    }

    // For every node: (outgoing flow − incoming flow) must equal its supply/demand.
    void checkFlowConservation(Graph &G, auto flow) {
        std::vector<double> imbalance(G.upperNodeIdBound(), 0.0);
        const auto supply = G.getNodeDoubleAttribute(supplyName);
        G.forEdges([&](node u, node v, edgeid eid) {
            const double f = flow.get(eid);
            imbalance[u] += f; // outgoing flow
            imbalance[v] -= f; // incoming flow
        });
        G.forNodes([&](node u) { EXPECT_DOUBLE_EQ(imbalance[u], supply.get(u)); });
    }

    // A feasible flow has minimum cost if and only if its residual network has no cycle of
    // negative cost. Checks both with Floyd-Warshall, so G must be small.
    void checkOptimality(Graph &G, auto flow) {
        checkFlowConservation(G, flow);
        const auto capacities = G.getEdgeDoubleAttribute(capacityName);
        const count n = G.upperNodeIdBound();
        constexpr double infinity = std::numeric_limits<double>::infinity();
        std::vector<std::vector<double>> distance(n, std::vector<double>(n, infinity));
        const auto addArc = [&](node u, node v, double cost) {
            distance[u][v] = std::min(distance[u][v], cost);
        };
        G.forEdges([&](node u, node v, edgeweight cost, edgeid eid) {
            EXPECT_GE(flow.get(eid), 0.0);
            EXPECT_LE(flow.get(eid), capacities.get(eid));
            if (flow.get(eid) < capacities.get(eid)) {
                addArc(u, v, cost);
            }
            if (flow.get(eid) > 0.0) {
                addArc(v, u, -cost);
            }
        });
        for (node k = 0; k < n; ++k) {
            for (node i = 0; i < n; ++i) {
                for (node j = 0; j < n; ++j) {
                    distance[i][j] = std::min(distance[i][j], distance[i][k] + distance[k][j]);
                }
            }
        }
        for (node u = 0; u < n; ++u) {
            EXPECT_GE(distance[u][u], -1e-9) << "negative residual cycle through node " << u;
        }
    }
};

TEST_F(SuccessiveShortestPathGTest, testConstructorThrowsForUndirected) {
    Graph G(2, /*weighted*/ true, /*directed*/ false);
    try {
        SuccessiveShortestPathMinCostFlow test(G, capacityName, supplyName);
        FAIL() << "Expected std::runtime_error for undirected graph";
    } catch (const std::runtime_error &e) {
        EXPECT_STREQ(e.what(), "SuccessiveShortestPathMinCostFlow: Graph must be directed.");
    } catch (...) {
        FAIL() << "Expected std::runtime_error";
    }
}

TEST_F(SuccessiveShortestPathGTest, testConstructorThrowsForUnweighted) {
    Graph G(2, /*weighted*/ false, /*directed*/ true);
    try {
        SuccessiveShortestPathMinCostFlow test(G, capacityName, supplyName);
        FAIL() << "Expected std::runtime_error for unweighted graph";
    } catch (const std::runtime_error &e) {
        EXPECT_STREQ(e.what(), "SuccessiveShortestPathMinCostFlow: Graph must be weighted.");
    } catch (...) {
        FAIL() << "Expected std::runtime_error";
    }
}

TEST_F(SuccessiveShortestPathGTest, testConstructorThrowsForUnindexedEdges) {
    Graph G(2, /*weighted*/ true, /*directed*/ true);
    try {
        SuccessiveShortestPathMinCostFlow test(G, capacityName, supplyName);
        FAIL() << "Expected std::runtime_error for unindexed edges.";
    } catch (const std::runtime_error &e) {
        EXPECT_STREQ(e.what(), "SuccessiveShortestPathMinCostFlow: Graph edges must be indexed.");
    } catch (...) {
        FAIL() << "Expected std::runtime_error";
    }
}

TEST_F(SuccessiveShortestPathGTest, testConstructorThrowsForMissingEdgeAttribute) {
    Graph G(2, /*weighted*/ true, /*directed*/ true);
    G.indexEdges();
    G.attachNodeDoubleAttribute(supplyName);

    try {
        SuccessiveShortestPathMinCostFlow test(G, capacityName, supplyName);
        FAIL() << "Expected std::runtime_error for missing edge attribute.";
    } catch (const std::runtime_error &e) {
        EXPECT_STREQ(e.what(), ("SuccessiveShortestPathMinCostFlow: Provided edge attribute '"
                                + capacityName + "' not found.")
                                   .c_str());
    } catch (...) {
        FAIL() << "Expected std::runtime_error";
    }
}

TEST_F(SuccessiveShortestPathGTest, testConstructorThrowsForMissingNodeAttribute) {
    Graph G(2, /*weighted*/ true, /*directed*/ true);
    G.indexEdges();
    G.attachEdgeDoubleAttribute(capacityName);

    try {
        SuccessiveShortestPathMinCostFlow test(G, capacityName, supplyName);
        FAIL() << "Expected std::runtime_error for missing node attribute.";
    } catch (const std::runtime_error &e) {
        EXPECT_STREQ(e.what(), ("SuccessiveShortestPathMinCostFlow: Provided node attribute '"
                                + supplyName + "' not found.")
                                   .c_str());
    } catch (...) {
        FAIL() << "Expected std::runtime_error";
    }
}

TEST_F(SuccessiveShortestPathGTest, testConstructorThrowsForNegativeCapacity) {
    Graph G(2, /*weighted*/ true, /*directed*/ true);
    G.indexEdges();

    auto capacities = G.attachEdgeDoubleAttribute(capacityName);
    auto supply = G.attachNodeDoubleAttribute(supplyName);

    G.addEdge(0, 1);
    auto eid = G.edgeId(0, 1);
    capacities.set(eid, -5.0);
    supply.set(0, 0.0);
    supply.set(1, 0.0);

    try {
        SuccessiveShortestPathMinCostFlow alg(G, capacityName, supplyName);
        FAIL() << "Expected std::runtime_error for negative capacity..";
    } catch (const std::runtime_error &e) {
        EXPECT_STREQ(e.what(),
                     "SuccessiveShortestPathMinCostFlow: Capacities must be non-negative.");
    } catch (...) {
        FAIL() << "Expected std::runtime_error";
    }
}

TEST_F(SuccessiveShortestPathGTest, testConstructorThrowsForUnbalancedSupplies) {
    Graph G(2, /*weighted*/ true, /*directed*/ true);
    G.indexEdges();

    auto capacities = G.attachEdgeDoubleAttribute(capacityName);
    auto supply = G.attachNodeDoubleAttribute(supplyName);

    G.addEdge(0, 1);
    const edgeid eid = G.edgeId(0, 1);
    capacities.set(eid, 5.0);
    supply.set(0, -5.0);
    supply.set(1, 4.0);

    try {
        SuccessiveShortestPathMinCostFlow alg(G, capacityName, supplyName);
        FAIL() << "Expected std::runtime_error for unbalanced supplies/demands in nodes.";
    } catch (const std::runtime_error &e) {
        EXPECT_STREQ(e.what(),
                     "SuccessiveShortestPathMinCostFlow: Sum of node supplies and demands "
                     "does not add up to zero.");
    } catch (...) {
        FAIL() << "Expected std::runtime_error";
    }
}

TEST_F(SuccessiveShortestPathGTest, testConstructorSucceedsWhenInputValid) {
    Graph G(3, /*weighted*/ true, /*directed*/ true);
    G.indexEdges();
    auto capacities = G.attachEdgeDoubleAttribute(capacityName);
    auto supply = G.attachNodeDoubleAttribute(supplyName);
    for (node u = 0; u < 3; ++u) {
        supply.set(u, 0.0);
    }

    EXPECT_NO_THROW({ SuccessiveShortestPathMinCostFlow solver(G, capacityName, supplyName); });
}

TEST_F(SuccessiveShortestPathGTest, testRunNotCallesGetTotalCost) {
    Graph G(3, /*weighted*/ true, /*directed*/ true);
    G.indexEdges();
    auto capacities = G.attachEdgeDoubleAttribute(capacityName);
    auto supply = G.attachNodeDoubleAttribute(supplyName);
    for (node u = 0; u < 3; ++u) {
        supply.set(u, 0.0);
    }
    SuccessiveShortestPathMinCostFlow solver(G, capacityName, supplyName);
    try {
        solver.getTotalCost();
        FAIL() << "Expected std::runtime_error";
    } catch (const std::runtime_error &e) {
        EXPECT_STREQ(e.what(), "Error, run must be called first");
    } catch (...) {
        FAIL() << "Expected std::runtime_error but got a different exception.";
    }
}

TEST_F(SuccessiveShortestPathGTest, testRunNotCallesGetFlow) {
    Graph G(3, /*weighted*/ true, /*directed*/ true);
    G.indexEdges();
    auto capacities = G.attachEdgeDoubleAttribute(capacityName);
    auto supply = G.attachNodeDoubleAttribute(supplyName);
    for (node u = 0; u < 3; ++u) {
        supply.set(u, 0.0);
    }
    SuccessiveShortestPathMinCostFlow solver(G, capacityName, supplyName);
    try {
        solver.getFlow();
        FAIL() << "Expected std::runtime_error";
    } catch (const std::runtime_error &e) {
        EXPECT_STREQ(e.what(), "Error, run must be called first");
    } catch (...) {
        FAIL() << "Expected std::runtime_error but got a different exception.";
    }
}

TEST_F(SuccessiveShortestPathGTest, testZeroNodesGraph) {
    Graph G(0, /*weighted*/ true, /*directed*/ true);
    G.indexEdges();
    auto capacities = G.attachEdgeDoubleAttribute(capacityName);
    auto supply = G.attachNodeDoubleAttribute(supplyName);

    SuccessiveShortestPathMinCostFlow solver(G, capacityName, supplyName);
    solver.run();
    EXPECT_DOUBLE_EQ(solver.getTotalCost(), 0.0);
    const auto flow = solver.getFlow();
    EXPECT_THAT(flow, ::testing::SizeIs(0));
}

TEST_F(SuccessiveShortestPathGTest, testRunThrowsOnNegativeCostCycle) {
    Graph G(3, /*weighted=*/true, /*directed=*/true);
    G.indexEdges();

    auto capacities = G.attachEdgeDoubleAttribute(capacityName);
    auto supply = G.attachNodeDoubleAttribute(supplyName);

    for (node u = 0; u < 3; ++u) {
        supply.set(u, 0.0);
    }

    addCostAndCapacity(G, capacities, 0, 1, /*cost*/ 1.0, /*capacity*/ 3.0);
    addCostAndCapacity(G, capacities, 1, 2, /*cost*/ 1.0, /*capacity*/ 3.0);
    addCostAndCapacity(G, capacities, 2, 0, /*cost*/ -5.0, /*capacity*/ 3.0);

    SuccessiveShortestPathMinCostFlow solver(G, capacityName, supplyName);

    try {
        solver.run();
        FAIL() << "Expected std::runtime_error due to negative-cost cycle";
    } catch (const std::runtime_error &e) {
        EXPECT_STREQ(e.what(),
                     "SuccessiveShortestPathMinCostFlow: negative-cost cycle in residual graph");
    } catch (...) {
        FAIL() << "Expected std::runtime_error but got a different exception.";
    }
}

TEST_F(SuccessiveShortestPathGTest, testRunThrowsWhenSuppliesDemandsCanNotBeSatisfied) {
    Graph G(3, /*weighted=*/true, /*directed=*/true);
    G.indexEdges();

    auto capacities = G.attachEdgeDoubleAttribute(capacityName);
    auto supply = G.attachNodeDoubleAttribute(supplyName);

    supply.set(0, 10.0);
    supply.set(1, -5.0);
    supply.set(2, -5.0);

    addCostAndCapacity(G, capacities, 0, 1, /*cost*/ 1.0, /*capacity*/ 3.0);
    addCostAndCapacity(G, capacities, 1, 2, /*cost*/ 1.0, /*capacity*/ 3.0);
    addCostAndCapacity(G, capacities, 2, 0, /*cost*/ 2.0, /*capacity*/ 3.0);

    SuccessiveShortestPathMinCostFlow solver(G, capacityName, supplyName);

    try {
        solver.run();
        FAIL() << "Expected std::runtime_error because supplies/demands can not be satisfied by "
                  "network.";
    } catch (const std::runtime_error &e) {
        EXPECT_STREQ(e.what(),
                     "SuccessiveShortestPathMinCostFlow: unable to satisfy all supplies/demands");
    } catch (...) {
        FAIL() << "Expected std::runtime_error but got a different exception.";
    }
}

TEST_F(SuccessiveShortestPathGTest, testSimple5NodeGraph) {
    Graph G(5, /*weighted=*/true, /*directed=*/true);
    G.indexEdges();

    auto capacities = G.attachEdgeDoubleAttribute(capacityName);

    auto supply = G.attachNodeDoubleAttribute(supplyName);
    for (node u = 0; u < 5; ++u) {
        supply.set(u, 0.0);
    }
    supply.set(0, +5.0);
    supply.set(4, -5.0);

    addCostAndCapacity(G, capacities, 0, 1, /*cost*/ 1.0, /*capacity*/ 3.0);
    addCostAndCapacity(G, capacities, 1, 4, /*cost*/ 1.0, /*capacity*/ 3.0);
    addCostAndCapacity(G, capacities, 0, 2, /*cost*/ 2.0, /*capacity*/ 3.0);
    addCostAndCapacity(G, capacities, 2, 4, /*cost*/ 1.0, /*capacity*/ 3.0);

    SuccessiveShortestPathMinCostFlow solver(G, capacityName, supplyName);
    solver.run();

    EXPECT_DOUBLE_EQ(solver.getTotalCost(), 12.0);

    const auto flow = solver.getFlow();
    EXPECT_DOUBLE_EQ(flow.get(G.edgeId(0, 1)), 3.0);
    EXPECT_DOUBLE_EQ(flow.get(G.edgeId(1, 4)), 3.0);
    EXPECT_DOUBLE_EQ(flow.get(G.edgeId(0, 2)), 2.0);
    EXPECT_DOUBLE_EQ(flow.get(G.edgeId(2, 4)), 2.0);

    checkFlowConservation(G, flow);
}

TEST_F(SuccessiveShortestPathGTest, testComplexMultiSourceNegativeCost) {
    Graph G(6, /*weighted=*/true, /*directed=*/true);
    G.indexEdges();

    auto capacities = G.attachEdgeDoubleAttribute(capacityName);
    auto supply = G.attachNodeDoubleAttribute(supplyName);

    for (node u = 0; u < 6; ++u) {
        supply.set(u, 0.0);
    }
    supply.set(0, 4.0);
    supply.set(1, 3.0);
    supply.set(5, -7.0);

    addCostAndCapacity(G, capacities, 0, 2, /*cost*/ 2.0, /*capacity*/ 4.0);
    addCostAndCapacity(G, capacities, 2, 5, /*cost*/ 1.0, /*capacity*/ 4.0);
    addCostAndCapacity(G, capacities, 0, 3, /*cost*/ 1.0, /*capacity*/ 2.0);
    addCostAndCapacity(G, capacities, 3, 5, /*cost*/ 3.0, /*capacity*/ 2.0);
    addCostAndCapacity(G, capacities, 1, 3, /*cost*/ -1.0, /*capacity*/ 3.0);
    addCostAndCapacity(G, capacities, 3, 4, /*cost*/ 1.0, /*capacity*/ 3.0);
    addCostAndCapacity(G, capacities, 4, 5, /*cost*/ 2.0, /*capacity*/ 3.0);
    addCostAndCapacity(G, capacities, 1, 2, /*cost*/ 3.0, /*capacity*/ 3.0);

    SuccessiveShortestPathMinCostFlow solver(G, capacityName, supplyName);
    solver.run();

    EXPECT_DOUBLE_EQ(solver.getTotalCost(), 18.0);

    const auto flow = solver.getFlow();
    std::vector<double> expected(G.upperEdgeIdBound(), 0.0);
    expected[G.edgeId(0, 2)] = 4.0;
    expected[G.edgeId(2, 5)] = 4.0;

    expected[G.edgeId(1, 3)] = 3.0;
    expected[G.edgeId(3, 5)] = 2.0;
    expected[G.edgeId(3, 4)] = 1.0;
    expected[G.edgeId(4, 5)] = 1.0;

    G.forEdges([&](node, node, edgeid eid) { EXPECT_DOUBLE_EQ(flow.get(eid), expected[eid]); });

    checkFlowConservation(G, flow);
}

TEST_F(SuccessiveShortestPathGTest, testZeroCosts) {
    Graph G(6, /*weighted=*/true, /*directed=*/true);
    G.indexEdges();

    auto capacities = G.attachEdgeDoubleAttribute(capacityName);
    auto supply = G.attachNodeDoubleAttribute(supplyName);

    supply.set(0, 4.0);
    supply.set(1, -2.0);
    supply.set(2, -2.0);
    supply.set(3, -4.0);
    supply.set(4, +2.0);
    supply.set(5, +2.0);

    addCostAndCapacity(G, capacities, 0, 1, /*cost*/ 0.0, /*capacity*/ 4.0);
    addCostAndCapacity(G, capacities, 0, 2, /*cost*/ 0.0, /*capacity*/ 4.0);
    addCostAndCapacity(G, capacities, 4, 3, /*cost*/ 0.0, /*capacity*/ 4.0);
    addCostAndCapacity(G, capacities, 5, 3, /*cost*/ 0.0, /*capacity*/ 4.0);
    addCostAndCapacity(G, capacities, 0, 3, /*cost*/ 0.0, /*capacity*/ 0.0);

    SuccessiveShortestPathMinCostFlow solver(G, capacityName, supplyName);
    solver.run();

    EXPECT_DOUBLE_EQ(solver.getTotalCost(), 0.0);

    const auto flow = solver.getFlow();

    std::vector<double> expected(G.upperEdgeIdBound(), 0.0);
    expected[G.edgeId(0, 1)] = 2.0;
    expected[G.edgeId(0, 2)] = 2.0;
    expected[G.edgeId(4, 3)] = 2.0;
    expected[G.edgeId(5, 3)] = 2.0;

    G.forEdges([&](node, node, edgeid eid) { EXPECT_DOUBLE_EQ(flow.get(eid), expected[eid]); });

    checkFlowConservation(G, flow);
}

// https://lpsolve.sourceforge.net/5.5/DIMACS_mcf.htm
TEST_F(SuccessiveShortestPathGTest, testSimpleDimacsProblem) {
    Graph G(4, /*weighted=*/true, /*directed=*/true);
    G.indexEdges();

    auto capacities = G.attachEdgeDoubleAttribute(capacityName);
    auto supply = G.attachNodeDoubleAttribute(supplyName);

    supply.set(0, 4.0);
    supply.set(1, 0.0);
    supply.set(2, 0.0);
    supply.set(3, -4.0);

    addCostAndCapacity(G, capacities, 0, 2, /*cost*/ 2.0, /*capacity*/ 2.0);
    addCostAndCapacity(G, capacities, 0, 1, /*cost*/ 2.0, /*capacity*/ 4.0);
    addCostAndCapacity(G, capacities, 1, 2, /*cost*/ 1.0, /*capacity*/ 2.0);
    addCostAndCapacity(G, capacities, 1, 3, /*cost*/ 3.0, /*capacity*/ 3.0);
    addCostAndCapacity(G, capacities, 2, 3, /*cost*/ 1.0, /*capacity*/ 5.0);

    SuccessiveShortestPathMinCostFlow solver(G, capacityName, supplyName);
    solver.run();

    EXPECT_DOUBLE_EQ(solver.getTotalCost(), 14.0);

    const auto flow = solver.getFlow();

    std::vector<double> expected(G.upperEdgeIdBound(), 0.0);
    expected[G.edgeId(0, 2)] = 2.0;
    expected[G.edgeId(2, 3)] = 4.0;
    expected[G.edgeId(0, 1)] = 2.0;
    expected[G.edgeId(1, 2)] = 2.0;

    G.forEdges([&](node, node, edgeid eid) { EXPECT_DOUBLE_EQ(flow.get(eid), expected[eid]); });

    checkFlowConservation(G, flow);
}

TEST_F(SuccessiveShortestPathGTest, testSwapNeededByBackwardResiduals) {
    Graph G(6, /*weighted=*/true, /*directed=*/true);
    G.indexEdges();

    auto capacities = G.attachEdgeDoubleAttribute(capacityName);
    auto supply = G.attachNodeDoubleAttribute(supplyName);

    supply.set(0, 2.0);
    supply.set(1, 0.0);
    supply.set(2, 0.0);
    supply.set(3, 0.0);
    supply.set(4, 0.0);
    supply.set(5, -2.0);

    addCostAndCapacity(G, capacities, 0, 1, /*cost*/ 0.0, /*capacity*/ 1.0);
    addCostAndCapacity(G, capacities, 0, 2, /*cost*/ 0.0, /*capacity*/ 1.0);

    addCostAndCapacity(G, capacities, 1, 3, /*cost*/ 1.0, /*capacity*/ 1.0);
    addCostAndCapacity(G, capacities, 1, 4, /*cost*/ 100.0, /*capacity*/ 1.0);
    addCostAndCapacity(G, capacities, 2, 3, /*cost*/ 0.0, /*capacity*/ 1.0);
    addCostAndCapacity(G, capacities, 2, 4, /*cost*/ 0.0, /*capacity*/ 1.0);

    addCostAndCapacity(G, capacities, 3, 5, /*cost*/ 0.0, /*capacity*/ 1.0);
    addCostAndCapacity(G, capacities, 4, 5, /*cost*/ 0.0, /*capacity*/ 1.0);

    SuccessiveShortestPathMinCostFlow solver(G, capacityName, supplyName);
    solver.run();

    EXPECT_DOUBLE_EQ(solver.getTotalCost(), 1.0);

    const auto flow = solver.getFlow();

    std::vector<double> expected(G.upperEdgeIdBound(), 0.0);
    expected[G.edgeId(0, 1)] = 1.0;
    expected[G.edgeId(0, 2)] = 1.0;

    expected[G.edgeId(1, 3)] = 1.0;
    expected[G.edgeId(1, 4)] = 0.0;
    expected[G.edgeId(2, 3)] = 0.0;
    expected[G.edgeId(2, 4)] = 1.0;

    expected[G.edgeId(3, 5)] = 1.0;
    expected[G.edgeId(4, 5)] = 1.0;

    G.forEdges([&](node, node, edgeid eid) { EXPECT_DOUBLE_EQ(flow.get(eid), expected[eid]); });

    checkFlowConservation(G, flow);
}

TEST_F(SuccessiveShortestPathGTest, testMultipleSuppliesAndDemands) {
    Graph G(6, /*weighted=*/true, /*directed=*/true);
    G.indexEdges();

    auto capacities = G.attachEdgeDoubleAttribute(capacityName);
    auto supply = G.attachNodeDoubleAttribute(supplyName);

    supply.set(0, 2.0);
    supply.set(1, -1.0);
    supply.set(2, -1.0);
    supply.set(3, 4.0);
    supply.set(4, -3.0);
    supply.set(5, -1.0);

    addCostAndCapacity(G, capacities, 0, 1, /*cost*/ 2.0, /*capacity*/ 1.0);
    addCostAndCapacity(G, capacities, 0, 2, /*cost*/ 3.0, /*capacity*/ 2.0);

    addCostAndCapacity(G, capacities, 0, 3, /*cost*/ 0.0, /*capacity*/ 1.0);
    addCostAndCapacity(G, capacities, 1, 3, /*cost*/ 0.0, /*capacity*/ 1.0);
    addCostAndCapacity(G, capacities, 2, 5, /*cost*/ 0.0, /*capacity*/ 1.0);

    addCostAndCapacity(G, capacities, 3, 4, /*cost*/ 3.0, /*capacity*/ 10.0);
    addCostAndCapacity(G, capacities, 3, 5, /*cost*/ 1.0, /*capacity*/ 1.0);

    SuccessiveShortestPathMinCostFlow solver(G, capacityName, supplyName);
    solver.run();

    EXPECT_DOUBLE_EQ(solver.getTotalCost(), 15.0);
    const auto flow = solver.getFlow();

    std::vector<double> expected(G.upperEdgeIdBound(), 0.0);
    expected[G.edgeId(0, 1)] = 1.0;
    expected[G.edgeId(0, 2)] = 1.0;

    expected[G.edgeId(0, 3)] = 0.0;
    expected[G.edgeId(1, 3)] = 0.0;
    expected[G.edgeId(2, 5)] = 0.0;

    expected[G.edgeId(3, 4)] = 3.0;
    expected[G.edgeId(3, 5)] = 1.0;

    G.forEdges([&](node, node, edgeid eid) { EXPECT_DOUBLE_EQ(flow.get(eid), expected[eid]); });

    checkFlowConservation(G, flow);
}

TEST_F(SuccessiveShortestPathGTest, testMultipleSuppliesAndDemandsWithDetour) {
    Graph G(7, /*weighted=*/true, /*directed=*/true);
    G.indexEdges();

    auto capacities = G.attachEdgeDoubleAttribute(capacityName);
    auto supply = G.attachNodeDoubleAttribute(supplyName);

    supply.set(0, 21.0);
    supply.set(1, -1.0);
    supply.set(2, -1.0);
    supply.set(3, 21.0);
    supply.set(4, -3.0);
    supply.set(5, 0.0);
    supply.set(6, -37.0);

    addCostAndCapacity(G, capacities, 0, 3, /*cost*/ 0.0, /*capacity*/ 1.0);
    addCostAndCapacity(G, capacities, 0, 5, /*cost*/ 2.0, /*capacity*/ 10.0);
    addCostAndCapacity(G, capacities, 0, 1, /*cost*/ 2.0, /*capacity*/ 1.0);
    addCostAndCapacity(G, capacities, 0, 2, /*cost*/ 3.0, /*capacity*/ 10.0);

    addCostAndCapacity(G, capacities, 2, 5, /*cost*/ 2.0, /*capacity*/ 12.0);
    addCostAndCapacity(G, capacities, 1, 3, /*cost*/ 0.0, /*capacity*/ 1.0);

    addCostAndCapacity(G, capacities, 3, 4, /*cost*/ 3.0, /*capacity*/ 50.0);
    addCostAndCapacity(G, capacities, 3, 5, /*cost*/ 1.0, /*capacity*/ 1.0);

    addCostAndCapacity(G, capacities, 5, 6, /*cost*/ 4.0, /*capacity*/ 45.0);
    addCostAndCapacity(G, capacities, 4, 6, /*cost*/ 4.0, /*capacity*/ 20.0);

    SuccessiveShortestPathMinCostFlow solver(G, capacityName, supplyName);
    solver.run();

    EXPECT_DOUBLE_EQ(solver.getTotalCost(), 277.0);

    const auto flow = solver.getFlow();

    std::vector<double> expected(G.upperEdgeIdBound(), 0.0);
    expected[G.edgeId(0, 1)] = 1.0;
    expected[G.edgeId(0, 2)] = 9.0;
    expected[G.edgeId(0, 3)] = 1.0;
    expected[G.edgeId(0, 5)] = 10.0;

    expected[G.edgeId(1, 3)] = 0.0;
    expected[G.edgeId(2, 5)] = 8.0;

    expected[G.edgeId(3, 4)] = 21.0;
    expected[G.edgeId(3, 5)] = 1.0;

    expected[G.edgeId(4, 6)] = 18.0;
    expected[G.edgeId(5, 6)] = 19.0;

    G.forEdges([&](node, node, edgeid eid) { EXPECT_DOUBLE_EQ(flow.get(eid), expected[eid]); });
    checkFlowConservation(G, flow);
}

// generated with netgen http://archive.dimacs.rutgers.edu/pub/netflow/generators/network/netgen/
// using these inputs:
// ./netgen <<EOF > min10x20.min
// 12345
// 1
// 10 3 3 20 1 10 20 1 1 10 100 1 10
// EOF
TEST_F(SuccessiveShortestPathGTest, testDimacsGeneratedMin10x20) {
    Graph G(10, /*weighted=*/true, /*directed=*/true);
    G.indexEdges();

    auto capacities = G.attachEdgeDoubleAttribute(capacityName);
    auto supply = G.attachNodeDoubleAttribute(supplyName);

    supply.set(0, 6.0);
    supply.set(1, 1.0);
    supply.set(2, 13.0);
    supply.set(3, 0.0);
    supply.set(4, 0.0);
    supply.set(5, 0.0);
    supply.set(6, 0.0);
    supply.set(7, -2.0);
    supply.set(8, -8.0);
    supply.set(9, -10.0);

    addCostAndCapacity(G, capacities, 0, 5, /*cost*/ 7.0, /*capacity*/ 6.0);
    addCostAndCapacity(G, capacities, 0, 8, /*cost*/ 8.0, /*capacity*/ 8.0);
    addCostAndCapacity(G, capacities, 0, 2, /*cost*/ 3.0, /*capacity*/ 2.0);

    addCostAndCapacity(G, capacities, 5, 6, /*cost*/ 6.0, /*capacity*/ 6.0);
    addCostAndCapacity(G, capacities, 5, 9, /*cost*/ 9.0, /*capacity*/ 6.0);
    addCostAndCapacity(G, capacities, 5, 8, /*cost*/ 7.0, /*capacity*/ 6.0);
    addCostAndCapacity(G, capacities, 5, 2, /*cost*/ 2.0, /*capacity*/ 7.0);
    addCostAndCapacity(G, capacities, 5, 4, /*cost*/ 6.0, /*capacity*/ 10.0);

    addCostAndCapacity(G, capacities, 6, 7, /*cost*/ 4.0, /*capacity*/ 6.0);

    addCostAndCapacity(G, capacities, 1, 3, /*cost*/ 6.0, /*capacity*/ 1.0);
    addCostAndCapacity(G, capacities, 1, 4, /*cost*/ 3.0, /*capacity*/ 9.0);
    addCostAndCapacity(G, capacities, 1, 8, /*cost*/ 6.0, /*capacity*/ 5.0);

    addCostAndCapacity(G, capacities, 3, 7, /*cost*/ 2.0, /*capacity*/ 1.0);
    addCostAndCapacity(G, capacities, 3, 9, /*cost*/ 10.0, /*capacity*/ 1.0);

    addCostAndCapacity(G, capacities, 2, 4, /*cost*/ 10.0, /*capacity*/ 13.0);

    addCostAndCapacity(G, capacities, 4, 9, /*cost*/ 5.0, /*capacity*/ 13.0);
    addCostAndCapacity(G, capacities, 4, 8, /*cost*/ 1.0, /*capacity*/ 13.0);

    addCostAndCapacity(G, capacities, 7, 9, /*cost*/ 2.0, /*capacity*/ 10.0);
    addCostAndCapacity(G, capacities, 7, 5, /*cost*/ 4.0, /*capacity*/ 7.0);
    addCostAndCapacity(G, capacities, 7, 6, /*cost*/ 7.0, /*capacity*/ 3.0);

    SuccessiveShortestPathMinCostFlow solver(G, capacityName, supplyName);
    solver.run();

    EXPECT_DOUBLE_EQ(solver.getTotalCost(), 248.0);

    const auto flow = solver.getFlow();
    std::vector<double> expected(G.upperEdgeIdBound(), 0.0);

    expected[G.edgeId(0, 5)] = 1.0;
    expected[G.edgeId(0, 8)] = 5.0;
    expected[G.edgeId(1, 3)] = 1.0;
    expected[G.edgeId(3, 7)] = 1.0;
    expected[G.edgeId(5, 6)] = 1.0;
    expected[G.edgeId(6, 7)] = 1.0;
    expected[G.edgeId(2, 4)] = 13.0;
    expected[G.edgeId(4, 9)] = 10.0;
    expected[G.edgeId(4, 8)] = 3.0;

    G.forEdges([&](node, node, edgeid eid) { EXPECT_DOUBLE_EQ(flow.get(eid), expected[eid]); });
    checkFlowConservation(G, flow);
}
TEST_F(SuccessiveShortestPathGTest, testPotentialUpdatePreservesReducedCosts) {
    Graph G(4, /*weighted=*/true, /*directed=*/true);
    G.indexEdges();
    auto capacities = G.attachEdgeDoubleAttribute(capacityName);
    auto supply = G.attachNodeDoubleAttribute(supplyName);
    G.forNodes([&](node u) { supply.set(u, 0); });
    addCostAndCapacity(G, capacities, 0, 2, 5, 1);
    addCostAndCapacity(G, capacities, 0, 3, 9, 1);
    addCostAndCapacity(G, capacities, 1, 2, 0, 1);
    addCostAndCapacity(G, capacities, 1, 3, 0, 1);

    SuccessiveShortestPathMinCostFlow solver(G, capacityName, supplyName);
    checkPotentialUpdate(solver);
}

TEST_F(SuccessiveShortestPathGTest, testLayeredAlternativePaths) {
    constexpr count stages = 5;
    Graph G(3 * stages + 1, /*weighted=*/true, /*directed=*/true);
    G.indexEdges();
    auto capacities = G.attachEdgeDoubleAttribute(capacityName);
    auto supply = G.attachNodeDoubleAttribute(supplyName);
    G.forNodes([&](node u) { supply.set(u, 0.0); });
    supply.set(0, 1.0);
    supply.set(3 * stages, -1.0);

    for (count i = 0; i < stages; ++i) {
        const node u = 3 * i;
        addCostAndCapacity(G, capacities, u, u + 1, double(uint64_t{1} << (stages - i)), 1);
        addCostAndCapacity(G, capacities, u + 1, u + 3, 0, 1);
        addCostAndCapacity(G, capacities, u, u + 2, 0, 1);
        addCostAndCapacity(G, capacities, u + 2, u + 3, 0, 1);
    }

    SuccessiveShortestPathMinCostFlow solver(G, capacityName, supplyName);
    solver.run();
    EXPECT_DOUBLE_EQ(solver.getTotalCost(), 0.0);
    checkFlowConservation(G, solver.getFlow());
}

TEST_F(SuccessiveShortestPathGTest, testSwitchToUnreachableSupply) {
    Graph G(5, /*weighted=*/true, /*directed=*/true);
    G.indexEdges();
    auto capacities = G.attachEdgeDoubleAttribute(capacityName);
    auto supply = G.attachNodeDoubleAttribute(supplyName);
    supply.set(0, 1);
    supply.set(1, 1);
    supply.set(2, -1);
    supply.set(3, -1);
    supply.set(4, 0);

    // Source 0 cannot reach source 1. The second augmentation must cancel
    // 0 -> 2 and send source 0's unit to node 3 instead.
    addCostAndCapacity(G, capacities, 0, 2, 5, 1);
    addCostAndCapacity(G, capacities, 0, 4, 6, 1);
    addCostAndCapacity(G, capacities, 4, 3, 0, 1);
    addCostAndCapacity(G, capacities, 1, 2, 0, 1);
    addCostAndCapacity(G, capacities, 1, 3, 10, 1);

    SuccessiveShortestPathMinCostFlow solver(G, capacityName, supplyName);
    solver.run();
    EXPECT_DOUBLE_EQ(solver.getTotalCost(), 6.0);
    const auto flow = solver.getFlow();
    EXPECT_DOUBLE_EQ(flow.get(G.edgeId(0, 2)), 0.0);
    EXPECT_DOUBLE_EQ(flow.get(G.edgeId(1, 2)), 1.0);
    EXPECT_DOUBLE_EQ(flow.get(G.edgeId(0, 4)), 1.0);
    EXPECT_DOUBLE_EQ(flow.get(G.edgeId(4, 3)), 1.0);
    EXPECT_DOUBLE_EQ(flow.get(G.edgeId(1, 3)), 0.0);
    checkFlowConservation(G, flow);
}

TEST_F(SuccessiveShortestPathGTest, testTerminatesWithRoundedReducedCosts) {
    // With these real costs, rounding makes the reduced costs around the cycle of an arc and its
    // reverse arc slightly negative. Dijkstra must not keep relaxing such a cycle. Nodes 5 and 6
    // only pass the flow on, so the graph has no parallel edges.
    Graph G(7, /*weighted=*/true, /*directed=*/true);
    G.indexEdges();
    auto capacities = G.attachEdgeDoubleAttribute(capacityName);
    auto supply = G.attachNodeDoubleAttribute(supplyName);
    supply.set(0, 1.0);
    supply.set(1, 1.0);
    supply.set(2, 0.0);
    supply.set(3, -1.0);
    supply.set(4, -1.0);
    supply.set(5, 0.0);
    supply.set(6, 0.0);
    for (const auto &[u, v, cost] :
         std::vector<std::tuple<node, node, double>>{{0, 1, 1.0},
                                                     {0, 2, 16.611621567311175},
                                                     {0, 3, 4.817568230236569},
                                                     {0, 4, 4.6393454586267033},
                                                     {1, 2, 1.0},
                                                     {1, 4, 13.945535056148762},
                                                     {1, 5, 17.139797424378276},
                                                     {5, 2, 0.0},
                                                     {1, 3, 1.6929914307661804},
                                                     {2, 3, 1.0},
                                                     {2, 6, 12.41353999079878},
                                                     {6, 3, 0.0},
                                                     {3, 4, 1.0},
                                                     {4, 0, 1.0}}) {
        G.addEdge(u, v, cost);
    }
    G.forEdges([&](node, node, edgeid eid) { capacities.set(eid, 2.0); });

    SuccessiveShortestPathMinCostFlow solver(G, capacityName, supplyName);
    solver.run();
    EXPECT_DOUBLE_EQ(solver.getTotalCost(), 2.0 + 2.0 * 1.6929914307661804);
    checkFlowConservation(G, solver.getFlow());
}

TEST_F(SuccessiveShortestPathGTest, testGraphWithRemovedNodes) {
    Graph G(10, /*weighted=*/true, /*directed=*/true);
    G.indexEdges();
    auto capacities = G.attachEdgeDoubleAttribute(capacityName);
    auto supply = G.attachNodeDoubleAttribute(supplyName);
    for (node u = 1; u < 8; ++u) {
        G.removeNode(u);
    }
    supply.set(0, 2.0);
    supply.set(8, 0.0);
    supply.set(9, -2.0);
    addCostAndCapacity(G, capacities, 0, 9, /*cost*/ 5.0, /*capacity*/ 1.0);
    addCostAndCapacity(G, capacities, 0, 8, /*cost*/ 1.0, /*capacity*/ 2.0);
    addCostAndCapacity(G, capacities, 8, 9, /*cost*/ 1.0, /*capacity*/ 1.0);

    SuccessiveShortestPathMinCostFlow solver(G, capacityName, supplyName);
    solver.run();
    EXPECT_DOUBLE_EQ(solver.getTotalCost(), 7.0);
    const auto flow = solver.getFlow();
    EXPECT_DOUBLE_EQ(flow.get(G.edgeId(0, 9)), 1.0);
    EXPECT_DOUBLE_EQ(flow.get(G.edgeId(0, 8)), 1.0);
    EXPECT_DOUBLE_EQ(flow.get(G.edgeId(8, 9)), 1.0);
    checkFlowConservation(G, flow);
}

TEST_F(SuccessiveShortestPathGTest, testIgnoresNegativeCycleWithoutCapacity) {
    Graph G(2, /*weighted=*/true, /*directed=*/true);
    G.indexEdges();
    auto capacities = G.attachEdgeDoubleAttribute(capacityName);
    auto supply = G.attachNodeDoubleAttribute(supplyName);
    supply.set(0, 1.0);
    supply.set(1, -1.0);
    addCostAndCapacity(G, capacities, 0, 1, /*cost*/ 1.0, /*capacity*/ 1.0);
    // The cycle 0 -> 1 -> 0 has negative cost, but no flow can use this edge.
    addCostAndCapacity(G, capacities, 1, 0, /*cost*/ -5.0, /*capacity*/ 0.0);

    SuccessiveShortestPathMinCostFlow solver(G, capacityName, supplyName);
    solver.run();
    EXPECT_DOUBLE_EQ(solver.getTotalCost(), 1.0);
    const auto flow = solver.getFlow();
    EXPECT_DOUBLE_EQ(flow.get(G.edgeId(0, 1)), 1.0);
    EXPECT_DOUBLE_EQ(flow.get(G.edgeId(1, 0)), 0.0);
}

TEST_F(SuccessiveShortestPathGTest, testRandomGraphsHaveNoNegativeResidualCycle) {
    Aux::Random::setSeed(42, false);
    for (int iteration = 0; iteration < 50; ++iteration) {
        const count n = 3 + Aux::Random::index(15);
        Graph G(n, /*weighted=*/true, /*directed=*/true);
        G.indexEdges();
        auto capacities = G.attachEdgeDoubleAttribute(capacityName);
        auto supply = G.attachNodeDoubleAttribute(supplyName);
        G.forNodes([&](node u) { supply.set(u, 0.0); });

        // A cycle through all nodes with large capacity and high cost keeps every instance
        // feasible.
        for (node u = 0; u < n; ++u) {
            G.addEdge(u, (u + 1) % n, 100.0);
            capacities.set(G.upperEdgeIdBound() - 1, 1000.0);
        }
        // Random edges, also antiparallel ones. Without NDEBUG, the attributes of a second
        // parallel edge throw, so the test adds none.
        const count extraEdges = Aux::Random::index(4 * n);
        for (count i = 0; i < extraEdges; ++i) {
            const node u = Aux::Random::index(n);
            const node v = Aux::Random::index(n);
            if (u == v || G.hasEdge(u, v))
                continue;
            G.addEdge(u, v, static_cast<double>(Aux::Random::integer(20)));
            capacities.set(G.upperEdgeIdBound() - 1, static_cast<double>(Aux::Random::integer(5)));
        }
        // Moves random units of supply from one node to another.
        for (count i = 0; i < n; ++i) {
            const node u = Aux::Random::index(n);
            const node v = Aux::Random::index(n);
            const double amount = static_cast<double>(Aux::Random::integer(1, 4));
            supply.set(u, supply.get(u) + amount);
            supply.set(v, supply.get(v) - amount);
        }

        SuccessiveShortestPathMinCostFlow solver(G, capacityName, supplyName);
        solver.run();
        checkOptimality(G, solver.getFlow());
    }
}


} // namespace NetworKit
