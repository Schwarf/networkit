/*  ShortestSuccessivePath.hpp
 *
 *	Created on: 05.08.2025
 *  Authors: Andreas Scharf (andreas.b.scharf@gmail.com)
 *
 */

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "tlx/container/d_ary_heap.hpp"

#include <networkit/auxiliary/NumericTools.hpp>
#include <networkit/flow/SuccessiveShortestPath.hpp>

namespace NetworKit {

SuccessiveShortestPathMinCostFlow::SuccessiveShortestPathMinCostFlow(const Graph &G,
                                                                     std::string_view capacityName,
                                                                     std::string_view supplyName)
    : graph(&G), capacityAttributeName(capacityName), supplyAttributeName(supplyName),
      totalCost(0) {

    if (!G.isDirected()) {
        throw std::runtime_error("SuccessiveShortestPathMinCostFlow: Graph must be directed.");
    }

    if (!G.isWeighted()) {
        throw std::runtime_error("SuccessiveShortestPathMinCostFlow: Graph must be weighted.");
    }

    if (!G.hasEdgeIds()) {
        throw std::runtime_error("SuccessiveShortestPathMinCostFlow: Graph edges must be indexed.");
    }

    try {
        (void)G.edgeAttributes().find(capacityAttributeName);
    } catch (const std::runtime_error &e) {
        throw std::runtime_error("SuccessiveShortestPathMinCostFlow: Provided edge attribute '"
                                 + capacityAttributeName + "' not found.");
    }

    try {
        (void)G.nodeAttributes().find(supplyAttributeName);
    } catch (const std::runtime_error &e) {
        throw std::runtime_error("SuccessiveShortestPathMinCostFlow: Provided node attribute '"
                                 + supplyAttributeName + "' not found.");
    }
    residualGraph = *graph;
    auto flow = residualGraph.attachEdgeDoubleAttribute(FLOW);
    auto capacities = residualGraph.getEdgeDoubleAttribute(capacityAttributeName);
    auto supply = residualGraph.getNodeDoubleAttribute(supplyAttributeName);
    double totalSupply = 0.0;
    residualGraph.forNodes([&](node u) {
        totalSupply += supply.get(u);
        residualGraph.forEdgesOf(u, [&](node, node, cost, edgeid eid) {
            if (capacities.get(eid) < 0.0) {
                throw std::runtime_error(
                    "SuccessiveShortestPathMinCostFlow: Capacities must be non-negative.");
            }
            flow.set(eid, 0.0);
        });
    });

    if (!Aux::NumericTools::equal(totalSupply, 0.0)) {
        throw std::runtime_error(
            "SuccessiveShortestPathMinCostFlow: Sum of node supplies and demands "
            "does not add up to zero.");
    }
}

void SuccessiveShortestPathMinCostFlow::initializeResidualNetwork() {
    const count n = residualGraph.upperNodeIdBound();

    // Count the arcs leaving each node: one per out-edge and one per in-edge (the reverse arc).
    arcBegin.assign(n + 1, 0);
    residualGraph.forEdges([&](node u, node v) {
        ++arcBegin[u + 1];
        ++arcBegin[v + 1];
    });
    std::partial_sum(arcBegin.begin(), arcBegin.end(), arcBegin.begin());

    const count numArcs = arcBegin[n];
    arcHead.resize(numArcs);
    reverseArc.resize(numArcs);
    arcCost.resize(numArcs);
    residualCapacity.resize(numArcs);
    forwardArcOfEdge.assign(residualGraph.upperEdgeIdBound(), none);

    // Antiparallel and parallel edges each get their own pair of arcs.
    std::vector<index> nextArc(arcBegin.begin(), arcBegin.end() - 1);
    residualGraph.forEdges([&](node u, node v, cost edgeCost, edgeid eid) {
        const index forward = nextArc[u]++;
        const index backward = nextArc[v]++;
        arcHead[forward] = v;
        arcHead[backward] = u;
        arcCost[forward] = edgeCost;
        arcCost[backward] = -edgeCost;
        residualCapacity[forward] = 0.0;
        residualCapacity[backward] = 0.0;
        reverseArc[forward] = backward;
        reverseArc[backward] = forward;
        forwardArcOfEdge[eid] = forward;
    });

    // Each get() of an attribute locks its storage, so the capacities and supplies are read by
    // iterating over the attributes. The constructor checked that every edge has a capacity.
    for (const auto &[eid, capacity] :
         residualGraph.getEdgeDoubleAttribute(capacityAttributeName)) {
        if (eid < forwardArcOfEdge.size() && forwardArcOfEdge[eid] != none) {
            residualCapacity[forwardArcOfEdge[eid]] = capacity;
        }
    }

    imbalance.assign(n, 0.0);
    double largestSupply = 0.0;
    for (const auto &[u, supply] : residualGraph.getNodeDoubleAttribute(supplyAttributeName)) {
        if (u < n && residualGraph.hasNode(u)) {
            imbalance[u] = supply;
            largestSupply = std::max(largestSupply, std::abs(supply));
        }
    }
    imbalanceTolerance = RELATIVE_TOLERANCE * largestSupply;

    distances.assign(n, infiniteCosts);
    parentArc.assign(n, none);
    reachedNodes.clear();
    settledNodes.clear();
}

std::vector<SuccessiveShortestPathMinCostFlow::cost>
SuccessiveShortestPathMinCostFlow::computeNodePotentials() const {
    const count n = arcBegin.size() - 1;
    // Apply Bellman-Ford from a virtual source with a zero-cost arc to every node to compute node
    // potentials (dealing with negative costs). Only arcs with positive residual capacity count.
    std::vector<cost> nodePotential(n, 0.0);
    const auto relaxAll = [&](auto &&onImprovement) {
        for (node u = 0; u < n; ++u) {
            for (index a = arcBegin[u]; a < arcBegin[u + 1]; ++a) {
                const node v = arcHead[a];
                if (residualCapacity[a] > 0.0 && nodePotential[u] + arcCost[a] < nodePotential[v]) {
                    onImprovement(v, nodePotential[u] + arcCost[a]);
                }
            }
        }
    };

    for (count i = 1; i < residualGraph.numberOfNodes(); ++i) {
        bool updated = false;
        relaxAll([&](node v, cost distance) {
            nodePotential[v] = distance;
            updated = true;
        });
        if (!updated)
            break;
    }

    bool negativeCycleDetected = false;
    relaxAll([&](node, cost) { negativeCycleDetected = true; });
    if (negativeCycleDetected) {
        throw std::runtime_error(
            "SuccessiveShortestPathMinCostFlow: negative-cost cycle in residual graph");
    }
    return nodePotential;
}

node SuccessiveShortestPathMinCostFlow::dijkstraToNearestDemand(
    node start, std::span<const cost> nodePotential) {

    // Reset only the nodes that the last run reached.
    for (const node u : reachedNodes) {
        distances[u] = infiniteCosts;
    }
    reachedNodes.clear();
    settledNodes.clear();

    tlx::d_ary_heap<NodeWithCost, 4> minHeap;
    // Smallest tentative distance of a node with demand. Dijkstra returns before it settles a node
    // with a larger distance, so such nodes are not pushed.
    cost demandBound = infiniteCosts;
    distances[start] = 0;
    reachedNodes.push_back(start);
    minHeap.push({0, start});
    do {
        const auto [distance, u] = minHeap.top();
        minHeap.pop();
        if (distance > distances[u])
            continue;

        settledNodes.push_back(u);
        if (imbalance[u] < -imbalanceTolerance) {
            return u;
        }

        for (index a = arcBegin[u]; a < arcBegin[u + 1]; ++a) {
            if (residualCapacity[a] <= 0.0)
                continue;
            const node v = arcHead[a];
            // The potentials make the reduced costs non-negative up to rounding errors. Clamping
            // them at zero keeps the distance of a settled node final.
            const cost reducedCost =
                std::max(0.0, arcCost[a] + nodePotential[u] - nodePotential[v]);
            const cost newDistance = distance + reducedCost;
            if (newDistance < distances[v] && newDistance <= demandBound) {
                if (imbalance[v] < -imbalanceTolerance) {
                    demandBound = newDistance;
                }
                if (distances[v] == infiniteCosts) {
                    reachedNodes.push_back(v);
                }
                distances[v] = newDistance;
                parentArc[v] = a;
                minHeap.push({newDistance, v});
            }
        }
    } while (!minHeap.empty());

    return none;
}

void SuccessiveShortestPathMinCostFlow::updateNodePotentials(std::span<cost> nodePotential,
                                                             node target) const {
    // Adding min(distance, distance of target) to every potential keeps the reduced costs
    // non-negative, including arcs from nodes that this supply cannot reach. Subtracting the
    // distance of target from every potential leaves all reduced costs unchanged, so only the
    // settled nodes, whose distances are at most the distance of target, need an update.
    const cost targetDistance = distances[target];
    for (const node u : settledNodes) {
        nodePotential[u] += std::min(distances[u], targetDistance) - targetDistance;
    }
}

double SuccessiveShortestPathMinCostFlow::augment(node start, node target) {
    const auto tail = [&](index a) { return arcHead[reverseArc[a]]; };

    double bottleneck = std::min(imbalance[start], -imbalance[target]);
    for (node v = target; v != start; v = tail(parentArc[v])) {
        bottleneck = std::min(bottleneck, residualCapacity[parentArc[v]]);
    }

    for (node v = target; v != start; v = tail(parentArc[v])) {
        const index a = parentArc[v];
        const index reverse = reverseArc[a];
        // The residual capacities of the two arcs of an edge add up to the capacity of the edge.
        const double capacity = residualCapacity[a] + residualCapacity[reverse];
        residualCapacity[a] -= bottleneck;
        residualCapacity[reverse] += bottleneck;
        // A remainder within the rounding error of the capacity of the edge saturates the arc.
        if (residualCapacity[a] <= RELATIVE_TOLERANCE * capacity) {
            residualCapacity[a] = 0.0;
            residualCapacity[reverse] = capacity;
        }
    }

    imbalance[start] -= bottleneck;
    imbalance[target] += bottleneck;
    for (const node u : {start, target}) {
        if (std::abs(imbalance[u]) <= imbalanceTolerance) {
            imbalance[u] = 0.0;
        }
    }
    return bottleneck;
}

void SuccessiveShortestPathMinCostFlow::writeFlows() {
    // The residual capacity of the reverse arc of an edge is the flow on the edge. The constructor
    // sets the flow of every edge to 0, and each run computes the same flow, so only edges with
    // flow need a write.
    totalCost = 0.0;
    residualGraph.forEdges([&](node, node, cost edgeCost, edgeid eid) {
        const double flow = residualCapacity[reverseArc[forwardArcOfEdge[eid]]];
        if (flow != 0.0) {
            flows.set(eid, flow);
            totalCost += flow * edgeCost;
        }
    });
}

void SuccessiveShortestPathMinCostFlow::run() {
    flows = residualGraph.getEdgeDoubleAttribute(FLOW);
    initializeResidualNetwork();
    std::vector<cost> nodePotential = computeNodePotentials();

    // Supplies only decrease, and a node with demand never gets a supply, so the nodes with supply
    // are processed in order.
    std::vector<node> supplyNodes;
    residualGraph.forNodes([&](node u) {
        if (imbalance[u] > imbalanceTolerance) {
            supplyNodes.push_back(u);
        }
    });

    for (const node start : supplyNodes) {
        while (imbalance[start] > imbalanceTolerance) {
            const node target = dijkstraToNearestDemand(start, nodePotential);
            if (target == none) {
                throw std::runtime_error(
                    "SuccessiveShortestPathMinCostFlow: unable to satisfy all supplies/demands");
            }
            // Keep reduced costs non-negative when the next supply changes.
            updateNodePotentials(nodePotential, target);
            augment(start, target);
        }
    }

    writeFlows();
    hasRun = true;
}

} // namespace NetworKit
