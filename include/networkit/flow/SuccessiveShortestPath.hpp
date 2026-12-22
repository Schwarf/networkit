/*  ShortestSuccessivePath.hpp
 *
 *	Created on: 05.08.2025
 *  Authors: Andreas Scharf (andreas.b.scharf@gmail.com)
 *
 */

#ifndef NETWORKIT_FLOW_SUCCESSIVE_SHORTEST_PATH_HPP_
#define NETWORKIT_FLOW_SUCCESSIVE_SHORTEST_PATH_HPP_

#include <compare>
#include <span>

#include <networkit/base/Algorithm.hpp>
#include <networkit/graph/Graph.hpp>

namespace NetworKit {
class SuccessiveShortestPathMinCostFlow : public Algorithm {
    using cost = edgeweight;

public:
    /**
     * @brief Constructs a min-cost flow solver using the successive shortest path algorithm.
     *
     * Initializes the solver on a given directed, weighted graph with edge capacities
     * and node supply/demand attributes.
     *
     * @param G             Underlying graph (must be directed, weighted, and have indexed edges).
     * @param capacityName  Name of the edge attribute holding non-negative capacity values.
     * @param supplyName    Name of the node attribute holding supply/demand values.
     *
     * @throws std::runtime_error if:
     *         - the graph is not directed,
     *         - the graph is not weighted,
     *         - the graph does not have indexed edges,
     *         - the specified edge attribute (capacities) does not exist,
     *         - the specified node attribute (supplies) does not exist,
     *         - any edge capacity is negative,
     *         - or the sum of all node supplies/demands is not zero.
     */
    SuccessiveShortestPathMinCostFlow(const Graph &G, std::string_view capacityName,
                                      std::string_view supplyName);

    /**
     * \brief Compute a minimum-cost feasible flow using the successive shortest path algorithm.
     *
     * \details
     * This method implements the classic Successive Shortest Path (SSP) algorithm:
     *  - Initializes node potentials using Bellman–Ford on the arcs with positive capacity
     *    to reweight edges (ensuring non-negative reduced costs).
     *  - Iteratively selects a supply node with positive imbalance.
     *  - Runs Dijkstra on the residual network (with reduced costs) until it reaches
     *    the nearest demand node.
     *  - Augments as much flow as possible along that path (bounded by supply,
     *    demand, and residual capacities).
     *  - Updates node potentials and node imbalances.
     *
     * The process continues until all supplies are pushed to demands.
     * At the end, the edge attribute \c FLOW contains the computed flow on
     * each edge, and \c getTotalCost() can be used to retrieve the total cost.
     *
     * Each augmentation takes O(m' log m') time, where m' is the number of residual arcs that
     * Dijkstra scans before it reaches the nearest demand node. Bellman-Ford takes O(n m) time
     * in the worst case. The residual network needs O(n + m) additional space, where n is
     * G.upperNodeIdBound() and m is G.numberOfEdges().
     *
     * \throws std::runtime_error if:
     *  - a negative-cost cycle of edges with positive capacity exists,
     *  - or if there exists remaining supply/demand that cannot be routed to any demand/supply.
     */
    void run() override;

    /**
     * @brief Returns the total cost of the computed minimum-cost flow.
     *
     * @return Total flow cost as a double.
     *
     * @throws std::runtime_error if called before run() has finished.
     */
    double getTotalCost() const {
        assureFinished();
        return totalCost;
    }

    /**
     * @brief Returns the flow values assigned to each edge.
     *
     * The returned attribute maps every edge to the computed flow value.
     * Flow values are always non-negative and do not exceed the specified capacity.
     *
     * @return EdgeDoubleAttribute object with flow values per edge.
     *
     * @throws std::runtime_error if called before run() has finished.
     */
    Graph::EdgeDoubleAttribute getFlow() const {
        assureFinished();
        return flows;
    }

private:
    friend class SuccessiveShortestPathGTest;

    struct NodeWithCost {
        cost distance;
        node u;

        auto operator<=>(const NodeWithCost &) const = default;
    };
    void initializeResidualNetwork();
    std::vector<cost> computeNodePotentials() const;
    // Runs Dijkstra with reduced costs from start until it settles a node with demand, and returns
    // that node, or none if no node with demand is reachable.
    node dijkstraToNearestDemand(node start, std::span<const cost> nodePotential);
    // Shifts the potentials by the distances of the last Dijkstra run, capped at the distance of
    // target. Nodes that Dijkstra did not settle keep their potential.
    void updateNodePotentials(std::span<cost> nodePotential, node target) const;
    // Pushes as much flow as possible along the shortest path from start to target and returns it.
    double augment(node start, node target);
    void writeFlows();

    const Graph *graph;
    const std::string capacityAttributeName;
    const std::string supplyAttributeName;
    // Copy of the input graph that holds the FLOW attribute returned by getFlow(). The residual
    // network itself is stored in the CSR arrays below.
    Graph residualGraph;
    static constexpr const char *FLOW = "flow";
    Graph::EdgeDoubleAttribute flows;
    cost totalCost;

    // Residual network in CSR format. Each edge (u, v) with cost c of the input graph contributes
    // the arc u -> v with cost c and its capacity, and the arc v -> u with cost -c and capacity 0;
    // arc a and reverseArc[a] are the two arcs of the same edge. The arcs leaving u are
    // arcBegin[u], ..., arcBegin[u + 1] - 1.
    std::vector<index> arcBegin;
    std::vector<node> arcHead;
    std::vector<index> reverseArc;
    std::vector<cost> arcCost;
    std::vector<double> residualCapacity;
    // The arc u -> v of each edge (u, v), by edge id.
    std::vector<index> forwardArcOfEdge;

    // Remaining supply (positive) or demand (negative) of each node.
    std::vector<double> imbalance;
    // An imbalance with an absolute value up to this tolerance counts as zero.
    double imbalanceTolerance{};

    // State of the last Dijkstra run. distances is infinite for every node not in reachedNodes.
    std::vector<cost> distances;
    std::vector<index> parentArc;
    std::vector<node> reachedNodes;
    std::vector<node> settledNodes;

    static constexpr cost infiniteCosts = std::numeric_limits<cost>::infinity();
    // An arc whose residual capacity falls to this fraction of the capacity of its edge or below
    // is saturated. An imbalance that falls to this fraction of the largest supply or below is
    // zero.
    static constexpr double RELATIVE_TOLERANCE = 1e-12;
};

} // namespace NetworKit
#endif // NETWORKIT_FLOW_SUCCESSIVE_SHORTEST_PATH_HPP_
