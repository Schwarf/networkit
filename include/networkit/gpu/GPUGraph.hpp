// networkit-format
#ifndef NETWORKIT_GPU_GPU_GRAPH_HPP_
#define NETWORKIT_GPU_GPU_GRAPH_HPP_

#include <concepts>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <networkit/Globals.hpp>
#include <networkit/gpu/Device.hpp>
#include <networkit/gpu/DeviceBuffer.hpp>

namespace NetworKit::GPU {

/**
 * @ingroup gpu
 * A graph that GPUGraph can copy: an AdjListGraph of any node and edge weight type, such as Graph.
 */
template <class GraphT>
concept GPUGraphInput = requires(const GraphT &G, typename GraphT::NodeT u) {
    typename GraphT::EdgeWeightT;
    { G.isDirected() } -> std::convertible_to<bool>;
    { G.isWeighted() } -> std::convertible_to<bool>;
    { G.numberOfNodes() } -> std::convertible_to<count>;
    { G.numberOfEdges() } -> std::convertible_to<count>;
    { G.upperNodeIdBound() } -> std::convertible_to<count>;
    { G.degreeIn(u) } -> std::convertible_to<count>;
    { G.degreeOut(u) } -> std::convertible_to<count>;
    { G.weightedDegree(u) } -> std::convertible_to<double>;
    G.forNodes([](typename GraphT::NodeT) -> void {});
    G.forInEdgesOf(u,
                   [](typename GraphT::NodeT, typename GraphT::NodeT,
                      typename GraphT::EdgeWeightT) -> void {});
    G.forEdgesOf(u,
                 [](typename GraphT::NodeT, typename GraphT::NodeT,
                    typename GraphT::EdgeWeightT) -> void {});
};

/**
 * @ingroup gpu
 * The edges that a GPUGraph of a directed graph holds. A GPUGraph of an undirected graph holds
 * one CSR, which serves as in-edges and out-edges.
 */
enum class GPUGraphEdges {
    IN,        ///< The in-edges, as PageRank and other pull algorithms need.
    OUT,       ///< The out-edges, as BFS and other push algorithms need.
    IN_AND_OUT ///< Both, in twice the memory.
};

namespace GPUGraphDetails {

// Throws if device is nullptr, or if it lacks double support and needsDouble is set.
std::shared_ptr<Device> checkedDevice(std::shared_ptr<Device> device, bool needsDouble);

// Throws if the device cannot number numberOfNodes nodes with 32 bits.
void checkNumberOfNodes(count numberOfNodes);

// Throws std::runtime_error: the GPUGraph was built without the edges that method returns.
[[noreturn]] void throwMissingEdges(const char *method);

} // namespace GPUGraphDetails

/**
 * @ingroup gpu
 * A copy of a graph in the memory of a device, converted once and shared by the GPU algorithms
 * that run on it. The device numbers the nodes 0 to numberOfNodes() - 1 in the order of their ids,
 * so that removed nodes take no space; nodes() and indexOf() translate between the two.
 *
 * It holds the edges in CSR format: in inEdges(), row i lists the nodes with an edge to node i; in
 * outEdges(), row i lists the nodes that node i has an edge to. In an undirected graph, both are
 * the neighbors and share their memory; a directed graph holds the directions that the
 * constructor asks for. It also holds the weighted out-degree of each node, and the edge weights
 * if the graph is weighted.
 *
 * The copy does not follow later changes of the graph. The edge weights are converted to
 * @a Scalar, so integral weights above 2^24 (float) or 2^53 (double) lose precision.
 *
 * @tparam Scalar The type of the weights on the device: float, or double if the device supports
 * it.
 */
template <class Scalar>
class GPUGraph final {
    static_assert(std::is_same_v<Scalar, float> || std::is_same_v<Scalar, double>,
                  "GPUGraph holds float or double weights");

public:
    /**
     * Copies @a G to @a device.
     *
     * @tparam GraphT The type of the graph, such as Graph or AdjListGraph<uint32_t, float>.
     * @param[in] G The graph.
     * @param[in] device The device.
     * @param[in] edges The edges to copy if @a G is directed; ignored if it is undirected.
     * @throws std::invalid_argument if @a device is nullptr, if @a Scalar is double and the device
     * does not support it, or if @a G has 2^32 nodes or more.
     * @throws std::runtime_error if the device has not enough memory.
     */
    template <GPUGraphInput GraphT>
    GPUGraph(const GraphT &G, std::shared_ptr<Device> device,
             GPUGraphEdges edges = GPUGraphEdges::IN);

    /**
     * Returns how many bytes a copy of @a G takes on a device.
     *
     * @param[in] G The graph.
     * @param[in] edges The edges to copy if @a G is directed, as for the constructor.
     * @return The number of bytes.
     */
    template <GPUGraphInput GraphT>
    static count bytesNeeded(const GraphT &G, GPUGraphEdges edges = GPUGraphEdges::IN) {
        const count n = G.numberOfNodes();
        const count entries = G.isDirected() ? G.numberOfEdges() : 2 * G.numberOfEdges();
        const count csrs = G.isDirected() && edges == GPUGraphEdges::IN_AND_OUT ? 2 : 1;
        // An upper bound: an undirected self-loop takes one entry, not two.
        return n * sizeof(Scalar)
               + csrs
                     * ((n + 1) * sizeof(uint64_t)
                        + entries * (sizeof(uint32_t) + (G.isWeighted() ? sizeof(Scalar) : 0)));
    }

    /**
     * Returns the number of nodes.
     */
    count numberOfNodes() const noexcept { return nodeIds.size(); }

    /**
     * Returns the number of entries of a CSR, which is twice the number of edges in an undirected
     * graph without self-loops.
     */
    count numberOfEntries() const noexcept { return entries; }

    /**
     * Returns whether the graph is directed.
     */
    bool isDirected() const noexcept { return directed; }

    /**
     * Returns whether the graph is weighted.
     */
    bool isWeighted() const noexcept { return weighted; }

    /**
     * Returns whether inEdges() is available: always for an undirected graph.
     */
    bool hasInEdges() const noexcept { return !directed || copiedEdges != GPUGraphEdges::OUT; }

    /**
     * Returns whether outEdges() is available: always for an undirected graph.
     */
    bool hasOutEdges() const noexcept { return !directed || copiedEdges != GPUGraphEdges::IN; }

    /**
     * Returns the device that holds the graph.
     */
    const std::shared_ptr<Device> &device() const noexcept { return owner; }

    /**
     * Returns the in-edges as a matrix for spmv: the entry (i, j) is the weight of the edge from
     * node j to node i, 1 in an unweighted graph.
     *
     * @throws std::runtime_error if the graph is directed and was copied without in-edges.
     */
    DeviceCsr<Scalar> inEdges() const {
        if (!hasInEdges()) {
            GPUGraphDetails::throwMissingEdges("inEdges");
        }
        return view(inCsr);
    }

    /**
     * Returns the out-edges, such as for bfs: the entry (i, j) is the weight of the edge from node
     * i to node j, 1 in an unweighted graph.
     *
     * @throws std::runtime_error if the graph is directed and was copied without out-edges.
     */
    DeviceCsr<Scalar> outEdges() const {
        if (!hasOutEdges()) {
            GPUGraphDetails::throwMissingEdges("outEdges");
        }
        return view(directed ? outCsr : inCsr);
    }

    /**
     * Returns the weighted out-degree of each node.
     */
    const DeviceBuffer<Scalar> &weightedOutDegrees() const noexcept { return outDegreeBuffer; }

    /**
     * Returns the node id of each node on the device.
     */
    const std::vector<node> &nodes() const noexcept { return nodeIds; }

    /**
     * Returns the number of node @a u on the device.
     *
     * @param[in] u A node of the graph.
     * @return The number of @a u on the device.
     * @throws std::invalid_argument if @a u is not a node of the graph.
     */
    index indexOf(node u) const {
        if (u >= indices.size() || indices[u] == none) {
            throw std::invalid_argument("GPUGraph::indexOf: " + std::to_string(u)
                                        + " is not a node of the graph");
        }
        return indices[u];
    }

    /**
     * Copies a value per node from the device to the host, indexed by node id.
     *
     * @param[in] values One value per node on the device.
     * @return The values, upperNodeIdBound() of the graph many, 0 for the removed nodes.
     * @throws std::invalid_argument if @a values does not have one value per node.
     */
    std::vector<double> toNodeValues(const DeviceBuffer<Scalar> &values) const;

private:
    // The edges of one direction.
    struct Csr {
        DeviceBuffer<uint64_t> rowBegins;
        DeviceBuffer<uint32_t> columns;
        DeviceBuffer<Scalar> weights;
    };

    DeviceCsr<Scalar> view(const Csr &csr) const {
        return {numberOfNodes(), csr.rowBegins.span(), csr.columns.span(), csr.weights.span()};
    }

    // Copies the in-edges, or the out-edges if out is set, of G to the device.
    template <class GraphT>
    Csr copyEdges(const GraphT &G, bool out) const;

    std::shared_ptr<Device> owner;
    bool directed;
    bool weighted;
    GPUGraphEdges copiedEdges;
    count entries = 0;
    std::vector<node> nodeIds;
    std::vector<index> indices;
    // In an undirected graph, inCsr holds the neighbors and outCsr is empty.
    Csr inCsr;
    Csr outCsr;
    DeviceBuffer<Scalar> outDegreeBuffer;
};

template <class Scalar>
template <GPUGraphInput GraphT>
GPUGraph<Scalar>::GPUGraph(const GraphT &G, std::shared_ptr<Device> device, GPUGraphEdges edges)
    : owner(GPUGraphDetails::checkedDevice(std::move(device), std::is_same_v<Scalar, double>)),
      directed(G.isDirected()), weighted(G.isWeighted()), copiedEdges(edges) {
    using NodeT = typename GraphT::NodeT;
    GPUGraphDetails::checkNumberOfNodes(G.numberOfNodes());

    // Numbers the nodes in the order of their ids.
    nodeIds.reserve(G.numberOfNodes());
    indices.assign(static_cast<count>(G.upperNodeIdBound()), none);
    G.forNodes([&](NodeT u) -> void {
        indices[static_cast<node>(u)] = nodeIds.size();
        nodeIds.push_back(static_cast<node>(u));
    });

    std::vector<Scalar> outDegrees(nodeIds.size());
#pragma omp parallel for
    for (omp_index i = 0; i < static_cast<omp_index>(nodeIds.size()); ++i) {
        outDegrees[i] = static_cast<Scalar>(G.weightedDegree(static_cast<NodeT>(nodeIds[i])));
    }
    outDegreeBuffer = DeviceBuffer<Scalar>(owner, outDegrees);

    if (hasInEdges()) {
        inCsr = copyEdges(G, false);
    }
    if (directed && hasOutEdges()) {
        outCsr = copyEdges(G, true);
    }
    entries = hasInEdges() ? inCsr.columns.size() : outCsr.columns.size();
}

template <class Scalar>
template <class GraphT>
typename GPUGraph<Scalar>::Csr GPUGraph<Scalar>::copyEdges(const GraphT &G, bool out) const {
    using NodeT = typename GraphT::NodeT;
    using EdgeWeightT = typename GraphT::EdgeWeightT;
    const count n = nodeIds.size();

    std::vector<uint64_t> rowBegins(n + 1, 0);
    for (index i = 0; i < n; ++i) {
        const auto u = static_cast<NodeT>(nodeIds[i]);
        rowBegins[i + 1] = rowBegins[i] + (out ? G.degreeOut(u) : G.degreeIn(u));
    }

    std::vector<uint32_t> columns(rowBegins[n]);
    std::vector<Scalar> weights(weighted ? rowBegins[n] : 0);
#pragma omp parallel for schedule(guided)
    for (omp_index i = 0; i < static_cast<omp_index>(n); ++i) {
        auto entry = rowBegins[i];
        const auto add = [&](NodeT, NodeT v, EdgeWeightT weight) -> void {
            columns[entry] = static_cast<uint32_t>(indices[static_cast<node>(v)]);
            if (!weights.empty()) {
                weights[entry] = static_cast<Scalar>(weight);
            }
            ++entry;
        };
        const auto u = static_cast<NodeT>(nodeIds[i]);
        if (out) {
            G.forEdgesOf(u, add);
        } else {
            G.forInEdgesOf(u, add);
        }
    }

    return {DeviceBuffer<uint64_t>(owner, rowBegins), DeviceBuffer<uint32_t>(owner, columns),
            DeviceBuffer<Scalar>(owner, weights)};
}

extern template class GPUGraph<float>;
extern template class GPUGraph<double>;

} // namespace NetworKit::GPU

#endif // NETWORKIT_GPU_GPU_GRAPH_HPP_
