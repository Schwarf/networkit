// networkit-format
#ifndef NETWORKIT_GPU_GPU_GRAPH_HPP_
#define NETWORKIT_GPU_GPU_GRAPH_HPP_

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <networkit/Globals.hpp>
#include <networkit/gpu/Device.hpp>
#include <networkit/gpu/DeviceBuffer.hpp>
#include <networkit/graph/Graph.hpp>

namespace NetworKit::GPU {

/**
 * @ingroup gpu
 * A copy of a graph in the memory of a device, converted once and shared by the GPU algorithms
 * that run on it. The device numbers the nodes 0 to numberOfNodes() - 1 in the order of their ids,
 * so that removed nodes take no space; nodes() and indexOf() translate between the two.
 *
 * It holds the in-edges of each node in CSR format: row i lists the nodes with an edge to node i.
 * In an undirected graph, these are the neighbors. It also holds the weighted out-degree of each
 * node, and the edge weights if the graph is weighted.
 *
 * The copy does not follow later changes of the graph.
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
     * @param[in] G The graph.
     * @param[in] device The device.
     * @throws std::invalid_argument if @a device is nullptr, if @a Scalar is double and the device
     * does not support it, or if @a G has 2^32 nodes or more.
     * @throws std::runtime_error if the device has not enough memory.
     */
    GPUGraph(const Graph &G, std::shared_ptr<Device> device);

    /**
     * Returns how many bytes a copy of @a G takes on a device.
     *
     * @param[in] G The graph.
     * @return The number of bytes.
     */
    static count bytesNeeded(const Graph &G);

    /**
     * Returns the number of nodes.
     */
    count numberOfNodes() const noexcept { return nodeIds.size(); }

    /**
     * Returns the number of in-edges, which is twice the number of edges in an undirected graph
     * without self-loops.
     */
    count numberOfEntries() const noexcept { return columnBuffer.size(); }

    /**
     * Returns whether the graph is directed.
     */
    bool isDirected() const noexcept { return directed; }

    /**
     * Returns whether the graph is weighted.
     */
    bool isWeighted() const noexcept { return weightBuffer.size() > 0; }

    /**
     * Returns the device that holds the graph.
     */
    const std::shared_ptr<Device> &device() const noexcept { return columnBuffer.owner(); }

    /**
     * Returns the in-edges as a matrix for spmv: the entry (i, j) is the weight of the edge from
     * node j to node i, 1 in an unweighted graph.
     */
    DeviceCsr<Scalar> inEdges() const {
        return {numberOfNodes(), rowBeginBuffer.span(), columnBuffer.span(), weightBuffer.span()};
    }

    /**
     * Returns the first entry of each row, and the number of entries at the end.
     */
    const DeviceBuffer<uint64_t> &rowBegins() const noexcept { return rowBeginBuffer; }

    /**
     * Returns the column of each entry.
     */
    const DeviceBuffer<uint32_t> &columns() const noexcept { return columnBuffer; }

    /**
     * Returns the weight of each entry, empty in an unweighted graph.
     */
    const DeviceBuffer<Scalar> &weights() const noexcept { return weightBuffer; }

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
    bool directed;
    std::vector<node> nodeIds;
    std::vector<index> indices;
    DeviceBuffer<uint64_t> rowBeginBuffer;
    DeviceBuffer<uint32_t> columnBuffer;
    DeviceBuffer<Scalar> weightBuffer;
    DeviceBuffer<Scalar> outDegreeBuffer;
};

extern template class GPUGraph<float>;
extern template class GPUGraph<double>;

} // namespace NetworKit::GPU

#endif // NETWORKIT_GPU_GPU_GRAPH_HPP_
