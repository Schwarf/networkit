# GPU support in NetworKit: design decisions (draft)

Branch `investigate/GPU_support_layers`, on top of `upstream/master` (`1fc7b9e94`).
Status: investigation. Nothing is pushed or proposed upstream yet.

## 1. Goal

A developer adds a GPU version of an algorithm with little effort: an API moves inputs and outputs
between the host and a device, and the developer picks only the kind of GPU (NVIDIA, Apple) — or
lets NetworKit pick it. The starting point is PR
[#1568](https://github.com/networkit/networkit/pull/1568) (Eugenio Angriman), a prototype of
PageRank on CUDA and Metal with one hand-written kernel per vendor.

The central findings so far:

1. Moving data is not enough. Kernels still have to exist once per vendor, so the design shares
   them as a small set of *operations* that algorithms are composed of. Katz centrality was ported
   with no new kernel, Closeness and Harmonic Closeness with none beyond BFS (2.5).
2. Converting the graph to the device costs as much as 20–25 SpMV iterations or BFS runs. An
   algorithm pays off on the GPU only if it does much more work than that on one graph.
3. Where the parallelism comes from matters more than the device. Algorithms that run many small
   searches (Closeness, Harmonic) need the searches batched on the GPU; one search at a time leaves
   the GPU idle and loses to NetworKit's CPU code, which runs one search per thread.
4. Measure against the best CPU code. Three of the existing CPU classes (EffectiveDiameter,
   HarmonicCloseness, ApproxCloseness) are slow enough that a GPU port looks good against them,
   while a straightforward parallel CPU rewrite beats the GPU port (2.6).

## 2. Commits

### 2.1 `b736cc3d7` — Add GPUPageRank, a prototype of PageRank on CUDA and Metal GPUs

Author: Eugenio Angriman. Cherry-picked from PR #1568 onto current master (18 files, +1305 / −1);
one conflict in `networkit/test/test_centrality.py`, resolved by keeping both tests.

- `GPUPageRank` with `enum class GPUBackend {AUTO, CUDA, METAL, CPU}`: picks the first backend that
  finds a GPU, or falls back to `PageRank`. Only PageRank's default parameters.
- One kernel per vendor: `CudaPageRankKernels.cu` (double) and a Metal kernel (float only, embedded
  in the library).
- Build options `NETWORKIT_WITH_CUDA`, `NETWORKIT_WITH_METAL` (off by default), Python binding, a
  benchmark, and CI jobs (the Linux runners have no GPU, so CUDA only runs the CPU fallback there).

Measured (RTX 3060 vs. 16 CPU threads, RMAT graphs with 16 edges per node, transfers included;
values are CPU time / GPU time, so > 1 means the GPU wins):

| Nodes | 2^10 | 2^12 | 2^14 | 2^16 | 2^18 | 2^20 | 2^22 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prototype | 0.15 | 0.21 | 0.26 | 0.29 | 0.53 | 1.01 | 1.54 |

The prototype breaks even only at about 2^20 nodes.

### 2.2 `083f246a1` — Add a gpu module with devices, buffers and operations, and run GPUPageRank on it

24 files, +2030 / −308. Introduces the new `gpu` module (`include/networkit/gpu/`,
`networkit/cpp/gpu/`) and ports PageRank onto it.

- **Layer 1, memory:** `GPU::Device` (abstract, one per backend, opaque memory handles),
  `DeviceBuffer<T>` (RAII, move-only, upload/download), `DeviceSpan<T>` and `DeviceCsr<Scalar>`
  (non-owning views), `GPUGraph<Scalar>` (CSR copy of a graph, converted once).
- **Layer 2, operations** (`Operations.hpp`): `fill`, `affine`, `axpy`, `multiply`, `reciprocal`,
  `spmv`, `sum`, `dot`, `squaredDistance`, for float and double. Each checks that its buffers are on
  one device and have the right sizes, then calls the device.
- **Backends:** CUDA (`CudaDevice.cpp`, kernels in `CudaKernels.cu`, built by nvcc as a separate
  static library) and the CPU through OpenMP (`HostDevice.cpp`), so that every test runs without a
  GPU. No Metal `Device` yet; `GPUPageRank` keeps the prototype's Metal kernel for Apple GPUs.
- **PageRank:** the CUDA-specific PageRank code of the prototype is deleted. The iteration is now
  five backend-independent calls: `multiply`, `spmv`, `affine`, `squaredDistance`, swap.
- **SpMV:** CSR-vector — a group of 2, 4, 8, 16 or 32 lanes per row, chosen from the average row
  length.

Measured (same setup as 2.1):

| Nodes | 2^10 | 2^12 | 2^14 | 2^16 | 2^18 | 2^20 | 2^22 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prototype | 0.15 | 0.21 | 0.26 | 0.29 | 0.53 | 1.01 | 1.54 |
| Layers | 0.61 | 1.09 | 1.91 | 1.35 | 2.13 | 4.23 | 4.42 |

Maximum relative error against `PageRank`: about 4e-14; same number of iterations.

Profile at 2^22 nodes:

| Step | Time |
|---|---:|
| Convert the graph to CSR and upload it | ~643 ms |
| One PageRank iteration, thread-per-row SpMV | ~44 ms |
| One PageRank iteration, CSR-vector SpMV | ~27 ms |
| One iteration on the CPU device (OpenMP, 16 threads) | ~95 ms |
| One iteration of NetworKit's `PageRank` (16 threads) | ~241 ms |

- Conversion and upload cost about **24 GPU iterations**. A PageRank run of a few dozen iterations
  spends roughly half its time getting the graph onto the GPU.
- The CPU device runs the same iteration about 2.5x faster than `PageRank`. This is an unverified
  lead (CSR layout instead of adjacency lists?), not yet a result.
- Why the prototype is slower than the layers was not profiled. Suspected: per-entry `double`
  values in its matrix and thread-per-row SpMV.

### 2.3 `39ce2be5f` — Improve initial design and accept templated graphs

4 files, +139 / −76.

- On master, `Graph` is `AdjListGraph<node, edgeweight>`, and other instantiations are in use
  (`AdjListGraph<uint32_t, float>`, `<int, int>`, …). `GPUGraph` took only `const Graph &`.
- The constructor and `bytesNeeded` are now templates constrained by the concept
  `GPU::GPUGraphInput`, which lists exactly the graph members the conversion uses. `DHBGraph` does
  not satisfy it and gets a clear compile error.
- The class stays templated on `Scalar` only, with explicit instantiations for float and double;
  only the conversion moved into the header.
- Integral weights are converted to `Scalar` and lose precision above 2^24 (float) or 2^53
  (double); documented.
- Typed test over `Graph`, `AdjListGraph<uint32_t, float>`, `<int, int>`, `<uint16_t, double>`.
- Readability changes in `Operations.hpp` (`commonDevice`).

### 2.4 `e76155137` — Add a frontier BFS operation for CUDA and the CPU device

9 files, +543 / −60.

- **Operation** `GPU::bfs(adjacency, source, distances)`: hop distances as `uint32_t`,
  `GPU::unreachable` for nodes not reached; returns `BfsResult {reached, depth}` at no extra cost.
- **CUDA:** level-synchronous push. One kernel launch per level, a warp per frontier node,
  `atomicCAS` to claim a node, warp-aggregated `atomicAdd` (ballot + popc) to append to the next
  frontier. The frontier buffers are kept and reused by later searches.
- **CPU device:** the same scheme with OpenMP, `std::atomic_ref` and thread-local frontiers.
- **`GPUGraph` direction:** push needs out-edges; `GPUGraph` held only in-edges. New constructor
  parameter `GPUGraphEdges {IN, OUT, IN_AND_OUT}`, default `IN`. Undirected graphs keep one CSR for
  both directions at no extra memory. The buffer accessors `rowBegins()`, `columns()`, `weights()`
  were removed in favor of the views `inEdges()` and `outEdges()`.

Measured (RTX 3060 vs. 16 CPU threads; undirected uniform random graphs with 8n edges, i.e. average
degree 16; `GPUGraph<float>`; mean of 10 searches from different sources):

| Nodes | Sequential `BFSfrom` | CPU device | CUDA | CUDA speedup | Convert + upload (CUDA) | Conversion in BFS runs |
|---|---:|---:|---:|---:|---:|---:|
| 2^18 | 34 ms | 2.6 ms | 1.9 ms | 18x | 22 ms | ~12 |
| 2^20 | 183 ms | 17.5 ms | 3.2 ms | 57x | 85 ms | ~27 |
| 2^22 | 780 ms | 104 ms | 21 ms | 37x | 399 ms | ~19 |

**Converting the graph to the device costs about 20 BFS runs (about 400 ms at 2^22).** With the
conversion counted, a single BFS on the GPU is only 1.4x (2^18: 22 + 2 ms vs. 34 ms) to 1.9x
(2^22: 399 + 21 ms vs. 780 ms) faster than the sequential BFS, against 18–57x once the graph is on
the device. The GPU pays off for algorithms that run many searches on the same graph, such as
Closeness, Harmonic, Betweenness and Diameter.

The comparison is against `Traversal::BFSfrom`, which is sequential; NetworKit's parallel
algorithms parallelize over sources instead, so the fair baseline for Closeness is a parallel CPU
Closeness, not a single BFS.

### 2.5 `8950d4440` — Add GPUKatzCentrality, GPUCloseness and GPUHarmonicCloseness

15 files, +793 / −2. Three algorithms on the layers, each tested against its CPU class on every
built backend (AUTO, CPU device, CUDA).

- **`GPUKatzCentrality`** (SpMV): the definition, parameters, edge direction and stopping criterion
  of `KatzCentrality`. The iteration is four operations: `affine(x, 1, 1)`, `spmv`,
  `affine(y, alpha, beta)`, `dot`. No copy is needed because `1 + x` is computed in place in the
  buffer that the next iteration overwrites anyway. No new kernel.
- **`GPUCloseness`** and **`GPUHarmonicCloseness`** (BFS): one `GPU::bfs` per node, for unweighted
  graphs only (they throw `std::invalid_argument` on weighted graphs). Same variants and
  normalization as `Closeness` and `HarmonicCloseness`.
- **No integer reduction needed:** `BfsResult` gained `nodesAtDistance`, the number of nodes at each
  distance. The host knows it from the frontier sizes anyway, so it is free, and the sum of the
  distances (closeness) and of their inverses (harmonic) follow from it on the host. This saves a
  kernel and a synchronization per source, and the operation planned in section 4 is not needed.
- **`Device::openWithFallback(backend, bytes)`:** the device of the backend if it finds a GPU with
  enough free memory, the CPU device otherwise. All three algorithms use it; `usedBackend()` tells
  which one ran.
- **`gpu/BfsFromEachNode.hpp`:** the loop over all sources, shared by both closeness variants; each
  algorithm only turns a `BfsResult` into a score.
- Benchmarks as disabled tests: `GPUCentralityBenchmark.DISABLED_katz` and `DISABLED_closeness` in
  `networkit/cpp/centrality/test/GPUCentralityGTest.cpp`, run with
  `--gtest_also_run_disabled_tests`; `NETWORKIT_GPU_BENCHMARK_MAX_SCALE` sets the largest scale.

**Katz** (RMAT graphs with 16 edges per node as in 2.1, median of 3 runs, transfers included;
"CPU device" is `GPUKatzCentrality` on `GPUBackend::CPU`):

| Nodes | Iterations | `KatzCentrality` | CPU device | CUDA | CPU / CUDA | Max. relative error |
|---|---:|---:|---:|---:|---:|---:|
| 2^10 | 14 | 0.3 ms | 0.5 ms | 0.5 ms | 0.65 | 2e-15 |
| 2^12 | 11 | 0.7 ms | 1.1 ms | 0.6 ms | 1.16 | 2e-15 |
| 2^14 | 10 | 2.1 ms | 3.7 ms | 1.6 ms | 1.30 | 3e-15 |
| 2^16 | 9 | 6.3 ms | 18.3 ms | 5.7 ms | 1.11 | 7e-15 |
| 2^18 | 8 | 46 ms | 84 ms | 43 ms | 1.09 | 3e-14 |
| 2^20 | 7 | 226 ms | 341 ms | 175 ms | 1.29 | 2e-13 |
| 2^22 | 7 | 1069 ms | 1748 ms | 863 ms | 1.24 | 1e-12 |

Profile at 2^22 (best of 3):

| | Convert + upload | Per iteration | Total (7 iterations) |
|---|---:|---:|---:|
| CUDA | 639 ms | 34 ms | 877 ms |
| CPU device | 1023 ms | 99 ms | 1719 ms |
| `KatzCentrality` | — | 159 ms | 1110 ms |

- Per iteration the GPU is **4.7x** faster than `KatzCentrality`, but the default
  alpha = 1 / (max. degree + 1) is tiny on RMAT graphs, so Katz converges in 7–14 iterations.
  **The conversion is 73% of the GPU time**, and the end-to-end gain shrinks to 1.1–1.3x. Katz with
  a larger alpha, or with the graph already on the device, would get close to the 4.7x.
- PageRank (2.2) gains more (4.4x at 2^22) only because it needs more iterations to amortize the
  same conversion.
- The CPU device is slower than `KatzCentrality` end to end, although its iterations are 1.6x
  faster: its "upload" copies the CSR it has just built on the host into freshly allocated host
  memory (1023 ms, more than the 639 ms of the CUDA upload). A CPU device could adopt the host
  arrays instead of copying them.

**Closeness and Harmonic Closeness** (same RMAT graphs, generalized variant, normalized, one run
each, transfers included; all nodes as sources):

| Nodes | `Closeness` | `HarmonicCloseness` | CPU device | CUDA | Closeness / CUDA | Harmonic / CUDA |
|---|---:|---:|---:|---:|---:|---:|
| 2^10 | 4.3 ms | 35 ms | 60 ms | 71 ms¹ | 0.06 | 0.50 |
| 2^12 | 47 ms | 552 ms | 380 ms | 370 ms | 0.12 | 1.49 |
| 2^14 | 0.70 s | 8.1 s | 3.3 s | 2.6 s | 0.27 | 3.16 |
| 2^16 | 11.7 s | 206 s | 38 s | 22 s | 0.53 | 9.32 |

¹ The harmonic run; the closeness run at 2^10 took 301 ms because it was the first CUDA call of the
process and includes the creation of the CUDA context (~230 ms). CPU device and CUDA times are the
same for both variants, so the table shows one value. Closeness scores match exactly (integer sums),
harmonic scores to 1e-15–6e-13.

- **The GPU loses to `Closeness`** at every measured size (0.06–0.53x). Per source, CUDA needs 69 µs
  at 2^10 and 337 µs at 2^16: one kernel launch plus one synchronization per BFS level, with
  frontiers too small to fill the GPU. `Closeness` runs one sequential BFS per thread, 16 at a
  time, without any synchronization.
- The ratio doubles with every 4x more nodes; extrapolated, CUDA breaks even around 2^18 nodes (not
  measured: `Closeness` alone would take about 3 minutes there).
- **The GPU "wins" against `HarmonicCloseness` (up to 9.3x) only because that baseline is slow:**
  it is 8–18x slower than `Closeness` for the same searches, because it allocates a BFS object and
  copies an n-element distance vector per source (O(n²) memory traffic). A CPU harmonic closeness
  written like `Closeness` would take about as long as `Closeness`, and CUDA would lose to it too.
  Speedups have to be measured against the best CPU code, not the existing class.
- **The CPU device is the wrong tool here:** it parallelizes each BFS, with an OpenMP region per
  level, and is 3–14x slower than `Closeness`, which parallelizes over sources.
- What would make the GPU win: several sources per kernel launch (multi-source BFS with a bitmask
  per node, 32–64 sources per word), so that each launch does 32–64x more work for the same
  synchronization. This is the next operation to build for all many-source algorithms.

### 2.6 `19f545474` — Add GPUApproxCloseness, GPUNeighborhoodFunction and GPUEffectiveDiameter

15 files, +712 / −21. The three algorithms that section 4 listed as "close": each needs only the
BFS operation and `nodesAtDistance`.

- **`GPUApproxCloseness`** (hybrid port): `ApproxCloseness::orderNodesByIncreasingDistance` became
  a protected virtual; the GPU class overrides only this traversal with `GPU::bfs`, downloads the
  distances and sorts the reached nodes by distance with a counting sort over `nodesAtDistance`.
  The estimator of Cohen et al. stays unchanged on the CPU. Undirected unweighted graphs only;
  directed (pruned searches with shared state) and weighted graphs run `ApproxCloseness`. The
  scores match `ApproxCloseness` exactly in the tests and benchmarks, also with epsilon = 0.1,
  although nodes at the same distance may be visited in another order.
- **`GPUNeighborhoodFunction`** and **`GPUEffectiveDiameter`**: one BFS per node through
  `bfsFromEachNode`; both results follow from `nodesAtDistance` (the number of pairs per distance;
  the smallest h at which a node reaches `ceil(ratio * n)` nodes). Same restrictions as the CPU
  classes (undirected, connected), checked with `std::invalid_argument`. Both match the CPU classes
  exactly.
- `bfsFromEachNode` moved from `centrality` to the public `gpu` module
  (`include/networkit/gpu/BfsFromEachNode.hpp`); the `distance` module now links `gpu`.
- Benchmarks: `GPUCentralityBenchmark.DISABLED_approxCloseness` and
  `GPUDistanceBenchmark.DISABLED_allSources`. The second includes a fair CPU baseline for the
  effective diameter: one sequential BFS per node, in parallel over nodes (`effectiveDiameterByBfs`
  in `GPUDistanceGTest.cpp`, tested equal to `EffectiveDiameter`).

**ApproxCloseness** (largest component of RMAT graphs, 64 samples, epsilon 0.1, median of 3,
transfers included; "CPU device" is `GPUApproxCloseness` on `GPUBackend::CPU`):

| Nodes (LCC) | `ApproxCloseness` | CPU device | CUDA | `ApproxCloseness` / CUDA | CPU device / CUDA |
|---|---:|---:|---:|---:|---:|
| 13,028 (2^14) | 93 ms | 32 ms | 29 ms | 3.2x | 1.1x |
| 47,966 (2^16) | 394 ms | 114 ms | 90 ms | 4.4x | 1.3x |
| 177,555 (2^18) | 2.43 s | 514 ms | 337 ms | 7.2x | 1.5x |
| 655,471 (2^20) | 12.2 s | 2.60 s | 1.64 s | 7.4x | 1.6x |

- `ApproxCloseness` runs its k searches one after another. Running them in parallel — which is
  what the CPU device does — already gives 2.9–4.7x; the GPU adds only 1.1–1.6x on top.
- At 2^20 the GPU spends ~26 ms per sample, while a BFS of this size takes ~3–5 ms on the device
  (2.4): most of the time is the download of the distances, the counting sort and the sequential
  estimator on the host (Amdahl; estimated, not profiled).

**NeighborhoodFunction and EffectiveDiameter** (largest component of RMAT graphs, one run each,
transfers included; "parallel BFS" is the fair CPU baseline described above):

| Nodes (LCC) | `NeighborhoodFunction` | `EffectiveDiameter` | Parallel BFS (eff. diam.) | CPU device | CUDA |
|---|---:|---:|---:|---:|---:|
| 934 (2^10) | 6.5 ms | 114 ms | 3.0 ms | 59 ms | 66 ms¹ |
| 3,533 (2^12) | 66 ms | 1.94 s | 41 ms | 373 ms | 367 ms |
| 13,028 (2^14) | 0.87 s | — (n² bits) | 0.63 s | 3.3 s | 2.4 s |
| 47,966 (2^16) | 13.3 s | — | 10.3 s | 38.8 s | 22.4 s |

¹ The effective diameter run; the neighborhood run at 2^10 took 195 ms because it was the first
CUDA call of the process (context creation). CPU device and CUDA times are about the same for both
algorithms, since both are one BFS per node.

- **NeighborhoodFunction:** `NeighborhoodFunction` already runs one BFS per thread; the GPU loses
  (0.03–0.60x), exactly as `GPUCloseness` against `Closeness` (2.5).
- **EffectiveDiameter:** the GPU is 1.7–5.3x faster than `EffectiveDiameter`, whose n×n bitsets
  take O(n²) memory and O(h·m·n) time (it cannot run past ~2^12 nodes). But the parallel BFS on the
  CPU computes the same value 39–47x faster than `EffectiveDiameter` and 2–22x faster than the GPU.
- Same pattern as 2.5: the many-source algorithms only win on the GPU against weak CPU code. With
  one search per launch they need multi-source BFS (D10) to beat a parallel CPU BFS.

## 3. Decisions

Each decision: what, why, alternatives, consequences. "Open" marks decisions to revisit.

### D1 — Three layers: memory, operations, algorithms

- **What:** algorithms use only `DeviceBuffer`, `GPUGraph` and the operations; only devices contain
  vendor code.
- **Why:** CUDA C++ and Metal Shading Language are different languages, so a kernel cannot be
  shared. Sharing *operations* (SpMV, vector arithmetic, BFS, …) means each vendor writes each
  operation once, and every algorithm composed of them runs everywhere. PageRank became five calls.
- **Alternatives:** (a) an API that only moves data, with one kernel per algorithm per vendor, as in
  the prototype: kernels multiply with algorithms × vendors. (b) A portability layer (SYCL, Kokkos,
  OpenCL): heavy dependency, weak or no Metal support.
- **Consequences:** algorithms that do not decompose into shared operations (irregular, data
  dependent) need a new operation or a specialized kernel per vendor.

### D2 — `Device` is an abstract interface with opaque handles, opened at runtime

- **What:** `Device::open(GPUBackend)`; `AUTO` tries CUDA, then Metal. Returns `nullptr` when the
  backend finds no GPU, throws `std::invalid_argument` when NetworKit is built without it.
  `DeviceSpan` holds a `void *` handle.
- **Why:** Metal buffers are objects, not pointers, so the interface cannot expose pointers. Runtime
  dispatch lets one binary (and one Python wheel) support whatever GPU is present.
- **Consequences:** a virtual call per operation (negligible next to a kernel launch).

### D3 — CRTP `DeviceImpl<Backend>` for float and double

- **What:** `Device` has float and double overloads of each operation (virtuals cannot be
  templates); `DeviceImpl` forwards both to one template `xxxImpl` in the backend.
- **Why:** each backend writes each operation once.

### D4 — A CPU device that runs the same operations

- **What:** `HostDevice`, OpenMP, host memory.
- **Why:** all tests of layers 1–3 run in CI without a GPU; reference implementation for new
  backends; possible fallback.
- **Open:** it ran a PageRank iteration ~2.5x and a Katz iteration ~1.6x faster than the CPU
  classes (2.2, 2.5). End to end it loses, because it copies the CSR from the host to the host
  (1023 ms at 2^22); adopting the arrays would remove that. It must not become the CPU fallback of
  many-source algorithms: it parallelizes inside one search, which is 3–14x slower than one search
  per thread (2.5).

### D5 — Reductions accumulate and return double

- **Why:** float accumulation over millions of elements loses digits; Metal has no double in
  kernels, so its devices will accumulate in float per thread and combine on the host (to decide).

### D6 — `DeviceBuffer` is RAII and checked

- **What:** move-only, owns a `shared_ptr<Device>`; operations check that all buffers are on one
  device and have the expected sizes, and throw `std::invalid_argument` otherwise.
- **Why:** mixing devices or sizes on a GPU is silent memory corruption; the check is cheap.
- **Consequences:** `DeviceCsr` views have no owner, so the device of a matrix is not checked.

### D7 — `GPUGraph`: a CSR snapshot, converted once

- **What:** dense renumbering of nodes (removed nodes take no space), `uint64` row offsets,
  `uint32` columns, optional weights in `Scalar`, weighted out-degrees. In-edges, out-edges or
  both for directed graphs (`GPUGraphEdges`); undirected graphs hold one CSR.
- **Why:** CSR is what GPU kernels need; `uint32` columns halve memory traffic in SpMV and BFS; the
  graph is shared by all algorithms that run on it.
- **Consequences:**
  - Fewer than 2^32 − 1 nodes.
  - The copy does not follow later changes of the graph (stale snapshot).
  - Conversion is expensive: ~400–650 ms at 2^22, i.e. ~20 BFS runs, ~24 PageRank iterations or
    ~19 Katz iterations; 73% of a GPU Katz run on RMAT graphs (2.5).
- **Open:** faster conversion (pinned memory, building the CSR on the GPU from an edge list,
  overlapping conversion and upload); whether algorithms should accept a `GPUGraph` directly so that
  several algorithms share one conversion (the `Centrality` base class requires a `Graph`).

### D8 — `GPUGraph` accepts any `AdjListGraph`

- **What:** constructor constrained by the concept `GPUGraphInput`.
- **Why:** master is moving to templated graphs; the conversion changes types anyway.

### D9 — SpMV is CSR-vector with adaptive lanes per row

- **Why:** thread-per-row leaves lanes idle and reads uncoalesced; at 2^22 the iteration went from
  44 ms to 27 ms.
- **Open:** load balancing for power-law graphs (merge-path or row splitting for very long rows).

### D10 — BFS is a level-synchronous push with a warp per frontier node

- **Why:** simple, correct for directed graphs with out-edges, no global sort, deterministic
  distances.
- **Consequences:**
  - One host synchronization per level: slow on high-diameter graphs (road networks).
  - Lanes idle for low-degree nodes.
  - The reused frontier buffers make `CudaDevice` not thread-safe (devices are documented as not
    thread-safe).
- **Measured (2.5):** one BFS at a time costs 69–337 µs per source on CUDA, mostly launch and
  synchronization; Closeness on the GPU is 2–17x slower than `Closeness` on 16 threads.
- **Open:** multi-source BFS (32–64 sources per launch, a bitmask per node) — the prerequisite for
  Closeness, Harmonic, Betweenness and Diameter on the GPU; direction-optimizing BFS (pull from
  in-edges when the frontier is large).

### D11 — CUDA code is isolated in one `.cu` library

- **What:** only `CudaKernels.cu` is compiled by nvcc (CUDA 17, PIC, shared runtime); the backend
  `CudaDevice.cpp` is plain C++; the backend defines are set on `Device.cpp` only.
- **Why:** the rest of NetworKit keeps its C++20 compiler and flags; nvcc does not see NetworKit
  headers.

### D12 — Metal: not a `Device` yet

- **What:** `GPUPageRank` keeps the prototype's Metal kernel; `Device::open(METAL)` throws.
- **Constraints known:** no double in kernels, no 64-bit atomics; `supportsDouble()` makes
  algorithms fall back to `float` (as `GPUPageRank` already does).
- **Open:** the next step; it validates D1–D3 on a second vendor. Needs a Mac.

### D13 — Errors

- `std::invalid_argument` for bad arguments (wrong sizes, devices, sources, `nullptr` device);
  `std::runtime_error` for state and resources (out of device memory, missing edge direction,
  CUDA errors).

### D14 — Algorithms fall back to the CPU device, not to their CPU class

- **What:** `Device::openWithFallback(backend, bytes)` returns the GPU if it has room, else the CPU
  device; `usedBackend()` reports it. `GPUPageRank` still falls back to `PageRank` (prototype
  behavior).
- **Why:** one code path per algorithm, tested on every machine.
- **Consequences:** the CPU device is slower than the CPU classes end to end (D4); for many-source
  algorithms 3–14x slower. Falling back to the CPU class is likely the better default for users;
  the CPU device stays useful for tests.
- **Open:** decide per algorithm, or make the CPU device fast enough (adopt host arrays,
  parallelize over sources).

### D15 — BFS reports the number of nodes per distance

- **What:** `BfsResult::nodesAtDistance`.
- **Why:** closeness-type scores need only sums over distances; the host knows the frontier sizes,
  so the histogram is free and replaces a reduction kernel and a synchronization per source.
- **Consequences:** algorithms that need per-node distances (Betweenness, eccentricity of other
  nodes) still read the distance buffer.

### D16 — GPU algorithms support what the GPU path supports, and say so

- **What:** `GPUCloseness` and `GPUHarmonicCloseness` throw `std::invalid_argument` on weighted
  graphs instead of silently falling back.
- **Why:** a weighted version needs SSSP (delta-stepping), a different operation.

### D17 — Hybrid ports: override only the traversal

- **What:** `GPUApproxCloseness` derives from `ApproxCloseness` and overrides one protected virtual
  (the search from a sample); the estimator stays CPU code.
- **Why:** the estimator is sequential and branchy, a poor fit for the operations; the searches
  are the part that is O(m) per sample. The port is ~100 lines and matches the CPU class exactly.
- **Consequences:** touches the CPU class (one method becomes protected virtual); the speedup is
  capped by the CPU part (Amdahl, 2.6); a download of n distances per search.

## 4. Operations and the algorithms they enable

| Operation | Status | Algorithms |
|---|---|---|
| Vector ops, reductions | done | building blocks of all below |
| SpMV | done (CUDA, CPU) | PageRank (ported), Katz (ported), Eigenvector, CG on the Laplacian → ForestCentrality, ApproxElectricalCloseness, SpanningEdge |
| Frontier BFS | done (CUDA, CPU) | Closeness (ported), Harmonic (ported), Diameter, Eccentricity, Betweenness (needs path counts) |
| Sum of distances | not needed: `BfsResult::nodesAtDistance` (D15) | Closeness, Harmonic |
| Frontier BFS, hybrid | done | ApproxCloseness (ported, D17) |
| `nodesAtDistance` only | done | NeighborhoodFunction (ported), EffectiveDiameter (ported) |
| Multi-source BFS | missing, next | Closeness, Harmonic, NeighborhoodFunction, EffectiveDiameter faster than on the CPU; Betweenness, Diameter |
| SSSP (delta-stepping) | missing | weighted Closeness, Harmonic, Betweenness |
| Set intersection | missing | Triangle counting, local clustering, triangle-based scores |
| Random numbers | missing | Kadabra, Node2Vec |
| Dense BLAS | missing | MaxentStress, PivotMDS |

## 5. Open questions

1. **Metal device** (D12): does the interface hold for a second vendor?
2. **Transfer cost** (D7): the conversion dominates single runs; is building the CSR on the GPU
   worth it?
3. **API for algorithms:** should GPU algorithms take a `GPUGraph` (shared conversion) or a `Graph`
   (convenient, converts every time)? Both?
4. **Many-source traversals** (D10): batching sources per launch — measured as the deciding factor
   for Closeness and Harmonic (2.5).
5. **Packaging:** the CUDA runtime as a dependency of the Python wheel; CI has no GPU.
6. **Streams and threads:** one default stream per device today; concurrent algorithms would need
   streams and per-stream scratch buffers.
7. **The CPU device as a CPU backend** (D4, D14): verify the per-iteration leads (2.5x PageRank,
   1.6x Katz) and remove the host-to-host copy.
8. **Baselines:** compare against the best CPU code. `HarmonicCloseness` is 8–18x slower than
   `Closeness` for the same work (2.5), `EffectiveDiameter` 39–47x slower than a parallel BFS, and
   `ApproxCloseness` 2.9–4.7x slower than with parallel searches (2.6); each makes any GPU look
   good. Fixing these CPU classes may be worth more than their GPU ports.
9. **Graph reuse:** Katz shows that a GPU algorithm with few iterations is dominated by the
   conversion; an API that lets several algorithms share one `GPUGraph` (open question 3) would turn
   1.2x into ~4.7x.

## 6. Measurement caveats

- One machine: RTX 3060 (12 GB), 16 OpenMP threads, CUDA 12.8, GCC 11, Release build.
- PageRank and Katz: median of 3 runs; BFS: mean of 10 searches; Closeness and Harmonic: one run.
  No variance reported.
- ApproxCloseness, NeighborhoodFunction and EffectiveDiameter on the largest connected component of
  the RMAT graphs (compacted), since the CPU classes require connected graphs.
- PageRank, Katz and Closeness on RMAT graphs (`RmatGenerator(scale, 16, 0.57, 0.19, 0.19, 0.05)`,
  seed 42), BFS on uniform random graphs — conversion times of 2.4 are not comparable to the
  others.
- The first CUDA call of a process creates the CUDA context (~230 ms). The medians of 3 (PageRank,
  Katz) and the warm-up search of the BFS benchmark exclude it; the single closeness run at 2^10
  includes it (2.5).
- "Convert + upload" includes the CSR build on the host and the copy to the GPU.
