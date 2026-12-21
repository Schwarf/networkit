# GPU investigation: hand-off

State of the investigation on branch `investigate/GPU_support_layers`, for whoever picks it up
next (human or agent). The design rationale and all measurements are in
[`gpu-design-decisions.md`](gpu-design-decisions.md); this file says what exists, how to run it, and
what is unfinished.

## Goal

Find a design that lets a developer add a GPU version of a NetworKit algorithm with little effort,
picking only the kind of GPU (NVIDIA through CUDA, Apple through Metal). Starting point: PR
[#1568](https://github.com/networkit/networkit/pull/1568), a PageRank prototype with one kernel per
vendor.

## Branches

| Branch | Content |
|---|---|
| `investigate/GPU_support_idea` | `upstream/master` (`1fc7b9e94`) plus the cherry-picked PR commit `b736cc3d7`. Local only. |
| `investigate/GPU_support_layers` | The work below, on top of the same base. Pushed to `origin` (the fork); **no PR raised, on purpose**. |

## Commits on `investigate/GPU_support_layers`

| Commit | What |
|---|---|
| `b736cc3d7` | The PR #1568 prototype (Eugenio Angriman): `GPUPageRank`, CUDA and Metal kernels. |
| `083f246a1` | The `gpu` module: `Device`, `DeviceBuffer`, `GPUGraph`, operations; CUDA and CPU devices; `GPUPageRank` on it. |
| `39ce2be5f` | `GPUGraph` accepts any `AdjListGraph` (concept `GPUGraphInput`). |
| `e76155137` | Frontier BFS operation; `GPUGraphEdges {IN, OUT, IN_AND_OUT}`. |
| `8950d4440` | `GPUKatzCentrality`, `GPUCloseness`, `GPUHarmonicCloseness`; `BfsResult::nodesAtDistance`; `Device::openWithFallback`. |
| `19f545474` | `GPUApproxCloseness` (hybrid), `GPUNeighborhoodFunction`, `GPUEffectiveDiameter`; `bfsFromEachNode` moved to the `gpu` module. |
| (last) | `gpu-design-decisions.md` update and this file. |

## Where things are

- **Layer 1, memory:** `include/networkit/gpu/{Device,DeviceBuffer,GPUGraph,GPUBackend}.hpp`.
- **Layer 2, operations:** `include/networkit/gpu/Operations.hpp` (`fill`, `affine`, `axpy`,
  `multiply`, `reciprocal`, `spmv`, `sum`, `dot`, `squaredDistance`, `bfs`);
  `include/networkit/gpu/BfsFromEachNode.hpp` (one BFS per node).
- **Backends:** `networkit/cpp/gpu/` — `HostDevice.cpp` (CPU, OpenMP), `CudaDevice.cpp` and
  `CudaKernels.{hpp,cu}` (CUDA, only `.cu` file compiled by nvcc), `DeviceImpl.hpp` (CRTP),
  `Device.cpp` (`open`, `openWithFallback`, `isBuilt`). No Metal `Device`.
- **Algorithms:** `include/networkit/centrality/GPU*.hpp`, `networkit/cpp/centrality/GPU*.cpp`,
  `include/networkit/distance/GPU*.hpp`, `networkit/cpp/distance/GPU*.cpp`.
  `GPUPageRank` still has the prototype's Metal path (`networkit/cpp/centrality/gpu/`).
- **Tests:** `networkit/cpp/gpu/test/GPUGTest.cpp`, `networkit/cpp/centrality/test/GPUPageRankGTest.cpp`,
  `.../GPUCentralityGTest.cpp`, `networkit/cpp/distance/test/GPUDistanceGTest.cpp`.
- **Benchmarks** (disabled tests): `GPUPageRankBenchmark.compareWithPageRank` (enabled, slow),
  `GPUCentralityBenchmark.DISABLED_{katz,closeness,approxCloseness}`,
  `GPUDistanceBenchmark.DISABLED_allSources`. `NETWORKIT_GPU_BENCHMARK_MAX_SCALE` sets the largest
  RMAT scale.

## How to build, test and benchmark

Machine used: RTX 3060, CUDA 12.8 at `/usr/local/cuda-12.8` (nvcc is not on `PATH`), GCC 11
(`/usr/bin/c++`). Clang 18 with libstdc++ 13 fails on `<chrono>` in every file (unrelated to this
work), so the builds use GCC.

```sh
# With CUDA (build/gpu-investigation)
cmake -S . -B build/gpu-investigation -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DNETWORKIT_BUILD_TESTS=ON -DNETWORKIT_WARNINGS_AS_ERRORS=ON \
  -DNETWORKIT_WITH_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc
ninja -C build/gpu-investigation networkit_tests

# Without CUDA (build/gpu-nocuda): the same without the two CUDA options.

# Tests
build/gpu-investigation/networkit_tests --gtest_filter='GPU*:*GPUPageRank*'

# Benchmarks
OMP_NUM_THREADS=16 build/gpu-investigation/networkit_tests --gtest_also_run_disabled_tests \
  --gtest_filter='GPUCentralityBenchmark.*:GPUDistanceBenchmark.*'

# Format and checks (clang-format 22)
NETWORKIT_OVERRIDE_CLANG_FORMAT=clang-format-22 ./check_code.sh
```

CI compiles with clang and `-Werror`. Without a working clang build, the changed files were checked
with `clang++-21 -fsyntax-only -Werror` using the GCC compile commands
(`ninja -t commands networkit_tests`) and an include directory holding only a symlink to GCC 13's
`omp.h`.

## Unfinished checks — do these first

The checks for the last code commit (`19f545474`) were stopped on request before they finished.
clang-format was applied (it may have changed the new files) **after** the last successful build,
so:

1. Rebuild with and without CUDA and run `--gtest_filter='GPU*:*GPUPageRank*'`. Before formatting,
   all new tests passed on CUDA (6 new tests; earlier commits: 43 GPU tests with CUDA, 51 without).
2. `check_code.sh`.
3. The clang `-fsyntax-only -Werror` check of the changed files.

## Key results (details in `gpu-design-decisions.md`)

- The layered PageRank is 4.4x faster than `PageRank` at 2^22 nodes, against 1.5x for the prototype.
- Converting a graph to the device costs as much as ~20 BFS runs or ~20–25 SpMV iterations (~400–
  650 ms at 2^22). Algorithms with few iterations (Katz: 1.1–1.3x) are dominated by it.
- One BFS per source leaves the GPU idle: GPU Closeness and NeighborhoodFunction lose to the CPU
  classes, which run one BFS per thread. Multi-source BFS is the missing operation.
- Several CPU classes are weak baselines (EffectiveDiameter, HarmonicCloseness, ApproxCloseness);
  a parallel CPU rewrite beats their GPU ports.

## Next steps (suggested)

1. Finish the unfinished checks above.
2. Multi-source BFS (32–64 sources per launch, a bitmask per node) — decides whether the
   many-source algorithms can beat the CPU.
3. A GPU conjugate-gradient solver on the Laplacian (only existing operations; hundreds of
   iterations per conversion) for ForestCentrality, CommuteTimeDistance, SpanningEdgeCentrality.
4. A Metal `Device`, to validate the design on a second vendor (needs a Mac).
5. Decide the fallback (CPU device vs. CPU class, D14) and whether algorithms take a `GPUGraph`.

## Conventions for this work

- Follow `CONTRIBUTING.md`, `docs/DevGuide.rst` and `AGENTS.md`.
- Commit messages carry no `Co-Authored-By` trailer; a PR description (none yet) states that an AI
  agent wrote it and names the agent, without a "Generated with" footer.
- Do not open a PR for this branch unless asked.
