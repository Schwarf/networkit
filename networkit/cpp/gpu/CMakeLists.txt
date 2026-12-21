set(NETWORKIT_GPU_BACKEND_SOURCES "")
if(NETWORKIT_WITH_CUDA)
    list(APPEND NETWORKIT_GPU_BACKEND_SOURCES CudaDevice.cpp)
endif()

networkit_add_module(gpu
    Device.cpp
    GPUGraph.cpp
    HostDevice.cpp
    ${NETWORKIT_GPU_BACKEND_SOURCES}
    )

networkit_module_link_modules(gpu
    auxiliary graph)

# Device.cpp opens only the backends that are built.
set(NETWORKIT_GPU_DEFINITIONS "")
set(NETWORKIT_GPU_LIBRARIES "")

if(NETWORKIT_WITH_CUDA)
    list(APPEND NETWORKIT_GPU_DEFINITIONS NETWORKIT_WITH_CUDA)
    # nvcc compiles the kernels on their own, without the flags meant for the C++ compiler.
    add_library(networkit_gpu_cuda_kernels STATIC CudaKernels.cu)
    set_target_properties(networkit_gpu_cuda_kernels PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
        POSITION_INDEPENDENT_CODE ON
        CUDA_RUNTIME_LIBRARY Shared)
    target_link_libraries(networkit_gpu_cuda_kernels PUBLIC CUDA::cudart)
    list(APPEND NETWORKIT_GPU_LIBRARIES networkit_gpu_cuda_kernels CUDA::cudart)
endif()

if(NETWORKIT_WITH_METAL)
    list(APPEND NETWORKIT_GPU_DEFINITIONS NETWORKIT_WITH_METAL)
endif()

set_source_files_properties(Device.cpp
    DIRECTORY ${PROJECT_SOURCE_DIR}
    PROPERTIES COMPILE_DEFINITIONS "${NETWORKIT_GPU_DEFINITIONS}")
if(NETWORKIT_GPU_LIBRARIES)
    if(NETWORKIT_MONOLITH)
        target_link_libraries(networkit PRIVATE ${NETWORKIT_GPU_LIBRARIES})
    else()
        networkit_module_link_libraries(gpu PRIVATE ${NETWORKIT_GPU_LIBRARIES})
    endif()
endif()

add_subdirectory(test)
