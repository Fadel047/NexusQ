add_library(nexusq_core INTERFACE)

add_library(NexusQ::core ALIAS nexusq_core)

target_include_directories(nexusq_core
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_compile_features(nexusq_core
    INTERFACE cxx_std_20
)
