add_library(nexusq_common INTERFACE)

add_library(NexusQ::common ALIAS nexusq_common)

target_include_directories(nexusq_common
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_compile_features(nexusq_common
    INTERFACE cxx_std_20
)

target_link_libraries(nexusq_common
    INTERFACE
        NexusQ::core
        NexusQ::math
)