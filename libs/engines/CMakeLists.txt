add_library(nexusq_engines INTERFACE)

add_library(NexusQ::engines ALIAS nexusq_engines)

target_include_directories(nexusq_engines
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_compile_features(nexusq_engines
    INTERFACE cxx_std_20
)

target_link_libraries(nexusq_engines
    INTERFACE
        NexusQ::common
)
