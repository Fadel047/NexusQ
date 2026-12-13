add_library(nexusq_equity INTERFACE)

add_library(NexusQ::equity ALIAS nexusq_equity)

target_include_directories(nexusq_equity
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_compile_features(nexusq_equity
    INTERFACE cxx_std_20
)

target_link_libraries(nexusq_equity
    INTERFACE
        NexusQ::engines
        NexusQ::ir
)
