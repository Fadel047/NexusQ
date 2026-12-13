add_library(nexusq_ir INTERFACE)

add_library(NexusQ::ir ALIAS nexusq_ir)

target_include_directories(nexusq_ir
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_compile_features(nexusq_ir
    INTERFACE cxx_std_20
)

target_link_libraries(nexusq_ir INTERFACE NexusQ::engines)
