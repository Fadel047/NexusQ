add_library(nexusq_commodity INTERFACE)

add_library(NexusQ::commodity ALIAS nexusq_commodity)

target_include_directories(nexusq_commodity
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_compile_features(nexusq_commodity
    INTERFACE cxx_std_20
)
