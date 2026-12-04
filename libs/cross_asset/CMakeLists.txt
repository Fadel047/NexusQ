add_library(nexusq_cross_asset INTERFACE)

add_library(NexusQ::cross_asset ALIAS nexusq_cross_asset)

target_include_directories(nexusq_cross_asset
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_compile_features(nexusq_cross_asset
    INTERFACE cxx_std_20
)
