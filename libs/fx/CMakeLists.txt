add_library(nexusq_fx INTERFACE)

add_library(NexusQ::fx ALIAS nexusq_fx)

target_include_directories(nexusq_fx
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_compile_features(nexusq_fx
    INTERFACE cxx_std_20
)
