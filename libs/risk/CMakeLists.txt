add_library(nexusq_risk INTERFACE)

add_library(NexusQ::risk ALIAS nexusq_risk)

target_include_directories(nexusq_risk
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_compile_features(nexusq_risk
    INTERFACE cxx_std_20
)
