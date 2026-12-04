add_library(nexusq_credit INTERFACE)

add_library(NexusQ::credit ALIAS nexusq_credit)

target_include_directories(nexusq_credit
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_compile_features(nexusq_credit
    INTERFACE cxx_std_20
)
