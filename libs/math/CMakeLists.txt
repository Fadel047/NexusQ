add_library(nexusq_math INTERFACE)

add_library(NexusQ::math ALIAS nexusq_math)

target_include_directories(nexusq_math
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_compile_features(nexusq_math
    INTERFACE cxx_std_20
)

target_link_libraries(nexusq_math
    INTERFACE
        NexusQ::core
        Eigen3::Eigen
)
