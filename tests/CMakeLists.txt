include(FetchContent)

if(NOT TARGET GTest::gtest_main)
    set(gtest_force_shared_crt ON)
    set(BUILD_GMOCK OFF)
    set(INSTALL_GTEST OFF)

    FetchContent_Declare(
        googletest
        URL https://github.com/google/googletest/archive/refs/tags/v1.16.0.zip
    )
    FetchContent_MakeAvailable(googletest)
endif()

include(GoogleTest)

# Smoke tests

add_executable(nexusq_smoke_test smoke_test.cpp)

target_compile_definitions(nexusq_smoke_test PRIVATE
    NEXUSQ_EXPECTED_MAJOR=${PROJECT_VERSION_MAJOR}
    NEXUSQ_EXPECTED_MINOR=${PROJECT_VERSION_MINOR}
    NEXUSQ_EXPECTED_PATCH=${PROJECT_VERSION_PATCH}
)

target_link_libraries(nexusq_smoke_test
    PRIVATE
        NexusQ::nexusq
)

add_test(
    NAME nexusq_smoke_test
    COMMAND nexusq_smoke_test
)

# Core tests

add_executable(nexusq_core_tests core_tests.cpp)

target_link_libraries(nexusq_core_tests
    PRIVATE
        NexusQ::core
        GTest::gtest_main
)

gtest_discover_tests(nexusq_core_tests)

# Math tests

add_executable(nexusq_math_tests math_tests.cpp)

target_link_libraries(nexusq_math_tests
    PRIVATE
        NexusQ::math
        GTest::gtest_main
)

if(MSVC)
    target_compile_options(nexusq_math_tests PRIVATE /bigobj)
endif()

gtest_discover_tests(nexusq_math_tests)

# Common tests

add_executable(nexusq_common_tests common_tests.cpp)

target_link_libraries(nexusq_common_tests
    PRIVATE
        NexusQ::common
        GTest::gtest_main
)

gtest_discover_tests(nexusq_common_tests)

# Engines tests

add_executable(nexusq_engines_tests engines_tests.cpp)

target_link_libraries(nexusq_engines_tests
    PRIVATE
        NexusQ::engines
        GTest::gtest_main
)

gtest_discover_tests(nexusq_engines_tests)

# Equity tests

add_executable(nexusq_equity_tests equity_tests.cpp)

target_link_libraries(nexusq_equity_tests
    PRIVATE
        NexusQ::equity
        GTest::gtest_main
)

gtest_discover_tests(nexusq_equity_tests)
