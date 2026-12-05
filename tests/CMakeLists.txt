
include(FetchContent)

set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)

FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.16.0.zip
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)

FetchContent_MakeAvailable(googletest)

add_executable(nexusq_smoke_test smoke_test.cpp)

target_link_libraries(nexusq_smoke_test
    PRIVATE NexusQ::nexusq)

add_test(
    NAME nexusq_smoke_test
    COMMAND nexusq_smoke_test)

add_executable(nexusq_core_tests core_tests.cpp)

target_link_libraries(nexusq_core_tests
    PRIVATE
        NexusQ::core
        GTest::gtest_main)

include(GoogleTest)

gtest_discover_tests(nexusq_core_tests)

add_executable(nexusq_math_tests math_tests.cpp)

target_link_libraries(nexusq_math_tests
    PRIVATE
        NexusQ::math
        GTest::gtest_main)

gtest_discover_tests(nexusq_math_tests)
