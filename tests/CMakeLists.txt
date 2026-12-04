add_executable(nexusq_smoke_test smoke_test.cpp)

target_link_libraries(nexusq_smoke_test
    PRIVATE NexusQ::nexusq
)

add_test(
    NAME nexusq_smoke_test
    COMMAND nexusq_smoke_test
)
