add_executable(nexusq_hello hello_nexusq.cpp)

target_link_libraries(nexusq_hello
    PRIVATE NexusQ::nexusq
)
