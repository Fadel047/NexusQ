#include <iostream>
#include <quant/core/version.hpp>

static_assert(nexusq::core::version_major == NEXUSQ_EXPECTED_MAJOR);
static_assert(nexusq::core::version_minor == NEXUSQ_EXPECTED_MINOR);
static_assert(nexusq::core::version_patch == NEXUSQ_EXPECTED_PATCH);

int main()
{
    std::cout << "NexusQ "
              << nexusq::core::version_major << "."
              << nexusq::core::version_minor << "."
              << nexusq::core::version_patch
              << " initialized successfully.\n";

    return 0;
}
