#include <iostream>
#include <quant/core/version.hpp>

int main()
{
    std::cout << "NexusQ "
              << quant::version_major << "."
              << quant::version_minor << "."
              << quant::version_patch
              << " initialized successfully.\n";

    return 0;
}
