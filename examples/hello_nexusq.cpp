#include <iostream>
#include <quant/core/version.hpp>

int main()
{
    std::cout << "Welcome to NexusQ!\n";
    std::cout << "Version: "
              << nexusq::core::version_major << "."
              << nexusq::core::version_minor << "."
              << nexusq::core::version_patch << '\n';

    return 0;
}
