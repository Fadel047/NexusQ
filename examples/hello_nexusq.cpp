#include <iostream>
#include <quant/core/version.hpp>

int main()
{
    std::cout << "Welcome to NexusQ!\n";
    std::cout << "Version: "
              << quant::version_major << "."
              << quant::version_minor << "."
              << quant::version_patch << '\n';

    return 0;
}
