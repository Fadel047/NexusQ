# NexusQ

**A modern C++ quantitative finance library.**

NexusQ is an open-source project designed to provide
modular quantitative finance components.

## Main modules

- Core: fundamental types, dates, calendars and currencies.
- Math: numerical methods and mathematical algorithms.
- Common: shared financial components.
- Engines: generic numerical pricing engines.
- FX, Equity, IR, Credit and Commodities.
- Cross Asset: multi-asset models and interactions.
- Risk: portfolio risk and sensitivities.

## Requirements

- C++20 compatible compiler
- CMake 3.20+
- Git

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNEXUSQ_BUILD_TESTS=ON
cmake --build build --config Release --parallel
```

## Tests

```bash
ctest --test-dir build -C Release --output-on-failure --no-tests=error
```

## Windows presets

With Visual Studio 2026 (x64) and CMake 4.2 or later, run these commands
from the repository root to configure, build and test in Release mode.

```powershell
cmake --preset windows-msvc
cmake --build --preset release --parallel
ctest --preset release
```

## License

To be defined.
