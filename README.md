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
cmake -S . -B build
cmake --build build --config Release
```

## Tests

```bash
ctest --test-dir build -C Release --output-on-failure
```

## License

To be defined.
