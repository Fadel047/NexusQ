# NexusQ Core

The `core` module provides the fundamental types and utilities shared across the NexusQ library.

## Components

| Component | Description |
|---|---|
| `types/numeric.hpp` | Fundamental numeric types and utilities |
| `types/date.hpp` | Calendar date representation using C++20 Chrono |
| `types/time.hpp` | Time-of-day representation |
| `types/identifiers.hpp` | Strongly typed identifiers |
| `errors/exceptions.hpp` | NexusQ exception hierarchy |
| `version.hpp` | Library version information |

## Design principles

- C++20 standard.
- Minimal dependencies, relying primarily on the standard library.
- Strong typing where it improves correctness.
- Lightweight, reusable interfaces.
- No dependency on other NexusQ modules.

## Testing

Core unit tests are maintained in the root `tests/` directory and use GoogleTest.

## Namespace

All core components are defined in:

`nexusq::core`