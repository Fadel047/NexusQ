
#pragma once

#include <stdexcept>
#include <string>

namespace nexusq::core {

class NexusQError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class InvalidArgumentError : public NexusQError {
public:
    using NexusQError::NexusQError;
};

class InvalidStateError : public NexusQError {
public:
    using NexusQError::NexusQError;
};

class NumericalError : public NexusQError {
public:
    using NexusQError::NexusQError;
};

class NotImplementedError : public NexusQError {
public:
    using NexusQError::NexusQError;
};

} // namespace nexusq::core
