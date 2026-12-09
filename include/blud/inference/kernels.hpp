#pragma once
#include "blud/result.hpp"
#include <cstddef>
#include <span>
#include <vector>

namespace blud::inference {

// Row-major CPU kernels. All operations are dependency-free C++20.
class CpuKernels {
public:
    static Result<std::vector<float>> matmul(std::span<const float> a,
        std::size_t rows, std::size_t inner, std::span<const float> b,
        std::size_t columns);
    static Result<std::vector<float>> rms_norm(std::span<const float> input,
        std::span<const float> weight, float epsilon = 1.0e-5f);
    static Result<void> softmax(std::span<float> values);
    static Result<void> silu(std::span<float> values);
    static Result<void> add_in_place(std::span<float> target,
        std::span<const float> source);
    static Result<void> multiply_in_place(std::span<float> target,
        std::span<const float> source);
    static Result<void> rope(std::span<float> values, std::size_t heads,
        std::size_t head_dimension, std::size_t position,
        float theta = 10000.0f);
    static Result<std::size_t> argmax(std::span<const float> values);
};

} // namespace blud::inference
