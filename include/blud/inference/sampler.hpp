#pragma once
#include "blud/result.hpp"
#include <cstdint>
#include <random>
#include <span>
#include <vector>


namespace blud::inference {


struct SamplingConfig {
    float temperature{0.8f};
    std::size_t top_k{40};
    float top_p{0.95f};
    float repeat_penalty{1.0f};
    std::size_t repeat_window{64};
    std::uint64_t seed{0};
    // Number of native CPU workers used for GGUF matrix products; 0 selects hardware concurrency.
    std::size_t cpu_threads{0};
};


class Sampler {
public:
    explicit Sampler(SamplingConfig config = {});
    [[nodiscard]] Result<std::int32_t> sample(std::span<const float> logits,
        std::span<const std::int32_t> recent_tokens = {});
private:
    SamplingConfig config_;
    std::mt19937_64 random_;
};


} // namespace blud::inference

