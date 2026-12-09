#pragma once
#include "blud/inference/sampler.hpp"
#include "blud/inference/tokenizer.hpp"
#include "blud/provider.hpp"
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace blud::inference {

struct LlamaConfig {
    std::size_t vocabulary_size{0};
    std::size_t context_length{0};
    std::size_t embedding_length{0};
    std::size_t block_count{0};
    std::size_t feed_forward_length{0};
    std::size_t attention_head_count{0};
    std::size_t attention_head_count_kv{0};
    float rope_frequency_base{10000.0f};
    float rms_norm_epsilon{1.0e-5f};
};

class LlamaCpuProvider final : public ModelProvider {
public:
    static Result<std::shared_ptr<LlamaCpuProvider>> load(
        const std::filesystem::path& model_path, SamplingConfig sampling = {});
    [[nodiscard]] std::string_view name() const noexcept override { return "blud-cpp-llama-cpu"; }
    Result<GenerationResponse> generate(const GenerationRequest& request) override;
    [[nodiscard]] const LlamaConfig& config() const noexcept { return config_; }

private:
    struct LayerWeights {
        std::vector<float> attention_norm, query, key, value, attention_output;
        std::vector<float> ffn_norm, ffn_gate, ffn_up, ffn_down;
    };
    struct LayerCache {
        std::vector<float> keys, values;
    };
    LlamaCpuProvider() = default;
    Result<void> initialize(const GgufFile& model, SamplingConfig sampling);
    Result<std::vector<float>> forward(std::int32_t token, std::size_t position,
        std::vector<LayerCache>& cache) const;
    Result<std::vector<float>> project(const std::vector<float>& weights,
        std::size_t output_size, std::size_t input_size,
        const std::vector<float>& input) const;

    LlamaConfig config_;
    SamplingConfig sampling_;
    SentencePieceTokenizer tokenizer_;
    std::vector<float> token_embeddings_, output_norm_, output_weights_;
    std::vector<LayerWeights> layers_;
};

} // namespace blud::inference
