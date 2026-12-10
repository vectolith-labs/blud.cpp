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
    std::size_t sliding_window{0};
    std::size_t thread_count{0};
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
        std::vector<float> attention_norm, ffn_norm;
        std::string query, key, value, attention_output;
        std::string ffn_gate, ffn_up, ffn_down;
    };
    struct LayerCache {
        std::vector<float> keys, values;
        std::size_t first_position{0};
    };
    LlamaCpuProvider() = default;
    Result<void> initialize(const GgufFile& model, SamplingConfig sampling);
    Result<std::vector<float>> forward(std::int32_t token, std::size_t position,
        std::vector<LayerCache>& cache) const;
    Result<std::vector<float>> project(const std::string& tensor_name,
        std::size_t output_size, std::size_t input_size,
        const std::vector<float>& input) const;

    LlamaConfig config_;
    SamplingConfig sampling_;
    SentencePieceTokenizer tokenizer_;
    std::shared_ptr<GgufFile> model_;
    std::string architecture_;
    std::string token_embeddings_{"token_embd.weight"};
    std::string output_weights_{"output.weight"};
    std::string chat_template_;
    std::vector<float> output_norm_;
    std::vector<LayerWeights> layers_;
};

} // namespace blud::inference
