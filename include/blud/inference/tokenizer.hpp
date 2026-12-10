#pragma once
#include "blud/inference/gguf.hpp"
#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace blud::inference {

class SentencePieceTokenizer {
public:
    static Result<SentencePieceTokenizer> from_gguf(const GgufFile& model);
    [[nodiscard]] Result<std::vector<std::int32_t>> encode(std::string_view text,
        bool add_bos = true) const;
    [[nodiscard]] Result<std::string> decode(std::span<const std::int32_t> ids) const;
    [[nodiscard]] std::int32_t bos_id() const noexcept { return bos_id_; }
    [[nodiscard]] std::int32_t eos_id() const noexcept { return eos_id_; }
    [[nodiscard]] std::int32_t vocabulary_size() const noexcept {
        return static_cast<std::int32_t>(tokens_.size());
    }
private:
    struct Node {
        std::unordered_map<unsigned char, std::size_t> edges;
        std::int32_t token_id{-1};
    };
    Result<std::vector<std::int32_t>> encode_bpe(std::string_view text, bool add_bos) const;
    Result<std::string> decode_bpe(std::span<const std::int32_t> ids) const;
    std::vector<std::string> tokens_;
    std::vector<float> scores_;
    std::vector<Node> trie_{{}};
    std::unordered_map<std::string,std::int32_t> token_to_id_;
    std::unordered_map<std::string,std::uint32_t> merge_ranks_;
    std::vector<std::pair<std::string,std::int32_t>> special_tokens_;
    bool gpt2_bpe_{false};
    std::array<std::int32_t,256> byte_fallback_{};
    std::int32_t bos_id_{-1};
    std::int32_t eos_id_{-1};
    std::int32_t unknown_id_{-1};
};

} // namespace blud::inference
