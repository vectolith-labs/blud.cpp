#pragma once
#include "blud/result.hpp"
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <variant>
#include <vector>

namespace blud::inference {

enum class GgufValueType : std::uint32_t {
    uint8 = 0, int8 = 1, uint16 = 2, int16 = 3, uint32 = 4,
    int32 = 5, float32 = 6, boolean = 7, string = 8, array = 9,
    uint64 = 10, int64 = 11, float64 = 12
};

enum class GgmlType : std::uint32_t {
    f32 = 0, f16 = 1, q4_0 = 2, q4_1 = 3, q5_0 = 6,
    q5_1 = 7, q8_0 = 8, q2_k = 10, q3_k = 11,
    q4_k = 12, q5_k = 13, q6_k = 14, q8_k = 15, iq3_xxs = 18, iq4_nl = 20, iq3_s = 21, iq4_xs = 23, bf16 = 30, tq1_0 = 34, tq2_0 = 35
};

using GgufValue = std::variant<std::uint64_t, std::int64_t, double, bool, std::string>;

struct GgufTensorInfo {
    std::string name;
    std::vector<std::uint64_t> dimensions;
    GgmlType type{GgmlType::f32};
    std::uint64_t offset{0};
    std::uint64_t byte_size{0};
    [[nodiscard]] std::uint64_t element_count() const noexcept;
};

class GgufFile {
public:
    GgufFile();
    ~GgufFile();
    GgufFile(GgufFile&&) noexcept;
    GgufFile& operator=(GgufFile&&) noexcept;
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    static Result<GgufFile> open(const std::filesystem::path& path);

    [[nodiscard]] std::uint32_t version() const noexcept { return version_; }
    [[nodiscard]] std::uint64_t alignment() const noexcept { return alignment_; }
    [[nodiscard]] const std::map<std::string, GgufValue>& metadata() const noexcept { return metadata_; }
    [[nodiscard]] const std::map<std::string, std::vector<GgufValue>>& arrays() const noexcept { return arrays_; }
    [[nodiscard]] const std::vector<GgufValue>* array(const std::string& key) const noexcept;
    [[nodiscard]] const std::map<std::string, GgufTensorInfo>& tensors() const noexcept { return tensors_; }
    [[nodiscard]] const GgufTensorInfo* tensor(const std::string& name) const noexcept;
    [[nodiscard]] Result<std::vector<float>> tensor_f32(const std::string& name) const;
    [[nodiscard]] Result<std::vector<std::byte>> tensor_bytes(const std::string& name) const;
    [[nodiscard]] Result<std::span<const std::byte>> tensor_data(const std::string& name) const;
    [[nodiscard]] Result<std::vector<float>> tensor_row(const std::string& name, std::size_t row) const;
    [[nodiscard]] Result<std::vector<float>> tensor_matvec(const std::string& name, std::span<const float> input, std::size_t thread_count = 0) const;

private:
    struct Mapping;
    std::unique_ptr<Mapping> mapping_;
    std::uint32_t version_{0};
    std::uint64_t alignment_{32};
    std::uint64_t data_offset_{0};
    std::span<const std::byte> file_data_;
    std::map<std::string, GgufValue> metadata_;
    std::map<std::string, std::vector<GgufValue>> arrays_;
    std::map<std::string, GgufTensorInfo> tensors_;
};

} // namespace blud::inference
