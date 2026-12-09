#pragma once
#include "blud/result.hpp"
#include "blud/types.hpp"
#include <string_view>
namespace blud {
class ModelProvider {
public:
    virtual ~ModelProvider() = default;
    [[nodiscard]] virtual std::string_view name() const noexcept = 0;
    virtual Result<GenerationResponse> generate(const GenerationRequest& request) = 0;
};
}
