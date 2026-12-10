#pragma once
#include "blud/types.hpp"
#include <string>
#include <string_view>
#include <vector>

namespace blud {
struct ParsedToolOutput {
    std::string text;
    std::vector<ToolCall> tool_calls;
};

// Parses BLUD's explicit <blud:tool name="...">JSON</blud:tool> protocol.
// Malformed blocks remain ordinary assistant text and are never executed.
[[nodiscard]] ParsedToolOutput parse_tool_output(std::string_view output);
}
