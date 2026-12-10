#include "blud/tool_protocol.hpp"
#include <cctype>
#include <string>

namespace blud {
namespace {
bool valid_tool_name(std::string_view name) {
    if (name.empty()) return false;
    for (unsigned char ch : name) {
        if (!(std::isalnum(ch) || ch == '_' || ch == '-' || ch == '.')) return false;
    }
    return true;
}
std::string_view trim(std::string_view value) {
    while (!value.empty() && std::isspace(static_cast<unsigned char>(value.front()))) value.remove_prefix(1);
    while (!value.empty() && std::isspace(static_cast<unsigned char>(value.back()))) value.remove_suffix(1);
    return value;
}
}
ParsedToolOutput parse_tool_output(std::string_view output) {
    constexpr std::string_view opening = "<blud:tool name=\"";
    constexpr std::string_view separator = "\">";
    constexpr std::string_view closing = "</blud:tool>";
    ParsedToolOutput parsed;
    std::size_t cursor = 0;
    while (cursor < output.size()) {
        const auto start = output.find(opening, cursor);
        if (start == std::string_view::npos) {
            parsed.text.append(output.substr(cursor));
            break;
        }
        const auto name_start = start + opening.size();
        const auto name_end = output.find(separator, name_start);
        if (name_end == std::string_view::npos) {
            parsed.text.append(output.substr(cursor));
            break;
        }
        const auto name = output.substr(name_start, name_end - name_start);
        const auto arguments_start = name_end + separator.size();
        const auto end = output.find(closing, arguments_start);
        if (!valid_tool_name(name) || end == std::string_view::npos) {
            parsed.text.append(output.substr(cursor));
            break;
        }
        parsed.text.append(output.substr(cursor, start - cursor));
        const auto arguments = trim(output.substr(arguments_start, end - arguments_start));
        const auto id = "blud-tool-" + std::to_string(parsed.tool_calls.size());
        parsed.tool_calls.push_back({id, std::string(name), std::string(arguments)});
        cursor = end + closing.size();
    }
    return parsed;
}
}
