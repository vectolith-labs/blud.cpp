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
class JsonValidator {
public:
    explicit JsonValidator(std::string_view input) : input_(input) {}
    bool valid() {
        skip_space();
        if (!value(0)) return false;
        skip_space();
        return position_ == input_.size();
    }
private:
    void skip_space() {
        while (position_ < input_.size() &&
               (input_[position_] == ' ' || input_[position_] == '\\n' ||
                input_[position_] == '\\r' || input_[position_] == '\\t')) ++position_;
    }
    bool consume(char expected) {
        if (position_ >= input_.size() || input_[position_] != expected) return false;
        ++position_;
        return true;
    }
    bool string() {
        if (!consume('"')) return false;
        while (position_ < input_.size()) {
            const auto ch = static_cast<unsigned char>(input_[position_++]);
            if (ch == '"') return true;
            if (ch < 0x20) return false;
            if (ch == '\\\\') {
                if (position_ >= input_.size()) return false;
                const char escaped = input_[position_++];
                if (escaped == 'u') {
                    for (int i = 0; i < 4; ++i) {
                        if (position_ >= input_.size() || !std::isxdigit(static_cast<unsigned char>(input_[position_++]))) return false;
                    }
                } else if (escaped != '"' && escaped != '\\\\' && escaped != '/' &&
                           escaped != 'b' && escaped != 'f' && escaped != 'n' &&
                           escaped != 'r' && escaped != 't') return false;
            }
        }
        return false;
    }
    bool number() {
        const auto start = position_;
        consume('-');
        if (!consume('0')) {
            if (position_ >= input_.size() || input_[position_] < '1' || input_[position_] > '9') return false;
            while (position_ < input_.size() && input_[position_] >= '0' && input_[position_] <= '9') ++position_;
        }
        if (consume('.')) {
            const auto fraction = position_;
            while (position_ < input_.size() && input_[position_] >= '0' && input_[position_] <= '9') ++position_;
            if (position_ == fraction) return false;
        }
        if (position_ < input_.size() && (input_[position_] == 'e' || input_[position_] == 'E')) {
            ++position_;
            if (position_ < input_.size() && (input_[position_] == '+' || input_[position_] == '-')) ++position_;
            const auto exponent = position_;
            while (position_ < input_.size() && input_[position_] >= '0' && input_[position_] <= '9') ++position_;
            if (position_ == exponent) return false;
        }
        return position_ > start;
    }
    bool literal(std::string_view token) {
        if (input_.substr(position_, token.size()) != token) return false;
        position_ += token.size();
        return true;
    }
    bool object(unsigned depth) {
        if (!consume('{')) return false;
        skip_space();
        if (consume('}')) return true;
        while (depth < 64) {
            if (!string()) return false;
            skip_space();
            if (!consume(':')) return false;
            skip_space();
            if (!value(depth + 1)) return false;
            skip_space();
            if (consume('}')) return true;
            if (!consume(',')) return false;
            skip_space();
        }
        return false;
    }
    bool array(unsigned depth) {
        if (!consume('[')) return false;
        skip_space();
        if (consume(']')) return true;
        while (depth < 64) {
            if (!value(depth + 1)) return false;
            skip_space();
            if (consume(']')) return true;
            if (!consume(',')) return false;
            skip_space();
        }
        return false;
    }
    bool value(unsigned depth) {
        if (depth > 64 || position_ >= input_.size()) return false;
        skip_space();
        if (position_ >= input_.size()) return false;
        switch (input_[position_]) {
            case '{': return object(depth);
            case '[': return array(depth);
            case '"': return string();
            case 't': return literal("true");
            case 'f': return literal("false");
            case 'n': return literal("null");
            default: return number();
        }
    }
    std::string_view input_;
    std::size_t position_{0};
};
bool valid_json(std::string_view input) {
    return !input.empty() && JsonValidator(input).valid();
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
        const auto arguments = trim(output.substr(arguments_start, end - arguments_start));
        if (!valid_json(arguments)) {
            parsed.text.append(output.substr(cursor));
            break;
        }
        parsed.text.append(output.substr(cursor, start - cursor));
        const auto id = "blud-tool-" + std::to_string(parsed.tool_calls.size());
        parsed.tool_calls.push_back({id, std::string(name), std::string(arguments)});
        cursor = end + closing.size();
    }
    return parsed;
}
}
