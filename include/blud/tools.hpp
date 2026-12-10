#pragma once
#include "blud/result.hpp"
#include "blud/types.hpp"
#include <functional>
#include <map>
#include <string>
#include <vector>
namespace blud {
struct ToolDescriptor {
    std::string name;
    std::string description;
    bool requires_approval{true};
    std::string parameters_schema;
};
struct ToolDefinition {
    std::string name;
    std::string description;
    bool requires_approval{true};
    std::function<Result<std::string>(const std::string&)> execute;
    std::string parameters_schema;
};
class ToolPermissionPolicy {
public:
    virtual ~ToolPermissionPolicy() = default;
    virtual bool authorize(const ToolDefinition& tool, const ToolCall& call) const = 0;
};
class DenyAllUnapproved final : public ToolPermissionPolicy {
public:
    bool authorize(const ToolDefinition& tool, const ToolCall&) const override { return !tool.requires_approval; }
};
class ToolRegistry {
public:
    Result<void> add(ToolDefinition tool);
    [[nodiscard]] const ToolDefinition* find(const std::string& name) const;
    [[nodiscard]] std::vector<ToolDescriptor> describe() const;
    [[nodiscard]] std::size_t size() const noexcept { return tools_.size(); }
private:
    std::map<std::string, ToolDefinition> tools_;
};
}
