#pragma once
#include "blud/result.hpp"
#include "blud/types.hpp"
#include <map>
#include <mutex>
#include <string>
#include <vector>
namespace blud {
class MemoryStore {
public:
    virtual ~MemoryStore() = default;
    virtual Result<std::vector<Message>> load(const std::string& session_id) = 0;
    virtual Result<void> append(const std::string& session_id, const Message& message) = 0;
    virtual Result<void> clear(const std::string& session_id) = 0;
};
class InMemoryStore final : public MemoryStore {
public:
    Result<std::vector<Message>> load(const std::string& session_id) override;
    Result<void> append(const std::string& session_id, const Message& message) override;
    Result<void> clear(const std::string& session_id) override;
private:
    std::mutex mutex_;
    std::map<std::string, std::vector<Message>> sessions_;
};
}
