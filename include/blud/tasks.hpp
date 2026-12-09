#pragma once
#include "blud/result.hpp"
#include <map>
#include <mutex>
#include <string>
namespace blud {
enum class TaskState { queued, running, succeeded, failed, cancelled };
struct Task { std::string id; std::string input; TaskState state{TaskState::queued}; std::string output; std::string error; };
class TaskStore {
public:
    virtual ~TaskStore() = default;
    virtual Result<void> insert(Task task) = 0;
    virtual Result<Task> get(const std::string& id) = 0;
    virtual Result<void> transition(const std::string& id, TaskState expected, TaskState next) = 0;
    virtual Result<void> complete(const std::string& id, std::string output) = 0;
    virtual Result<void> fail(const std::string& id, std::string error) = 0;
};
class InMemoryTaskStore final : public TaskStore {
public:
    Result<void> insert(Task task) override;
    Result<Task> get(const std::string& id) override;
    Result<void> transition(const std::string& id, TaskState expected, TaskState next) override;
    Result<void> complete(const std::string& id, std::string output) override;
    Result<void> fail(const std::string& id, std::string error) override;
private:
    std::mutex mutex_;
    std::map<std::string, Task> tasks_;
};
}
