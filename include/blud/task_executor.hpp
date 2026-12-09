#pragma once
#include "blud/agent.hpp"
#include "blud/tasks.hpp"
#include <utility>
namespace blud {
class TaskExecutor {
public:
    explicit TaskExecutor(std::shared_ptr<TaskStore> store) : store_(std::move(store)) {}
    Result<AgentResponse> execute(const std::string& task_id, Agent& agent,
                                  const CancellationToken& cancellation = {});
private:
    std::shared_ptr<TaskStore> store_;
};
}
