#include "blud/durable_store.hpp"
#include <fstream>
#include <iomanip>
#include <sstream>
#include <system_error>
namespace blud {
namespace {
std::string encode_id(const std::string& id) {
 static constexpr char h[]="0123456789abcdef";
 std::string out;
 for (unsigned char c : id) { out += h[c >> 4]; out += h[c & 15]; }
 return out.empty() ? "_empty" : out;
}
template<class F> Result<void> replace_file(const std::filesystem::path& p, F write) {
 try {
  std::filesystem::create_directories(p.parent_path());
  auto tmp=p; tmp += ".tmp";
  { std::ofstream o(tmp, std::ios::trunc); if(!o) return Result<void>::failure("storage_open_failed","Cannot open temporary file"); write(o); o.flush(); if(!o) return Result<void>::failure("storage_write_failed","Cannot write storage file"); }
  std::error_code ec; std::filesystem::rename(tmp,p,ec);
  if(ec) { std::filesystem::remove(p,ec); ec.clear(); std::filesystem::rename(tmp,p,ec); }
  if(ec) return Result<void>::failure("storage_commit_failed",ec.message());
  return Result<void>::success();
 } catch(const std::exception& e) { return Result<void>::failure("storage_exception",e.what()); }
}
bool read_message(std::istream& in, Message& m) {
 unsigned role{}, n{};
 if(!(in>>role>>std::quoted(m.content)>>std::quoted(m.name)>>std::quoted(m.tool_call_id)>>n) || role>3 || n>100000) return false;
 m.role=static_cast<MessageRole>(role); m.tool_calls.clear();
 for(unsigned i=0;i<n;++i) { ToolCall c; if(!(in>>std::quoted(c.id)>>std::quoted(c.name)>>std::quoted(c.arguments))) return false; m.tool_calls.push_back(std::move(c)); }
 return true;
}
void write_message(std::ostream& o,const Message& m) {
 o<<static_cast<unsigned>(m.role)<<' '<<std::quoted(m.content)<<' '<<std::quoted(m.name)<<' '<<std::quoted(m.tool_call_id)<<' '<<m.tool_calls.size()<<'\n';
 for(const auto& c:m.tool_calls) o<<std::quoted(c.id)<<' '<<std::quoted(c.name)<<' '<<std::quoted(c.arguments)<<'\n';
}
bool read_task(std::istream& in, Task& t) {
 unsigned s{}; if(!(in>>s>>std::quoted(t.id)>>std::quoted(t.input)>>std::quoted(t.output)>>std::quoted(t.error)) || s>4) return false;
 t.state=static_cast<TaskState>(s); return true;
}
void write_task(std::ostream& o,const Task& t) {
 o<<static_cast<unsigned>(t.state)<<' '<<std::quoted(t.id)<<' '<<std::quoted(t.input)<<' '<<std::quoted(t.output)<<' '<<std::quoted(t.error)<<'\n';
}
bool valid_transition(TaskState a,TaskState b) {
 return (a==TaskState::queued && (b==TaskState::running || b==TaskState::cancelled)) || (a==TaskState::running && b==TaskState::cancelled);
}
}
FileMemoryStore::FileMemoryStore(std::filesystem::path d):directory_(std::move(d)){}
std::filesystem::path FileMemoryStore::path_for(const std::string& id) const { return directory_/(encode_id(id)+".history"); }
Result<std::vector<Message>> FileMemoryStore::load(const std::string& id) {
 if(id.empty()) return Result<std::vector<Message>>::failure("invalid_session","Session id cannot be empty");
 std::lock_guard lock(mutex_);
 try {
  std::ifstream in(path_for(id)); if(!in) { if(!std::filesystem::exists(path_for(id))) return Result<std::vector<Message>>::success({}); return Result<std::vector<Message>>::failure("storage_read_failed","Cannot read session history"); }
  unsigned version{},count{}; if(!(in>>version>>count) || version!=1 || count>1000000) return Result<std::vector<Message>>::failure("storage_corrupt","Invalid session history header");
  std::vector<Message> result; result.reserve(count);
  for(unsigned i=0;i<count;++i) { Message m; if(!read_message(in,m)) return Result<std::vector<Message>>::failure("storage_corrupt","Invalid message record"); result.push_back(std::move(m)); }
  in>>std::ws; if(!in.eof()) return Result<std::vector<Message>>::failure("storage_corrupt","Unexpected trailing session data");
  return Result<std::vector<Message>>::success(std::move(result));
 } catch(const std::exception& e) { return Result<std::vector<Message>>::failure("storage_exception",e.what()); }
}
Result<void> FileMemoryStore::append(const std::string& id,const Message& m) {
 if(id.empty()) return Result<void>::failure("invalid_session","Session id cannot be empty");
 std::lock_guard lock(mutex_); std::vector<Message> all;
 try {
  const auto p=path_for(id);
  if(std::filesystem::exists(p)) {
   std::ifstream in(p); unsigned v{},n{};
   if(!(in>>v>>n) || v!=1 || n>=1000000) return Result<void>::failure("storage_corrupt","Cannot append to invalid history");
   all.reserve(n+1);
   for(unsigned i=0;i<n;++i) { Message old; if(!read_message(in,old)) return Result<void>::failure("storage_corrupt","Invalid message record"); all.push_back(std::move(old)); }
   in>>std::ws; if(!in.eof()) return Result<void>::failure("storage_corrupt","Unexpected trailing session data");
  }
  all.push_back(m);
  return replace_file(p,[&](std::ostream& o){ o<<"1 "<<all.size()<<'\n'; for(const auto& x:all) write_message(o,x); });
 } catch(const std::exception& e) { return Result<void>::failure("storage_exception",e.what()); }
}
Result<void> FileMemoryStore::clear(const std::string& id) {
 if(id.empty()) return Result<void>::failure("invalid_session","Session id cannot be empty");
 std::lock_guard lock(mutex_); try { std::error_code ec; std::filesystem::remove(path_for(id),ec); if(ec) return Result<void>::failure("storage_remove_failed",ec.message()); return Result<void>::success(); }
 catch(const std::exception& e) { return Result<void>::failure("storage_exception",e.what()); }
}
FileTaskStore::FileTaskStore(std::filesystem::path d):directory_(std::move(d)){}
std::filesystem::path FileTaskStore::path_for(const std::string& id) const { return directory_/(encode_id(id)+".task"); }
Result<void> FileTaskStore::insert(Task t) {
 if(t.id.empty()) return Result<void>::failure("invalid_task","Task id cannot be empty");
 std::lock_guard lock(mutex_); try { auto p=path_for(t.id); if(std::filesystem::exists(p)) return Result<void>::failure("duplicate_task","Task already exists"); t.state=TaskState::queued; return replace_file(p,[&](std::ostream& o){write_task(o,t);}); }
 catch(const std::exception& e) { return Result<void>::failure("storage_exception",e.what()); }
}
Result<Task> FileTaskStore::get(const std::string& id) {
 if(id.empty()) return Result<Task>::failure("invalid_task","Task id cannot be empty");
 std::lock_guard lock(mutex_); try { std::ifstream in(path_for(id)); if(!in) return Result<Task>::failure("task_not_found","Task does not exist"); Task t; if(!read_task(in,t) || t.id!=id) return Result<Task>::failure("storage_corrupt","Invalid task record"); in>>std::ws; if(!in.eof()) return Result<Task>::failure("storage_corrupt","Unexpected trailing task data"); return Result<Task>::success(std::move(t)); }
 catch(const std::exception& e) { return Result<Task>::failure("storage_exception",e.what()); }
}
Result<void> FileTaskStore::transition(const std::string& id,TaskState expected,TaskState next) {
 std::lock_guard lock(mutex_); std::ifstream in(path_for(id)); Task t; if(!in) return Result<void>::failure("task_not_found","Task does not exist"); if(!read_task(in,t)||t.id!=id) return Result<void>::failure("storage_corrupt","Invalid task record"); in.close(); if(t.state!=expected||!valid_transition(expected,next)) return Result<void>::failure("invalid_transition","Unsupported task state transition"); t.state=next; return replace_file(path_for(id),[&](std::ostream& o){write_task(o,t);});
}
Result<void> FileTaskStore::complete(const std::string& id,std::string output) {
 std::lock_guard lock(mutex_); std::ifstream in(path_for(id)); Task t; if(!in) return Result<void>::failure("task_not_found","Task does not exist"); if(!read_task(in,t)||t.id!=id) return Result<void>::failure("storage_corrupt","Invalid task record"); in.close(); if(t.state!=TaskState::running) return Result<void>::failure("invalid_transition","Only running tasks can succeed"); t.output=std::move(output); t.state=TaskState::succeeded; return replace_file(path_for(id),[&](std::ostream& o){write_task(o,t);});
}
Result<void> FileTaskStore::fail(const std::string& id,std::string error) {
 std::lock_guard lock(mutex_); std::ifstream in(path_for(id)); Task t; if(!in) return Result<void>::failure("task_not_found","Task does not exist"); if(!read_task(in,t)||t.id!=id) return Result<void>::failure("storage_corrupt","Invalid task record"); in.close(); if(t.state!=TaskState::running) return Result<void>::failure("invalid_transition","Only running tasks can fail"); t.error=std::move(error); t.state=TaskState::failed; return replace_file(path_for(id),[&](std::ostream& o){write_task(o,t);});
}
}
