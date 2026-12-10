#include <blud/inference/llama_cpu.hpp>
#include <cassert>
#include <filesystem>
#include <iostream>
#include <string>

int main(int argc,char** argv) {
 if(argc!=2) {
  std::cerr<<"usage: blud_real_model_tests <model.gguf>\n";
  return 2;
 }
 const std::filesystem::path model_path(argv[1]);
 assert(std::filesystem::exists(model_path));
 assert(std::filesystem::file_size(model_path)>10U*1024U*1024U);
 auto provider=blud::inference::LlamaCpuProvider::load(model_path);
 if(!provider) {
  std::cerr<<"real GGUF load failed: "<<provider.error().code<<": "<<provider.error().message<<"\n";
  return 1;
 }
 const auto& config=provider.value()->config();
 assert(config.embedding_length==288);
 assert(config.block_count==6);
 assert(config.feed_forward_length==768);
 assert(config.attention_head_count==6);
 assert(config.vocabulary_size==32000);
 blud::GenerationRequest request;
 request.messages.push_back({blud::MessageRole::user,
  "Once upon a time, there was a little girl named Lily.",{}, {}, {}});
 request.max_tokens=24;
 request.temperature=0.0;
 auto generated=provider.value()->generate(request);
 if(!generated) {
  std::cerr<<"real checkpoint generation failed: "<<generated.error().code<<": "<<generated.error().message<<"\n";
  return 1;
 }
 if(generated.value().text.empty()) {
  std::cerr<<"real checkpoint produced no text for the integration prompt\n";
  return 1;
 }
 std::cout<<"model="<<model_path.filename().string()
          <<" embedding="<<config.embedding_length
          <<" layers="<<config.block_count
          <<" vocab="<<config.vocabulary_size
          <<" generated_bytes="<<generated.value().text.size()<<"\n";
 std::cout<<generated.value().text<<"\n";
 return 0;
}
