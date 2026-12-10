#include <blud/inference/llama_cpu.hpp>
#include <iostream>
#include <string>

int main(int argc,char** argv) {
 if(argc<3) {
  std::cerr<<"Usage: blud_infer <model.gguf> <prompt>\n";
  return 2;
 }
 auto provider=blud::inference::LlamaCpuProvider::load(argv[1]);
 if(!provider) {
  std::cerr<<"Model load failed ["<<provider.error().code<<"]: "<<provider.error().message<<"\n";
  return 1;
 }
 std::string prompt;
 for(int i=2;i<argc;++i) { if(!prompt.empty()) prompt.push_back(' '); prompt+=argv[i]; }
 blud::GenerationRequest request;
 request.messages.push_back({blud::MessageRole::user,std::move(prompt),{}, {}, {}});
 request.max_tokens=128;
 request.temperature=0.7;
 std::string streamed;
 request.on_partial=[&](std::string_view partial) {
  if(partial.size()>streamed.size()) std::cout<<partial.substr(streamed.size())<<std::flush;
  streamed.assign(partial);
 };
 auto response=provider.value()->generate(request);
 if(!response) {
  std::cerr<<"Generation failed ["<<response.error().code<<"]: "<<response.error().message<<"\n";
  return 1;
 }
 if(streamed.empty()) std::cout<<response.value().text;
 std::cout<<'\n';
 return 0;
}
