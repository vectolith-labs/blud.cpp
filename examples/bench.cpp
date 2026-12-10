#include <blud/inference/cpu_inference.hpp>
#include <charconv>
#include <chrono>
#include <iostream>
#include <string_view>
#include <thread>

int main(int argc,char** argv) {
 if(argc<3||argc>5) {
  std::cerr<<"usage: blud_bench <model.gguf> <prompt> [max_tokens] [threads]\n";
  return 2;
 }
 unsigned max_tokens=128;
 unsigned thread_count=0;
 if(argc==4) {
  const std::string_view value(argv[3]);
  const auto parsed=std::from_chars(value.data(),value.data()+value.size(),max_tokens);
  if(parsed.ec!=std::errc{}||parsed.ptr!=value.data()+value.size()||max_tokens==0) {
   std::cerr<<"max_tokens must be a positive integer\n";
   return 2;
  }
 }
 if(argc==5) {
  const std::string_view value(argv[4]);
  const auto parsed=std::from_chars(value.data(),value.data()+value.size(),thread_count);
  if(parsed.ec!=std::errc{}||parsed.ptr!=value.data()+value.size()||thread_count==0) {
   std::cerr<<"threads must be a positive integer\n";
   return 2;
  }
 }
 using clock=std::chrono::steady_clock;
 const auto load_start=clock::now();
 blud::inference::SamplingConfig sampling{};
 sampling.cpu_threads=thread_count;
 auto provider=blud::inference::BludCpuProvider::load(argv[1],sampling);
 const auto load_end=clock::now();
 if(!provider) {
  std::cerr<<"model load failed: "<<provider.error().code<<": "<<provider.error().message<<"\n";
  return 1;
 }
 blud::GenerationRequest request;
 request.messages.push_back({blud::MessageRole::user,argv[2],{}, {}, {}});
 request.max_tokens=max_tokens;
 request.temperature=0.0;
 auto first_token=clock::time_point{};
 const auto generation_start=clock::now();
 request.on_partial=[&](std::string_view) {
  if(first_token==clock::time_point{}) first_token=clock::now();
 };
 auto result=provider.value()->generate(request);
 const auto generation_end=clock::now();
 if(!result) {
  std::cerr<<"generation failed: "<<result.error().code<<": "<<result.error().message<<"\n";
  return 1;
 }
 const auto load_seconds=std::chrono::duration<double>(load_end-load_start).count();
 const auto total_seconds=std::chrono::duration<double>(generation_end-generation_start).count();
 const auto ttft_ms=first_token==clock::time_point{}?0.0:
  std::chrono::duration<double,std::milli>(first_token-generation_start).count();
 const auto decode_seconds=first_token==clock::time_point{}?total_seconds:
  std::chrono::duration<double>(generation_end-first_token).count();
 const auto decode_rate=decode_seconds>0.0?
  static_cast<double>(result.value().generated_tokens)/decode_seconds:0.0;
 std::cout<<result.value().text<<"\n\n";
 std::cout<<"model_load_seconds="<<load_seconds<<"\n"
          <<"time_to_first_token_ms="<<ttft_ms<<"\n"
          <<"generation_seconds="<<total_seconds<<"\n"
          <<"threads="<<(thread_count==0?std::thread::hardware_concurrency():thread_count)<<"\n"
          <<"generated_tokens="<<result.value().generated_tokens<<"\n"
          <<"decode_tokens_per_second="<<decode_rate<<"\n";
 return 0;
}
