#include <blud/inference/gguf.hpp>
#include <blud/inference/llama_cpu.hpp>
#include <cassert>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

int main(int argc,char** argv) {
 if(argc<2) {
  std::cerr<<"usage: blud_real_model_tests <model.gguf> [model.gguf ...]\n";
  return 2;
 }
 for(int arg=1;arg<argc;++arg) {
  const std::filesystem::path model_path(argv[arg]);
  if(!std::filesystem::exists(model_path)||std::filesystem::file_size(model_path)<10U*1024U*1024U) {
   std::cerr<<"missing or truncated real checkpoint: "<<model_path<<"\n";
   return 1;
  }
  auto gguf=blud::inference::GgufFile::open(model_path);
  if(!gguf) {
   std::cerr<<"real GGUF parse failed: "<<gguf.error().code<<": "<<gguf.error().message<<"\n";
   return 1;
  }
  const auto* matrix=gguf.value().tensor("blk.0.attn_q.weight");
  if(!matrix||matrix->dimensions.size()!=2||matrix->dimensions[0]!=288||matrix->dimensions[1]!=288) {
   std::cerr<<"real checkpoint has unexpected attention projection shape\n";
   return 1;
  }
  std::vector<float> input(static_cast<std::size_t>(matrix->dimensions[0]));
  for(std::size_t i=0;i<input.size();++i) input[i]=std::sin(static_cast<float>(i+1))*0.01f;
  auto decoded=gguf.value().tensor_f32("blk.0.attn_q.weight");
  auto direct=gguf.value().tensor_matvec("blk.0.attn_q.weight",input);
  if(!decoded||!direct) {
   std::cerr<<"real tensor decode/matvec failed\n";
   return 1;
  }
  for(std::size_t row=0;row<direct.value().size();++row) {
   double reference=0.0;
   for(std::size_t col=0;col<input.size();++col)
    reference+=static_cast<double>(decoded.value()[row*input.size()+col])*input[col];
   if(std::abs(static_cast<double>(direct.value()[row])-reference)>1.0e-4) {
    std::cerr<<"direct quantized matvec differs from decoded reference at row "<<row<<"\n";
    return 1;
   }
  }
  auto embedding=gguf.value().tensor_row("token_embd.weight",0);
  auto all_embeddings=gguf.value().tensor_f32("token_embd.weight");
  if(!embedding||!all_embeddings||embedding.value().size()!=288) {
   std::cerr<<"real embedding row decode failed\n";
   return 1;
  }
  for(std::size_t i=0;i<embedding.value().size();++i)
   if(std::abs(embedding.value()[i]-all_embeddings.value()[i])>1.0e-5f) {
    std::cerr<<"direct embedding row differs from decoded reference\n";
    return 1;
   }

  auto provider=blud::inference::LlamaCpuProvider::load(model_path);
  if(!provider) {
   std::cerr<<"real model load failed: "<<provider.error().code<<": "<<provider.error().message<<"\n";
   return 1;
  }
  const auto& config=provider.value()->config();
  if(config.embedding_length!=288||config.block_count!=6||
     config.feed_forward_length!=768||config.attention_head_count!=6||
     config.vocabulary_size!=32000) {
   std::cerr<<"real model configuration differs from the pinned checkpoint\n";
   return 1;
  }
  blud::GenerationRequest request;
  request.messages.push_back({blud::MessageRole::user,
   "Once upon a time, there was a little girl named Lily.",{}, {}, {}});
  request.max_tokens=24;
  request.temperature=0.0;
  std::size_t partial_count=0;
  std::string last_partial;
  request.on_partial=[&](std::string_view text) { ++partial_count; last_partial=std::string(text); };
  auto generated=provider.value()->generate(request);
  if(!generated||generated.value().text.empty()) {
   if(!generated) std::cerr<<"real checkpoint generation failed: "<<generated.error().code<<": "<<generated.error().message<<"\n";
   else std::cerr<<"real checkpoint produced no text for the integration prompt\n";
   return 1;
  }
  if(partial_count==0||last_partial!=generated.value().text) {
   std::cerr<<"streaming callback did not deliver the final cumulative text\\n";
   return 1;
  }
  if(arg==1) {
   blud::GenerationRequest cancel_request;
   cancel_request.messages=request.messages;
   cancel_request.max_tokens=24;
   cancel_request.temperature=0.0;
   std::size_t emitted=0;
   cancel_request.cancelled=[&] { return emitted>0; };
   cancel_request.on_partial=[&](std::string_view) { ++emitted; };
   auto cancelled=provider.value()->generate(cancel_request);
   if(cancelled||cancelled.error().code!="generation_cancelled"||emitted==0) {
    std::cerr<<"generation cancellation was not honored inside decoding\\n";
    return 1;
   }
  }
  std::cout<<"model="<<model_path.filename().string()
           <<" embedding="<<config.embedding_length
           <<" layers="<<config.block_count
           <<" vocab="<<config.vocabulary_size
           <<" generated_bytes="<<generated.value().text.size()<<"\n";
  std::cout<<generated.value().text<<"\n";
 }
 return 0;
}
