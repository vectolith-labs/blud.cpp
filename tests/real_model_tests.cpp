#include <blud/inference/gguf.hpp>
#include <blud/inference/cpu_inference.hpp>
#include <cassert>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>
#include <variant>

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
  const auto architecture_entry=gguf.value().metadata().find("general.architecture");
  const auto architecture=architecture_entry!=gguf.value().metadata().end()&&
   std::get_if<std::string>(&architecture_entry->second)?
   *std::get_if<std::string>(&architecture_entry->second):std::string{};
  const auto metadata_number=[&](const char* suffix)->std::uint64_t {
   const auto key=architecture+"."+suffix;
   const auto found=gguf.value().metadata().find(key);
   if(found==gguf.value().metadata().end()) return 0;
   if(const auto* value=std::get_if<std::uint64_t>(&found->second)) return *value;
   if(const auto* value=std::get_if<std::int64_t>(&found->second);value&&*value>0) return static_cast<std::uint64_t>(*value);
   return 0;
  };
  const auto dimension=metadata_number("embedding_length");
  const auto layers=metadata_number("block_count");
  const auto feed_forward=metadata_number("feed_forward_length");
  const auto heads=metadata_number("attention.head_count");
  const auto* vocabulary=gguf.value().array("tokenizer.ggml.tokens");
  const auto* matrix=gguf.value().tensor("blk.0.attn_q.weight");
  if(dimension==0||layers==0||feed_forward==0||heads==0||!vocabulary||
     !matrix||matrix->dimensions.size()!=2||matrix->dimensions[0]!=dimension||matrix->dimensions[1]!=dimension) {
   std::cerr<<"real checkpoint has invalid model dimensions or attention projection shape\n";
   return 1;
  }
  auto tokenizer=blud::inference::SentencePieceTokenizer::from_gguf(gguf.value());
  if(!tokenizer) {
   std::cerr<<"real checkpoint tokenizer load failed: "<<tokenizer.error().code<<": "<<tokenizer.error().message<<"\n";
   return 1;
  }
  constexpr std::string_view round_trip_text="Hello world! 123.";
  auto round_trip_ids=tokenizer.value().encode(round_trip_text,false);
  if(!round_trip_ids) {
   std::cerr<<"real tokenizer failed to encode the round-trip probe\n";
   return 1;
  }
  auto round_trip=tokenizer.value().decode(round_trip_ids.value());
  if(!round_trip||round_trip.value()!=round_trip_text) {
   std::cerr<<"real tokenizer did not round-trip the probe text\n";
   return 1;
  }
  std::vector<float> input(static_cast<std::size_t>(dimension));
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
  if(!embedding||!all_embeddings||embedding.value().size()!=dimension) {
   std::cerr<<"real embedding row decode failed\n";
   return 1;
  }
  for(std::size_t i=0;i<embedding.value().size();++i)
   if(std::abs(embedding.value()[i]-all_embeddings.value()[i])>1.0e-5f) {
    std::cerr<<"direct embedding row differs from decoded reference\n";
    return 1;
   }

  auto provider=blud::inference::BludCpuProvider::load(model_path);
  if(!provider) {
   std::cerr<<"real model load failed: "<<provider.error().code<<": "<<provider.error().message<<"\n";
   return 1;
  }
  const auto& config=provider.value()->config();
  if(config.embedding_length!=dimension||config.block_count!=layers||
     config.feed_forward_length!=feed_forward||config.attention_head_count!=heads||
     config.vocabulary_size!=vocabulary->size()) {
   std::cerr<<"loaded runtime configuration differs from the real GGUF metadata\n";
   return 1;
  }
  blud::GenerationRequest request;
  const auto tokenizer_model=gguf.value().metadata().find("tokenizer.ggml.model");
  const bool byte_bpe=tokenizer_model!=gguf.value().metadata().end()&&
   std::get_if<std::string>(&tokenizer_model->second)&&
   (*std::get_if<std::string>(&tokenizer_model->second)=="gpt2"||
    *std::get_if<std::string>(&tokenizer_model->second)=="bpe"||
    *std::get_if<std::string>(&tokenizer_model->second)=="llama-bpe");
  const bool instruct_model=model_path.filename().string().find("Instruct")!=std::string::npos;
  if(instruct_model) {
   const auto chat_template=gguf.value().metadata().find("tokenizer.chat_template");
   if(chat_template==gguf.value().metadata().end()||
      !std::get_if<std::string>(&chat_template->second)||
      std::get<std::string>(chat_template->second).find("<|im_start|>")==std::string::npos) {
    std::cerr<<"real instruct checkpoint is missing its expected ChatML template metadata\n";
    return 1;
   }
   request.messages.push_back({blud::MessageRole::system,"You are a helpful assistant.",{}, {}, {}});
  }
  request.messages.push_back({blud::MessageRole::user,
   byte_bpe?"The quick brown fox jumps over the lazy dog.":"Once upon a time, there was a little girl named Lily.",{}, {}, {}});
  request.max_tokens=dimension>288?8:24;
  request.temperature=0.0;
  std::size_t partial_count=0;
  std::string last_partial;
  request.on_partial=[&](std::string_view text) { ++partial_count; last_partial=std::string(text); };
  auto generated=provider.value()->generate(request);
  if(!generated||generated.value().text.empty()||generated.value().generated_tokens==0) {
   if(!generated) std::cerr<<"real checkpoint generation failed: "<<generated.error().code<<": "<<generated.error().message<<"\n";
   else std::cerr<<"real checkpoint produced no text for the integration prompt\n";
   return 1;
  }
  if(partial_count==0||last_partial!=generated.value().text) {
   std::cerr<<"streaming callback did not deliver the final cumulative text\n";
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
    std::cerr<<"generation cancellation was not honored inside decoding\n";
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
