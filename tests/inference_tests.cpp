#include <blud/inference/gguf.hpp>
#include <blud/inference/kernels.hpp>
#include <blud/inference/llama_cpu.hpp>
#include <blud/inference/sampler.hpp>
#include <blud/inference/tokenizer.hpp>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {
template<class T> void put(std::ofstream& out,T value) {
 out.write(reinterpret_cast<const char*>(&value),sizeof(T));
}
void put_string(std::ofstream& out,const std::string& value) {
 put<std::uint64_t>(out,value.size()); out.write(value.data(),static_cast<std::streamsize>(value.size()));
}
struct Tensor { std::string name; std::vector<std::uint64_t> dims; std::vector<float> values; std::uint64_t offset{}; };
void meta_string(std::ofstream& out,const std::string& key,const std::string& value) {
 put_string(out,key); put<std::uint32_t>(out,8); put_string(out,value);
}
void meta_u32(std::ofstream& out,const std::string& key,std::uint32_t value) {
 put_string(out,key); put<std::uint32_t>(out,4); put<std::uint32_t>(out,value);
}
void make_q5_gguf(const std::filesystem::path& path) {
 std::ofstream out(path,std::ios::binary|std::ios::trunc);
 put<std::uint32_t>(out,0x46554747U); put<std::uint32_t>(out,3);
 put<std::uint64_t>(out,1); put<std::uint64_t>(out,0);
 put_string(out,"q5.weight"); put<std::uint32_t>(out,1);
 put<std::uint64_t>(out,32); put<std::uint32_t>(out,6); put<std::uint64_t>(out,0);
 const auto current=static_cast<std::uint64_t>(out.tellp());
 const auto data_start=(current+31U)&~std::uint64_t{31U};
 for(auto p=current;p<data_start;++p) out.put('\\0');
 // Q5_0 block: d=1, qh bits set for elements 0 and 8,
 // all low nibbles zero. Correctly decoded values are 0 at 0/8, -16 elsewhere.
 const std::array<unsigned char,22> block{
  0x00,0x3c, 0x01,0x01,0x00,0x00,
  0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,
  0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00
 };
 out.write(reinterpret_cast<const char*>(block.data()),static_cast<std::streamsize>(block.size()));
}
void make_gguf(const std::filesystem::path& path) {
 constexpr std::size_t dim=2,vocab=4,ff=2;
 std::vector<Tensor> tensors;
 tensors.push_back({"token_embd.weight",{dim,vocab},{1,0,0,0,0,0,0,0}});
 tensors.push_back({"output_norm.weight",{dim},{1,1}});
 tensors.push_back({"output.weight",{dim,vocab},{0,0,0,0,0,0,1,0}});
 tensors.push_back({"blk.0.attn_norm.weight",{dim},{1,1}});
 tensors.push_back({"blk.0.attn_q.weight",{dim,dim},{0,0,0,0}});
 tensors.push_back({"blk.0.attn_k.weight",{dim,dim},{0,0,0,0}});
 tensors.push_back({"blk.0.attn_v.weight",{dim,dim},{0,0,0,0}});
 tensors.push_back({"blk.0.attn_output.weight",{dim,dim},{0,0,0,0}});
 tensors.push_back({"blk.0.ffn_norm.weight",{dim},{1,1}});
 tensors.push_back({"blk.0.ffn_gate.weight",{dim,ff},{0,0,0,0}});
 tensors.push_back({"blk.0.ffn_up.weight",{dim,ff},{0,0,0,0}});
 tensors.push_back({"blk.0.ffn_down.weight",{ff,dim},{0,0,0,0}});
 std::uint64_t data_cursor=0;
 for(auto& t:tensors) {
  data_cursor=(data_cursor+31U)&~std::uint64_t{31U};
  t.offset=data_cursor; data_cursor+=t.values.size()*sizeof(float);
 }
 std::ofstream out(path,std::ios::binary|std::ios::trunc);
 put<std::uint32_t>(out,0x46554747U); put<std::uint32_t>(out,3);
 put<std::uint64_t>(out,tensors.size()); put<std::uint64_t>(out,10);
 meta_string(out,"general.architecture","llama");
 meta_u32(out,"llama.context_length",128);
 meta_u32(out,"llama.embedding_length",dim);
 meta_u32(out,"llama.block_count",1);
 meta_u32(out,"llama.feed_forward_length",ff);
 meta_u32(out,"llama.attention.head_count",1);
 meta_u32(out,"llama.attention.head_count_kv",1);
 put_string(out,"tokenizer.ggml.tokens"); put<std::uint32_t>(out,9);
 put<std::uint32_t>(out,8); put<std::uint64_t>(out,vocab);
 put_string(out,"<unk>"); put_string(out,"<s>"); put_string(out,"</s>"); put_string(out,"x");
 meta_u32(out,"tokenizer.ggml.bos_token_id",1);
 meta_u32(out,"tokenizer.ggml.eos_token_id",2);
 for(const auto& t:tensors) {
  put_string(out,t.name); put<std::uint32_t>(out,static_cast<std::uint32_t>(t.dims.size()));
  for(auto d:t.dims) put<std::uint64_t>(out,d);
  put<std::uint32_t>(out,0); put<std::uint64_t>(out,t.offset);
 }
 const auto current=static_cast<std::uint64_t>(out.tellp());
 const auto data_start=(current+31U)&~std::uint64_t{31U};
 for(auto p=current;p<data_start;++p) out.put('\0');
 for(const auto& t:tensors) {
  const auto target=data_start+t.offset;
  const auto now=static_cast<std::uint64_t>(out.tellp());
  for(auto p=now;p<target;++p) out.put('\0');
  out.write(reinterpret_cast<const char*>(t.values.data()),static_cast<std::streamsize>(t.values.size()*sizeof(float)));
 }
}
}
int main() {
 using blud::inference::CpuKernels;
 const std::array<float,6> a{1,2,3,4,5,6};
 const std::array<float,6> b{7,8,9,10,11,12};
 auto product=CpuKernels::matmul(a,2,3,b,2);
 assert(product && product.value().size()==4);
 assert(std::abs(product.value()[0]-58.0f)<1e-5f);
 assert(std::abs(product.value()[1]-64.0f)<1e-5f);
 assert(std::abs(product.value()[2]-139.0f)<1e-5f);
 assert(std::abs(product.value()[3]-154.0f)<1e-5f);
 std::array<float,3> probabilities{1,2,3};
 assert(CpuKernels::softmax(probabilities));
 assert(std::abs(probabilities[0]+probabilities[1]+probabilities[2]-1.0f)<1e-5f);
 std::array<float,4> vector{1,2,3,4}, scale{1,1,1,1};
 auto normalized=CpuKernels::rms_norm(vector,scale);
 assert(normalized && normalized.value().size()==4);
 assert(CpuKernels::silu(vector));
 assert(CpuKernels::rope(vector,1,4,2));
 auto best=CpuKernels::argmax(std::array<float,3>{-1,4,2});
 assert(best && best.value()==1);
 assert(!CpuKernels::matmul(a,2,2,b,2));
 blud::inference::Sampler greedy({.temperature=0.0f});
 auto chosen=greedy.sample(std::array<float,4>{-1.0f,0.2f,4.0f,1.0f});
 assert(chosen && chosen.value()==2);
 blud::inference::Sampler topk({.temperature=1.0f,.top_k=1,.top_p=1.0f,.seed=7});
 auto restricted=topk.sample(std::array<float,4>{-1.0f,0.2f,4.0f,1.0f});
 assert(restricted && restricted.value()==2);
 assert(!greedy.sample(std::array<float,0>{}));

 const auto q5_file=std::filesystem::temp_directory_path()/"blud-q5-fixture.gguf";
 make_q5_gguf(q5_file);
 auto q5_model=blud::inference::GgufFile::open(q5_file);
 assert(q5_model);
 auto q5_values=q5_model.value().tensor_f32("q5.weight");
 assert(q5_values && q5_values.value().size()==32);
 assert(std::abs(q5_values.value()[0])<1e-6f);
 assert(std::abs(q5_values.value()[8])<1e-6f);
 assert(std::abs(q5_values.value()[9]+16.0f)<1e-6f);
 std::filesystem::remove(q5_file);

 const auto file=std::filesystem::temp_directory_path()/"blud-inference-fixture.gguf";
 make_gguf(file);
 auto model=blud::inference::GgufFile::open(file);
 assert(model && model.value().version()==3 && model.value().alignment()==32);
 const auto* tensor=model.value().tensor("test.weight");
 (void)tensor;
 const auto* tokens=model.value().array("tokenizer.ggml.tokens");
 assert(tokens && tokens->size()==4);
 assert(std::get<std::string>((*tokens)[3])=="x");
 auto tokenizer=blud::inference::SentencePieceTokenizer::from_gguf(model.value());
 assert(tokenizer);
 auto encoded=tokenizer.value().encode("hello",false);
 assert(encoded && encoded.value().size()>0);
 auto decoded=tokenizer.value().decode(std::array<std::int32_t,1>{3});
 assert(decoded && decoded.value()=="x");
 auto provider=blud::inference::LlamaCpuProvider::load(file);
 assert(provider);
 blud::GenerationRequest request{{blud::Message{blud::MessageRole::user,"x","","",{}}},1,0.0};
 auto generated=provider.value()->generate(request);
 assert(generated && generated.value().text=="x");
 std::filesystem::remove(file);
 return 0;
}
