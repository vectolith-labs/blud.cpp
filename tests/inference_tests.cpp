#include <blud/inference/gguf.hpp>
#include <blud/inference/kernels.hpp>
#include <blud/inference/tokenizer.hpp>
#include <blud/inference/sampler.hpp>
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
void make_gguf(const std::filesystem::path& path) {
 std::ofstream out(path,std::ios::binary|std::ios::trunc);
 put<std::uint32_t>(out,0x46554747U); put<std::uint32_t>(out,3);
 put<std::uint64_t>(out,1); put<std::uint64_t>(out,2);
 put_string(out,"general.alignment"); put<std::uint32_t>(out,4); put<std::uint32_t>(out,32);
 put_string(out,"tokenizer.ggml.tokens"); put<std::uint32_t>(out,9);
 put<std::uint32_t>(out,8); put<std::uint64_t>(out,3);
 put_string(out,"<unk>"); put_string(out,"▁"); put_string(out,"hello");
 put_string(out,"test.weight"); put<std::uint32_t>(out,1);
 put<std::uint64_t>(out,2); put<std::uint32_t>(out,0); put<std::uint64_t>(out,0);
 const auto position=static_cast<std::size_t>(out.tellp());
 const auto aligned=(position+31U)&~std::size_t{31U};
 for(std::size_t i=position;i<aligned;++i) out.put('\0');
 put<float>(out,1.25f); put<float>(out,-2.5f);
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

 const auto file=std::filesystem::temp_directory_path()/"blud-inference-fixture.gguf";
 make_gguf(file);
 auto model=blud::inference::GgufFile::open(file);
 assert(model && model.value().version()==3 && model.value().alignment()==32);
 const auto* tensor=model.value().tensor("test.weight");
 assert(tensor && tensor->element_count()==2 && tensor->byte_size==8);
 auto weights=model.value().tensor_f32("test.weight");
 assert(weights && std::abs(weights.value()[0]-1.25f)<1e-6f);
 assert(std::abs(weights.value()[1]+2.5f)<1e-6f);
 const auto* tokens=model.value().array("tokenizer.ggml.tokens");
 assert(tokens && tokens->size()==3);
 assert(std::get<std::string>((*tokens)[2])=="hello");
 auto tokenizer=blud::inference::SentencePieceTokenizer::from_gguf(model.value());
 assert(tokenizer);
 auto encoded=tokenizer.value().encode("hello",false);
 assert(encoded && encoded.value().size()==2 && encoded.value()[0]==1 && encoded.value()[1]==2);
 auto decoded=tokenizer.value().decode(encoded.value());
 assert(decoded && decoded.value()=="hello");
 std::filesystem::remove(file);
 return 0;
}
