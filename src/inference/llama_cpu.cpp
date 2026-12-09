#include "blud/inference/llama_cpu.hpp"
#include "blud/inference/kernels.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <string_view>

namespace blud::inference {
namespace {
double numeric(const GgufFile& model,const std::string& key,double fallback) {
 const auto it=model.metadata().find(key); if(it==model.metadata().end()) return fallback;
 if(const auto* v=std::get_if<std::uint64_t>(&it->second)) return static_cast<double>(*v);
 if(const auto* v=std::get_if<std::int64_t>(&it->second)) return static_cast<double>(*v);
 if(const auto* v=std::get_if<double>(&it->second)) return *v;
 return fallback;
}
std::string string_value(const GgufFile& model,const std::string& key) {
 const auto it=model.metadata().find(key);
 if(it==model.metadata().end()) return {};
 if(const auto* value=std::get_if<std::string>(&it->second)) return *value;
 return {};
}
Result<std::vector<float>> require_tensor(const GgufFile& model,const std::string& name,
 const std::vector<std::uint64_t>& expected) {
 const auto* info=model.tensor(name);
 if(!info) return Result<std::vector<float>>::failure("model_tensor_missing","Required tensor missing: "+name);
 if(info->dimensions!=expected)
  return Result<std::vector<float>>::failure("model_tensor_shape","Unexpected dimensions for tensor: "+name);
 return model.tensor_f32(name);
}
std::string layer_name(std::size_t layer,std::string_view suffix) {
 return "blk."+std::to_string(layer)+"."+std::string(suffix);
}
}
Result<std::shared_ptr<LlamaCpuProvider>> LlamaCpuProvider::load(
 const std::filesystem::path& path,SamplingConfig sampling) {
 auto model=GgufFile::open(path);
 if(!model) return Result<std::shared_ptr<LlamaCpuProvider>>::failure(model.error().code,model.error().message);
 auto provider=std::shared_ptr<LlamaCpuProvider>(new LlamaCpuProvider());
 auto initialized=provider->initialize(model.value(),sampling);
 if(!initialized) return Result<std::shared_ptr<LlamaCpuProvider>>::failure(initialized.error().code,initialized.error().message);
 return Result<std::shared_ptr<LlamaCpuProvider>>::success(std::move(provider));
}
Result<void> LlamaCpuProvider::initialize(const GgufFile& model,SamplingConfig sampling) {
 if(string_value(model,"general.architecture")!="llama")
  return Result<void>::failure("model_architecture_unsupported","This backend currently supports GGUF models with general.architecture=llama");
 auto tokenizer=SentencePieceTokenizer::from_gguf(model);
 if(!tokenizer) return Result<void>::failure(tokenizer.error().code,tokenizer.error().message);
 tokenizer_=tokenizer.take_value();
 config_.vocabulary_size=static_cast<std::size_t>(tokenizer_.vocabulary_size());
 config_.context_length=static_cast<std::size_t>(numeric(model,"llama.context_length",0));
 config_.embedding_length=static_cast<std::size_t>(numeric(model,"llama.embedding_length",0));
 config_.block_count=static_cast<std::size_t>(numeric(model,"llama.block_count",0));
 config_.feed_forward_length=static_cast<std::size_t>(numeric(model,"llama.feed_forward_length",0));
 config_.attention_head_count=static_cast<std::size_t>(numeric(model,"llama.attention.head_count",0));
 config_.attention_head_count_kv=static_cast<std::size_t>(numeric(model,"llama.attention.head_count_kv",config_.attention_head_count));
 config_.rope_frequency_base=static_cast<float>(numeric(model,"llama.rope.freq_base",10000.0));
 config_.rms_norm_epsilon=static_cast<float>(numeric(model,"llama.attention.layer_norm_rms_epsilon",1.0e-5));
 if(config_.context_length==0||config_.embedding_length==0||config_.block_count==0||
    config_.feed_forward_length==0||config_.attention_head_count==0||config_.attention_head_count_kv==0||
    config_.embedding_length%config_.attention_head_count!=0||
    config_.attention_head_count%config_.attention_head_count_kv!=0||
    !(config_.rope_frequency_base>0.0f)||!(config_.rms_norm_epsilon>0.0f))
  return Result<void>::failure("model_config_invalid","Required Llama dimensions or normalization settings are invalid");
 const auto dim=config_.embedding_length,ff=config_.feed_forward_length;
 const auto kv_dim=(dim/config_.attention_head_count)*config_.attention_head_count_kv;
 auto embeddings=require_tensor(model,"token_embd.weight",{dim,config_.vocabulary_size});
 if(!embeddings) return Result<void>::failure(embeddings.error().code,embeddings.error().message);
 token_embeddings_=embeddings.take_value();
 auto output_norm=require_tensor(model,"output_norm.weight",{dim});
 if(!output_norm) return Result<void>::failure(output_norm.error().code,output_norm.error().message);
 output_norm_=output_norm.take_value();
 if(model.tensor("output.weight")) {
  auto output=require_tensor(model,"output.weight",{dim,config_.vocabulary_size});
  if(!output) return Result<void>::failure(output.error().code,output.error().message);
  output_weights_=output.take_value();
 } else output_weights_=token_embeddings_;
 layers_.reserve(config_.block_count);
 for(std::size_t i=0;i<config_.block_count;++i) {
  LayerWeights layer;
  const auto load=[&](std::string_view suffix,const std::vector<std::uint64_t>& shape,std::vector<float>& target)->Result<void> {
   auto values=require_tensor(model,layer_name(i,suffix),shape);
   if(!values) return Result<void>::failure(values.error().code,values.error().message);
   target=values.take_value(); return Result<void>::success();
  };
  for(auto result:{
   load("attn_norm.weight",{dim},layer.attention_norm),
   load("attn_q.weight",{dim,dim},layer.query),
   load("attn_k.weight",{dim,kv_dim},layer.key),
   load("attn_v.weight",{dim,kv_dim},layer.value),
   load("attn_output.weight",{dim,dim},layer.attention_output),
   load("ffn_norm.weight",{dim},layer.ffn_norm),
   load("ffn_gate.weight",{dim,ff},layer.ffn_gate),
   load("ffn_up.weight",{dim,ff},layer.ffn_up),
   load("ffn_down.weight",{ff,dim},layer.ffn_down)
  }) if(!result) return result;
  layers_.push_back(std::move(layer));
 }
 sampling_=sampling;
 return Result<void>::success();
}
Result<std::vector<float>> LlamaCpuProvider::project(const std::vector<float>& weights,
 std::size_t output_size,std::size_t input_size,const std::vector<float>& input) const {
 if(input.size()!=input_size||weights.size()!=output_size*input_size)
  return Result<std::vector<float>>::failure("inference_shape","Projection matrix shape does not match input");
 std::vector<float> output(output_size,0.0f);
 for(std::size_t row=0;row<output_size;++row) {
  const auto* w=weights.data()+row*input_size;
  double sum=0.0;
  for(std::size_t col=0;col<input_size;++col) sum+=static_cast<double>(w[col])*input[col];
  output[row]=static_cast<float>(sum);
 }
 return Result<std::vector<float>>::success(std::move(output));
}
Result<std::vector<float>> LlamaCpuProvider::forward(std::int32_t token,std::size_t position,
 std::vector<LayerCache>& cache) const {
 const auto dim=config_.embedding_length,head_dim=dim/config_.attention_head_count,ff=config_.feed_forward_length;
 const auto kv_heads=config_.attention_head_count_kv,kv_dim=head_dim*kv_heads;
 if(token<0||static_cast<std::size_t>(token)>=config_.vocabulary_size||position>=config_.context_length||cache.size()!=layers_.size())
  return Result<std::vector<float>>::failure("inference_input","Token, position or cache is outside model limits");
 std::vector<float> x(dim);
 std::copy_n(token_embeddings_.data()+static_cast<std::size_t>(token)*dim,dim,x.data());
 for(std::size_t li=0;li<layers_.size();++li) {
  const auto& w=layers_[li]; auto& memory=cache[li];
  auto normalized=CpuKernels::rms_norm(x,w.attention_norm,config_.rms_norm_epsilon);
  if(!normalized) return Result<std::vector<float>>::failure(normalized.error().code,normalized.error().message);
  auto q=project(w.query,dim,dim,normalized.value());
  auto k=project(w.key,kv_dim,dim,normalized.value());
  auto v=project(w.value,kv_dim,dim,normalized.value());
  if(!q||!k||!v) return Result<std::vector<float>>::failure("inference_projection","Attention projection failed");
  auto qr=CpuKernels::rope(q.value(),config_.attention_head_count,head_dim,position,config_.rope_frequency_base);
  auto kr=CpuKernels::rope(k.value(),kv_heads,head_dim,position,config_.rope_frequency_base);
  if(!qr||!kr) return Result<std::vector<float>>::failure("inference_rope","Rotary embedding failed");
  memory.keys.insert(memory.keys.end(),k.value().begin(),k.value().end());
  memory.values.insert(memory.values.end(),v.value().begin(),v.value().end());
  std::vector<float> attended(dim,0.0f);
  std::vector<float> scores(position+1);
  const auto group=config_.attention_head_count/kv_heads;
  const float scale=1.0f/std::sqrt(static_cast<float>(head_dim));
  for(std::size_t head=0;head<config_.attention_head_count;++head) {
   const auto kv_head=head/group;
   for(std::size_t t=0;t<=position;++t) {
    const auto* key=memory.keys.data()+t*kv_dim+kv_head*head_dim;
    double dot=0.0;
    for(std::size_t d=0;d<head_dim;++d) dot+=static_cast<double>(q.value()[head*head_dim+d])*key[d];
    scores[t]=static_cast<float>(dot)*scale;
   }
   auto normalized_scores=CpuKernels::softmax(scores);
   if(!normalized_scores) return Result<std::vector<float>>::failure(normalized_scores.error().code,normalized_scores.error().message);
   for(std::size_t t=0;t<=position;++t) {
    const auto* value=memory.values.data()+t*kv_dim+kv_head*head_dim;
    for(std::size_t d=0;d<head_dim;++d) attended[head*head_dim+d]+=scores[t]*value[d];
   }
  }
  auto attention=project(w.attention_output,dim,dim,attended);
  if(!attention) return attention;
  auto residual=CpuKernels::add_in_place(x,attention.value());
  if(!residual) return Result<std::vector<float>>::failure(residual.error().code,residual.error().message);
  auto ffn_input=CpuKernels::rms_norm(x,w.ffn_norm,config_.rms_norm_epsilon);
  if(!ffn_input) return Result<std::vector<float>>::failure(ffn_input.error().code,ffn_input.error().message);
  auto gate=project(w.ffn_gate,ff,dim,ffn_input.value());
  auto up=project(w.ffn_up,ff,dim,ffn_input.value());
  if(!gate||!up) return Result<std::vector<float>>::failure("inference_ffn_projection","Feed-forward projection failed");
  auto activation=CpuKernels::silu(gate.value());
  if(!activation) return Result<std::vector<float>>::failure(activation.error().code,activation.error().message);
  auto product=CpuKernels::multiply_in_place(gate.value(),up.value());
  if(!product) return Result<std::vector<float>>::failure(product.error().code,product.error().message);
  auto down=project(w.ffn_down,dim,ff,gate.value());
  if(!down) return down;
  auto ffn_residual=CpuKernels::add_in_place(x,down.value());
  if(!ffn_residual) return Result<std::vector<float>>::failure(ffn_residual.error().code,ffn_residual.error().message);
 }
 auto final_norm=CpuKernels::rms_norm(x,output_norm_,config_.rms_norm_epsilon);
 if(!final_norm) return Result<std::vector<float>>::failure(final_norm.error().code,final_norm.error().message);
 return project(output_weights_,config_.vocabulary_size,dim,final_norm.value());
}
Result<GenerationResponse> LlamaCpuProvider::generate(const GenerationRequest& request) {
 if(request.messages.empty()||request.max_tokens==0)
  return Result<GenerationResponse>::failure("generation_request_invalid","At least one message and a positive token limit are required");
 std::ostringstream prompt;
 for(const auto& message:request.messages) {
  switch(message.role) {
   case MessageRole::system: prompt<<"system\n"; break;
   case MessageRole::user: prompt<<"user\n"; break;
   case MessageRole::assistant: prompt<<"assistant\n"; break;
   case MessageRole::tool: prompt<<"tool "<<message.name<<"\n"; break;
  }
  prompt<<message.content<<"\n";
 }
 prompt<<"assistant\n";
 auto encoded=tokenizer_.encode(prompt.str(),true);
 if(!encoded) return Result<GenerationResponse>::failure(encoded.error().code,encoded.error().message);
 if(encoded.value().size()>=config_.context_length)
  return Result<GenerationResponse>::failure("context_length_exceeded","Prompt fills or exceeds the model context window");
 std::vector<LayerCache> cache(layers_.size());
 std::vector<float> logits;
 for(std::size_t i=0;i<encoded.value().size();++i) {
  auto result=forward(encoded.value()[i],i,cache);
  if(!result) return Result<GenerationResponse>::failure(result.error().code,result.error().message);
  logits=result.take_value();
 }
 SamplingConfig sampling=sampling_;
 sampling.temperature=static_cast<float>(request.temperature);
 Sampler sampler(sampling);
 std::vector<std::int32_t> generated;
 const auto limit=std::min<std::size_t>(request.max_tokens,config_.context_length-encoded.value().size());
 for(std::size_t i=0;i<limit;++i) {
  auto next=sampler.sample(logits,generated);
  if(!next) return Result<GenerationResponse>::failure(next.error().code,next.error().message);
  if(next.value()==tokenizer_.eos_id()) break;
  generated.push_back(next.value());
  auto result=forward(next.value(),encoded.value().size()+i,cache);
  if(!result) return Result<GenerationResponse>::failure(result.error().code,result.error().message);
  logits=result.take_value();
 }
 auto decoded=tokenizer_.decode(generated);
 if(!decoded) return Result<GenerationResponse>::failure(decoded.error().code,decoded.error().message);
 return Result<GenerationResponse>::success({decoded.take_value(),{},true});
}
} // namespace blud::inference
