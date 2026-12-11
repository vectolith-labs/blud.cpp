#include "blud/inference/cpu_inference.hpp"
#include "blud/inference/kernels.hpp"
#include "blud/tool_protocol.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <string_view>
#include <thread>
#include <utility>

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
Result<void> require_matrix(const GgufFile& model,const std::string& name,
 std::size_t input_size,std::size_t output_size) {
 const auto* info=model.tensor(name);
 if(!info) return Result<void>::failure("model_tensor_missing","Required tensor missing: "+name);
 if(info->dimensions!=std::vector<std::uint64_t>{input_size,output_size})
  return Result<void>::failure("model_tensor_shape","Unexpected matrix dimensions for tensor: "+name);
 return Result<void>::success();
}
std::string layer_name(std::size_t layer,std::string_view suffix) {
 return "blk."+std::to_string(layer)+"."+std::string(suffix);
}
std::string_view role_name(MessageRole role) {
 switch(role) {
  case MessageRole::system: return "system";
  case MessageRole::user: return "user";
  case MessageRole::assistant: return "assistant";
  case MessageRole::tool: return "tool";
 }
 return "user";
}
void append_tool_calls(std::ostringstream& prompt,const std::vector<ToolCall>& calls) {
 for(const auto& call:calls)
  prompt<<"<blud:tool name=\""<<call.name<<"\">\n"<<call.arguments<<"\n</blud:tool>\n";
}
}
Result<std::shared_ptr<BludCpuProvider>> BludCpuProvider::load(
 const std::filesystem::path& path,SamplingConfig sampling) {
 auto model=GgufFile::open(path);
 if(!model) return Result<std::shared_ptr<BludCpuProvider>>::failure(model.error().code,model.error().message);
 auto provider=std::shared_ptr<BludCpuProvider>(new BludCpuProvider());
 provider->model_=std::make_shared<GgufFile>(model.take_value());
 auto initialized=provider->initialize(*provider->model_,sampling);
 if(!initialized) return Result<std::shared_ptr<BludCpuProvider>>::failure(initialized.error().code,initialized.error().message);
 return Result<std::shared_ptr<BludCpuProvider>>::success(std::move(provider));
}
Result<void> BludCpuProvider::initialize(const GgufFile& model,SamplingConfig sampling) {
 architecture_=string_value(model,"general.architecture");
 if(architecture_.empty())
  return Result<void>::failure("model_architecture_missing","GGUF does not declare general.architecture");
 const auto hardware_threads=std::thread::hardware_concurrency();
 config_.thread_count=sampling.cpu_threads==0
     ? (hardware_threads==0?1:hardware_threads)
     : sampling.cpu_threads;
 const auto metadata_key=[&](std::string_view suffix) { return architecture_+"."+std::string(suffix); };
 auto tokenizer=SentencePieceTokenizer::from_gguf(model);
 if(!tokenizer) return Result<void>::failure(tokenizer.error().code,tokenizer.error().message);
 tokenizer_=tokenizer.take_value();
 config_.vocabulary_size=static_cast<std::size_t>(tokenizer_.vocabulary_size());
 chat_template_=string_value(model,"tokenizer.chat_template");
 config_.context_length=static_cast<std::size_t>(numeric(model,metadata_key("context_length"),0));
 config_.sliding_window=static_cast<std::size_t>(numeric(model,metadata_key("attention.sliding_window"),0));
 config_.embedding_length=static_cast<std::size_t>(numeric(model,metadata_key("embedding_length"),0));
 config_.block_count=static_cast<std::size_t>(numeric(model,metadata_key("block_count"),0));
 config_.feed_forward_length=static_cast<std::size_t>(numeric(model,metadata_key("feed_forward_length"),0));
 config_.attention_head_count=static_cast<std::size_t>(numeric(model,metadata_key("attention.head_count"),0));
 config_.attention_head_count_kv=static_cast<std::size_t>(numeric(model,metadata_key("attention.head_count_kv"),config_.attention_head_count));
 config_.rope_frequency_base=static_cast<float>(numeric(model,metadata_key("rope.freq_base"),10000.0));
 config_.rms_norm_epsilon=static_cast<float>(numeric(model,metadata_key("attention.layer_norm_rms_epsilon"),1.0e-5));
 if(config_.context_length==0||config_.embedding_length==0||config_.block_count==0||
    config_.feed_forward_length==0||config_.attention_head_count==0||config_.attention_head_count_kv==0||
    config_.embedding_length%config_.attention_head_count!=0||
    config_.attention_head_count%config_.attention_head_count_kv!=0||
    !(config_.rope_frequency_base>0.0f)||!(config_.rms_norm_epsilon>0.0f))
  return Result<void>::failure("model_config_invalid","Required model dimensions or normalization settings are invalid");
 const auto dim=config_.embedding_length,head_dim=dim/config_.attention_head_count,ff=config_.feed_forward_length;
 const auto kv_dim=(dim/config_.attention_head_count)*config_.attention_head_count_kv;
 auto embedding_check=require_matrix(model,token_embeddings_,dim,config_.vocabulary_size);
 if(!embedding_check) return embedding_check;
 auto output_norm=require_tensor(model,"output_norm.weight",{dim});
 if(!output_norm) return Result<void>::failure(output_norm.error().code,output_norm.error().message);
 output_norm_=output_norm.take_value();
 if(model.tensor("output.weight")) {
  auto output_check=require_matrix(model,output_weights_,dim,config_.vocabulary_size);
  if(!output_check) return output_check;
 } else output_weights_=token_embeddings_;
 layers_.reserve(config_.block_count);
 for(std::size_t i=0;i<config_.block_count;++i) {
  LayerWeights layer;
  const auto load_norm=[&](std::string_view suffix,std::vector<float>& target)->Result<void> {
   auto values=require_tensor(model,layer_name(i,suffix),{dim});
   if(!values) return Result<void>::failure(values.error().code,values.error().message);
   target=values.take_value(); return Result<void>::success();
  };
  const auto load_matrix=[&](std::string_view suffix,std::size_t input,std::size_t output,std::string& target)->Result<void> {
   target=layer_name(i,suffix);
   return require_matrix(model,target,input,output);
  };
  auto result=load_norm("attn_norm.weight",layer.attention_norm); if(!result) return result;
  const auto query_norm_name=layer_name(i,"attn_q_norm.weight");
  const auto key_norm_name=layer_name(i,"attn_k_norm.weight");
  if(model.tensor(query_norm_name)||model.tensor(key_norm_name)) {
   auto q_norm=require_tensor(model,query_norm_name,{head_dim});
   if(!q_norm) return Result<void>::failure(q_norm.error().code,q_norm.error().message);
   layer.query_norm=q_norm.take_value();
   auto k_norm=require_tensor(model,key_norm_name,{head_dim});
   if(!k_norm) return Result<void>::failure(k_norm.error().code,k_norm.error().message);
   layer.key_norm=k_norm.take_value();
  }
  result=load_matrix("attn_q.weight",dim,dim,layer.query); if(!result) return result;
  result=load_matrix("attn_k.weight",dim,kv_dim,layer.key); if(!result) return result;
  result=load_matrix("attn_v.weight",dim,kv_dim,layer.value); if(!result) return result;
  result=load_matrix("attn_output.weight",dim,dim,layer.attention_output); if(!result) return result;
  result=load_norm("ffn_norm.weight",layer.ffn_norm); if(!result) return result;
  result=load_matrix("ffn_gate.weight",dim,ff,layer.ffn_gate); if(!result) return result;
  result=load_matrix("ffn_up.weight",dim,ff,layer.ffn_up); if(!result) return result;
  result=load_matrix("ffn_down.weight",ff,dim,layer.ffn_down); if(!result) return result;
  layers_.push_back(std::move(layer));
 }
 sampling_=sampling;
 return Result<void>::success();
}
Result<std::vector<float>> BludCpuProvider::project(const std::string& tensor_name,
 std::size_t output_size,std::size_t input_size,const std::vector<float>& input) const {
 if(input.size()!=input_size||!model_)
  return Result<std::vector<float>>::failure("inference_shape","Projection matrix shape does not match input");
 auto output=model_->tensor_matvec(tensor_name,input,config_.thread_count);
 if(!output) return output;
 if(output.value().size()!=output_size)
  return Result<std::vector<float>>::failure("inference_shape","Projection output has an unexpected size");
 return output;
}
Result<std::vector<float>> BludCpuProvider::forward(std::int32_t token,std::size_t position,
 std::vector<LayerCache>& cache) const {
 const auto dim=config_.embedding_length,head_dim=dim/config_.attention_head_count,ff=config_.feed_forward_length;
 const auto kv_heads=config_.attention_head_count_kv,kv_dim=head_dim*kv_heads;
 if(token<0||static_cast<std::size_t>(token)>=config_.vocabulary_size||position>=config_.context_length||cache.size()!=layers_.size())
  return Result<std::vector<float>>::failure("inference_input","Token, position or cache is outside model limits");
 auto embedding=model_->tensor_row(token_embeddings_,static_cast<std::size_t>(token));
 if(!embedding) return Result<std::vector<float>>::failure(embedding.error().code,embedding.error().message);
 auto x=embedding.take_value();
 for(std::size_t li=0;li<layers_.size();++li) {
  const auto& w=layers_[li]; auto& memory=cache[li];
  auto normalized=CpuKernels::rms_norm(x,w.attention_norm,config_.rms_norm_epsilon);
  if(!normalized) return Result<std::vector<float>>::failure(normalized.error().code,normalized.error().message);
  auto q=project(w.query,dim,dim,normalized.value());
  auto k=project(w.key,kv_dim,dim,normalized.value());
  auto v=project(w.value,kv_dim,dim,normalized.value());
  if(!q||!k||!v) return Result<std::vector<float>>::failure("inference_projection","Attention projection failed");
  if(!w.query_norm.empty()) {
   for(std::size_t head=0;head<config_.attention_head_count;++head) {
    std::vector<float> q_head(q.value().begin()+static_cast<std::ptrdiff_t>(head*head_dim),q.value().begin()+static_cast<std::ptrdiff_t>((head+1)*head_dim));
    auto normalized_q=CpuKernels::rms_norm(q_head,w.query_norm,config_.rms_norm_epsilon);
    if(!normalized_q) return Result<std::vector<float>>::failure(normalized_q.error().code,normalized_q.error().message);
    std::copy(normalized_q.value().begin(),normalized_q.value().end(),q.value().begin()+static_cast<std::ptrdiff_t>(head*head_dim));
   }
   for(std::size_t head=0;head<kv_heads;++head) {
    std::vector<float> k_head(k.value().begin()+static_cast<std::ptrdiff_t>(head*head_dim),k.value().begin()+static_cast<std::ptrdiff_t>((head+1)*head_dim));
    auto normalized_k=CpuKernels::rms_norm(k_head,w.key_norm,config_.rms_norm_epsilon);
    if(!normalized_k) return Result<std::vector<float>>::failure(normalized_k.error().code,normalized_k.error().message);
    std::copy(normalized_k.value().begin(),normalized_k.value().end(),k.value().begin()+static_cast<std::ptrdiff_t>(head*head_dim));
   }
  }
  auto qr=CpuKernels::rope(q.value(),config_.attention_head_count,head_dim,position,config_.rope_frequency_base);
  auto kr=CpuKernels::rope(k.value(),kv_heads,head_dim,position,config_.rope_frequency_base);
  if(!qr||!kr) return Result<std::vector<float>>::failure("inference_rope","Rotary embedding failed");
  memory.keys.insert(memory.keys.end(),k.value().begin(),k.value().end());
  memory.values.insert(memory.values.end(),v.value().begin(),v.value().end());
  if(config_.sliding_window>0) {
   const auto cached_tokens=memory.keys.size()/kv_dim;
   if(cached_tokens>config_.sliding_window) {
    const auto remove_tokens=cached_tokens-config_.sliding_window;
    const auto remove_values=remove_tokens*kv_dim;
    memory.keys.erase(memory.keys.begin(),memory.keys.begin()+static_cast<std::ptrdiff_t>(remove_values));
    memory.values.erase(memory.values.begin(),memory.values.begin()+static_cast<std::ptrdiff_t>(remove_values));
    memory.first_position+=remove_tokens;
   }
  }
  std::vector<float> attended(dim,0.0f);
  const auto first_key=memory.first_position;
  std::vector<float> scores(position+1-first_key);
  const auto group=config_.attention_head_count/kv_heads;
  const float scale=1.0f/std::sqrt(static_cast<float>(head_dim));
  for(std::size_t head=0;head<config_.attention_head_count;++head) {
   const auto kv_head=head/group;
   for(std::size_t t=first_key;t<=position;++t) {
    const auto* key=memory.keys.data()+(t-memory.first_position)*kv_dim+kv_head*head_dim;
    double dot=0.0;
    for(std::size_t d=0;d<head_dim;++d) dot+=static_cast<double>(q.value()[head*head_dim+d])*key[d];
    scores[t-first_key]=static_cast<float>(dot)*scale;
   }
   auto normalized_scores=CpuKernels::softmax(scores);
   if(!normalized_scores) return Result<std::vector<float>>::failure(normalized_scores.error().code,normalized_scores.error().message);
   for(std::size_t t=first_key;t<=position;++t) {
    const auto* value=memory.values.data()+(t-memory.first_position)*kv_dim+kv_head*head_dim;
    for(std::size_t d=0;d<head_dim;++d) attended[head*head_dim+d]+=scores[t-first_key]*value[d];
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
Result<GenerationResponse> BludCpuProvider::generate(const GenerationRequest& request) {
 if(request.messages.empty()||request.max_tokens==0)
  return Result<GenerationResponse>::failure("generation_request_invalid","At least one message and a positive token limit are required");
 const auto check_cancelled=[&]() -> Result<void> {
  try {
   if(request.cancelled&&request.cancelled())
    return Result<void>::failure("generation_cancelled","Generation was cancelled");
  } catch(const std::exception& error) {
   return Result<void>::failure("cancellation_callback_exception",error.what());
  } catch(...) {
   return Result<void>::failure("cancellation_callback_exception","Cancellation callback threw a non-standard exception");
  }
  return Result<void>::success();
 };
 auto cancellation=check_cancelled();
 if(!cancellation) return Result<GenerationResponse>::failure(cancellation.error().code,cancellation.error().message);
 auto trim_stop=[&](std::string text) {
  std::size_t cut=std::string::npos;
  for(const auto& stop:request.stop_sequences) {
   if(stop.empty()) continue;
   const auto found=text.find(stop);
   if(found!=std::string::npos) cut=std::min(cut,found);
  }
  const bool stopped=cut!=std::string::npos;
  if(stopped) text.resize(cut);
  return std::pair<std::string,bool>{std::move(text),stopped};
 };
 std::ostringstream prompt;
 bool add_bos=true;
 if(chat_template_.find("[INST]")!=std::string::npos&&chat_template_.find("[/INST]")!=std::string::npos) {
  // Mistral instruction format: system context is folded into the first user turn.
  std::string system_context;
  for(const auto& message:request.messages) {
   if(message.role==MessageRole::system) {
    if(!system_context.empty()) system_context+="\n";
    system_context+=message.content;
   } else if(message.role==MessageRole::user) {
    prompt<<"[INST] ";
    if(!system_context.empty()) prompt<<system_context<<"\n\n";
    prompt<<message.content<<" [/INST]";
    system_context.clear();
   } else if(message.role==MessageRole::assistant) {
    prompt<<" "<<message.content;
    if(!message.tool_calls.empty()) append_tool_calls(prompt,message.tool_calls);
    prompt<<"\n";
   } else {
    prompt<<"\nTool result: "<<message.content<<"\n";
   }
  }
 } else if(chat_template_.find("<|im_start|>")!=std::string::npos&&
    chat_template_.find("<|im_end|>")!=std::string::npos) {
  // ChatML-compatible templates (including SmolLM2) use explicit message tokens.
  for(const auto& message:request.messages) {
   prompt<<"<|im_start|>"<<role_name(message.role)<<"\n"<<message.content;
   if(!message.tool_calls.empty()) append_tool_calls(prompt,message.tool_calls);
   prompt<<"<|im_end|>\n";
  }
  prompt<<"<|im_start|>assistant\n";
  add_bos=false;
 } else if(chat_template_.find("<|start_header_id|>")!=std::string::npos&&
           chat_template_.find("<|eot_id|>")!=std::string::npos) {
  // Llama 3 header/end-of-turn format.
  prompt<<"<|begin_of_text|>";
  for(const auto& message:request.messages) {
   prompt<<"<|start_header_id|>"<<role_name(message.role)<<"<|end_header_id|>\n\n"<<message.content;
   if(!message.tool_calls.empty()) append_tool_calls(prompt,message.tool_calls);
   prompt<<"<|eot_id|>";
  }
  prompt<<"<|start_header_id|>assistant<|end_header_id|>\n\n";
  add_bos=false;
 } else {
  // Base Llama checkpoints expect a completion prefix, not invented role labels.
  for(std::size_t i=0;i<request.messages.size();++i) {
   if(i!=0) prompt<<"\n";
   prompt<<request.messages[i].content;
  }
 }
 auto encoded=tokenizer_.encode(prompt.str(),add_bos);
 if(!encoded) return Result<GenerationResponse>::failure(encoded.error().code,encoded.error().message);
 if(encoded.value().size()>=config_.context_length)
  return Result<GenerationResponse>::failure("context_length_exceeded","Prompt fills or exceeds the model context window");
 std::vector<LayerCache> cache(layers_.size());
 std::vector<float> logits;
 for(std::size_t i=0;i<encoded.value().size();++i) {
  cancellation=check_cancelled();
  if(!cancellation) return Result<GenerationResponse>::failure(cancellation.error().code,cancellation.error().message);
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
  cancellation=check_cancelled();
  if(!cancellation) return Result<GenerationResponse>::failure(cancellation.error().code,cancellation.error().message);
  auto next=sampler.sample(logits,generated);
  if(!next) return Result<GenerationResponse>::failure(next.error().code,next.error().message);
  if(next.value()==tokenizer_.eos_id()) break;
  generated.push_back(next.value());
  auto partial=tokenizer_.decode(generated);
  if(!partial) return Result<GenerationResponse>::failure(partial.error().code,partial.error().message);
  auto trimmed=trim_stop(partial.value());
  if(request.on_partial) {
   try {
    request.on_partial(trimmed.first);
   } catch(const std::exception& error) {
    return Result<GenerationResponse>::failure("stream_callback_exception",error.what());
   } catch(...) {
    return Result<GenerationResponse>::failure("stream_callback_exception","Streaming callback threw a non-standard exception");
   }
  }
  if(trimmed.second) break;
  auto result=forward(next.value(),encoded.value().size()+i,cache);
  if(!result) return Result<GenerationResponse>::failure(result.error().code,result.error().message);
  logits=result.take_value();
 }
 cancellation=check_cancelled();
 if(!cancellation) return Result<GenerationResponse>::failure(cancellation.error().code,cancellation.error().message);
 auto decoded=tokenizer_.decode(generated);
 if(!decoded) return Result<GenerationResponse>::failure(decoded.error().code,decoded.error().message);
 auto trimmed=trim_stop(decoded.value());
 auto parsed=parse_tool_output(trimmed.first);
 return Result<GenerationResponse>::success({std::move(parsed.text),std::move(parsed.tool_calls),true,generated.size()});
}
} // namespace blud::inference
