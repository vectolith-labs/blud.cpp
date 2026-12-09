#include "blud/inference/tokenizer.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace blud::inference {
namespace {
std::int32_t metadata_id(const GgufFile& model,const char* key) {
 const auto it=model.metadata().find(key);
 if(it==model.metadata().end()) return -1;
 if(const auto* value=std::get_if<std::uint64_t>(&it->second))
  return *value<=static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())?static_cast<std::int32_t>(*value):-1;
 if(const auto* value=std::get_if<std::int64_t>(&it->second))
  return *value>=0&&*value<=std::numeric_limits<std::int32_t>::max()?static_cast<std::int32_t>(*value):-1;
 return -1;
}
std::string normalize_spaces(std::string_view input) {
 std::string out; out.reserve(input.size()+3);
 out.append("\xE2\x96\x81");
 for(unsigned char c:input) {
  if(c==' '||c=='\t'||c=='\n'||c=='\r') out.append("\xE2\x96\x81");
  else out.push_back(static_cast<char>(c));
 }
 return out;
}
int hex_value(char c) {
 if(c>='0'&&c<='9') return c-'0';
 if(c>='a'&&c<='f') return c-'a'+10;
 if(c>='A'&&c<='F') return c-'A'+10;
 return -1;
}
bool parse_byte_piece(const std::string& token,unsigned char& value) {
 if(token.size()!=6||token[0]!='<'||token[1]!='0'||token[2]!='x'||token[5]!='>') return false;
 const int a=hex_value(token[3]),b=hex_value(token[4]);
 if(a<0||b<0) return false;
 value=static_cast<unsigned char>((a<<4)|b); return true;
}
}
Result<SentencePieceTokenizer> SentencePieceTokenizer::from_gguf(const GgufFile& model) {
 const auto model_it=model.metadata().find("tokenizer.ggml.model");
 if(model_it!=model.metadata().end()) {
  const auto* name=std::get_if<std::string>(&model_it->second);
  if(!name || (*name!="llama"&&*name!="spm"&&*name!="sentencepiece"))
   return Result<SentencePieceTokenizer>::failure("tokenizer_unsupported","Only SentencePiece/llama GGUF tokenizers are supported by this tokenizer");
 }
 const auto* vocab=model.array("tokenizer.ggml.tokens");
 if(!vocab||vocab->empty())
  return Result<SentencePieceTokenizer>::failure("tokenizer_vocab_missing","GGUF does not contain tokenizer.ggml.tokens");
 SentencePieceTokenizer result;
 result.byte_fallback_.fill(-1);
 result.tokens_.reserve(vocab->size());
 for(const auto& item:*vocab) {
  const auto* token=std::get_if<std::string>(&item);
  if(!token) return Result<SentencePieceTokenizer>::failure("tokenizer_vocab_invalid","Vocabulary contains a non-string token");
  result.tokens_.push_back(*token);
 }
 result.scores_.assign(result.tokens_.size(),0.0f);
 if(const auto* scores=model.array("tokenizer.ggml.scores")) {
  if(scores->size()!=result.tokens_.size())
   return Result<SentencePieceTokenizer>::failure("tokenizer_scores_invalid","Tokenizer score count does not match vocabulary");
  for(std::size_t i=0;i<scores->size();++i) {
   if(const auto* score=std::get_if<double>(&(*scores)[i])) result.scores_[i]=static_cast<float>(*score);
   else if(const auto* score=std::get_if<std::uint64_t>(&(*scores)[i])) result.scores_[i]=static_cast<float>(*score);
   else if(const auto* score=std::get_if<std::int64_t>(&(*scores)[i])) result.scores_[i]=static_cast<float>(*score);
   else return Result<SentencePieceTokenizer>::failure("tokenizer_scores_invalid","Tokenizer scores must be numeric");
  }
 }
 result.bos_id_=metadata_id(model,"tokenizer.ggml.bos_token_id");
 result.eos_id_=metadata_id(model,"tokenizer.ggml.eos_token_id");
 result.unknown_id_=metadata_id(model,"tokenizer.ggml.unknown_token_id");
 if(result.unknown_id_<0) result.unknown_id_=0;
 for(std::size_t id=0;id<result.tokens_.size();++id) {
  unsigned char byte{};
  if(parse_byte_piece(result.tokens_[id],byte)) result.byte_fallback_[byte]=static_cast<std::int32_t>(id);
  std::size_t node=0;
  for(unsigned char c:result.tokens_[id]) {
   const auto found=result.trie_[node].edges.find(c);
   if(found!=result.trie_[node].edges.end()) node=found->second;
   else {
    const auto next=result.trie_.size();
    result.trie_[node].edges.emplace(c,next);
    result.trie_.push_back({});
    node=next;
   }
  }
  result.trie_[node].token_id=static_cast<std::int32_t>(id);
 }
 for(auto id:{result.bos_id_,result.eos_id_,result.unknown_id_})
  if(id>=static_cast<std::int32_t>(result.tokens_.size()))
   return Result<SentencePieceTokenizer>::failure("tokenizer_special_id","Special token id exceeds vocabulary size");
 return Result<SentencePieceTokenizer>::success(std::move(result));
}
Result<std::vector<std::int32_t>> SentencePieceTokenizer::encode(std::string_view text,bool add_bos) const {
 if(text.empty()) return Result<std::vector<std::int32_t>>::failure("tokenizer_empty_input","Cannot tokenize an empty string");
 const std::string normalized=normalize_spaces(text);
 const auto n=normalized.size();
 const float impossible=-std::numeric_limits<float>::infinity();
 std::vector<float> best(n+1,impossible);
 std::vector<std::size_t> previous(n+1,0);
 std::vector<std::int32_t> selected(n+1,-1);
 best[0]=0.0f;
 for(std::size_t start=0;start<n;++start) {
  if(!std::isfinite(best[start])) continue;
  std::size_t node=0;
  for(std::size_t end=start;end<n;++end) {
   const auto edge=trie_[node].edges.find(static_cast<unsigned char>(normalized[end]));
   if(edge==trie_[node].edges.end()) break;
   node=edge->second;
   const auto token_id=trie_[node].token_id;
   if(token_id>=0) {
    const float candidate=best[start]+scores_[static_cast<std::size_t>(token_id)];
    if(candidate>best[end+1]) { best[end+1]=candidate; previous[end+1]=start; selected[end+1]=token_id; }
   }
  }
  if(!std::isfinite(best[start+1])) {
   const auto byte=static_cast<unsigned char>(normalized[start]);
   const auto fallback=byte_fallback_[byte];
   const auto id=fallback>=0?fallback:unknown_id_;
   best[start+1]=best[start]+(fallback>=0?-100.0f:-1000.0f);
   previous[start+1]=start; selected[start+1]=id;
  }
 }
 if(!std::isfinite(best[n]))
  return Result<std::vector<std::int32_t>>::failure("tokenizer_encode_failed","Could not segment input with this vocabulary");
 std::vector<std::int32_t> ids;
 for(std::size_t at=n;at>0;at=previous[at]) {
  if(selected[at]<0||previous[at]>=at)
   return Result<std::vector<std::int32_t>>::failure("tokenizer_path_invalid","Tokenizer produced an invalid segmentation path");
  ids.push_back(selected[at]);
 }
 std::reverse(ids.begin(),ids.end());
 if(add_bos&&bos_id_>=0) ids.insert(ids.begin(),bos_id_);
 return Result<std::vector<std::int32_t>>::success(std::move(ids));
}
Result<std::string> SentencePieceTokenizer::decode(std::span<const std::int32_t> ids) const {
 std::string output;
 for(const auto id:ids) {
  if(id<0||static_cast<std::size_t>(id)>=tokens_.size())
   return Result<std::string>::failure("tokenizer_id_invalid","Token id is outside the vocabulary");
  if(id==bos_id_||id==eos_id_) continue;
  if(id==unknown_id_) { output.append("\xEF\xBF\xBD"); continue; }
  const auto& token=tokens_[static_cast<std::size_t>(id)];
  unsigned char byte{};
  if(parse_byte_piece(token,byte)) { output.push_back(static_cast<char>(byte)); continue; }
  constexpr std::string_view marker="\xE2\x96\x81";
  std::size_t pos=0;
  while(pos<token.size()) {
   const auto found=token.find(marker,pos);
   if(found==std::string::npos) { output.append(token,pos); break; }
   output.append(token,pos,found-pos); output.push_back(' '); pos=found+marker.size();
  }
 }
 if(!output.empty()&&output.front()==' ') output.erase(output.begin());
 return Result<std::string>::success(std::move(output));
}
} // namespace blud::inference
