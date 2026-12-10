#include "blud/inference/tokenizer.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cctype>
#include <limits>
#include <unordered_map>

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
struct Gpt2ByteMap {
 std::array<std::uint32_t,256> encode{};
 std::unordered_map<std::uint32_t,unsigned char> decode;
 Gpt2ByteMap() {
  std::array<bool,256> direct{};
  for(unsigned b=33;b<=126;++b) direct[b]=true;
  for(unsigned b=161;b<=172;++b) direct[b]=true;
  for(unsigned b=174;b<=255;++b) direct[b]=true;
  std::uint32_t extra=0;
  for(unsigned b=0;b<256;++b) {
   encode[b]=direct[b]?b:256U+extra++;
   decode.emplace(encode[b],static_cast<unsigned char>(b));
  }
 }
};
const Gpt2ByteMap& byte_map() {
 static const Gpt2ByteMap map;
 return map;
}
void append_utf8(std::string& out,std::uint32_t cp) {
 if(cp<=0x7f) out.push_back(static_cast<char>(cp));
 else if(cp<=0x7ff) {
  out.push_back(static_cast<char>(0xc0U|(cp>>6U)));
  out.push_back(static_cast<char>(0x80U|(cp&0x3fU)));
 } else if(cp<=0xffff) {
  out.push_back(static_cast<char>(0xe0U|(cp>>12U)));
  out.push_back(static_cast<char>(0x80U|((cp>>6U)&0x3fU)));
  out.push_back(static_cast<char>(0x80U|(cp&0x3fU)));
 } else {
  out.push_back(static_cast<char>(0xf0U|(cp>>18U)));
  out.push_back(static_cast<char>(0x80U|((cp>>12U)&0x3fU)));
  out.push_back(static_cast<char>(0x80U|((cp>>6U)&0x3fU)));
  out.push_back(static_cast<char>(0x80U|(cp&0x3fU)));
 }
}
bool next_utf8(std::string_view text,std::size_t& position,std::uint32_t& cp) {
 if(position>=text.size()) return false;
 const auto first=static_cast<unsigned char>(text[position++]);
 if(first<0x80) { cp=first; return true; }
 unsigned continuation=0;
 if((first&0xe0U)==0xc0U) { cp=first&0x1fU; continuation=1; }
 else if((first&0xf0U)==0xe0U) { cp=first&0x0fU; continuation=2; }
 else if((first&0xf8U)==0xf0U) { cp=first&0x07U; continuation=3; }
 else { cp=first; return true; }
 if(position+continuation>text.size()) { cp=first; return true; }
 for(unsigned i=0;i<continuation;++i) {
  const auto byte=static_cast<unsigned char>(text[position]);
  if((byte&0xc0U)!=0x80U) { cp=first; return true; }
  ++position; cp=(cp<<6U)|(byte&0x3fU);
 }
 return true;
}
std::string encode_gpt2_bytes(std::string_view input) {
 std::string output; output.reserve(input.size()*2);
 for(unsigned char byte:input) append_utf8(output,byte_map().encode[byte]);
 return output;
}
std::string decode_gpt2_bytes(std::string_view input) {
 std::string output; output.reserve(input.size());
 std::size_t position=0;
 while(position<input.size()) {
  const auto begin=position; std::uint32_t cp{};
  if(!next_utf8(input,position,cp)) break;
  const auto found=byte_map().decode.find(cp);
  if(found!=byte_map().decode.end()) output.push_back(static_cast<char>(found->second));
  else output.append(input.substr(begin,position-begin));
 }
 return output;
}
std::string pair_key(std::string_view left,std::string_view right) {
 std::string key; key.reserve(left.size()+right.size()+1);
 key.append(left); key.push_back('\0'); key.append(right); return key;
}
bool unicode_space(std::uint32_t cp) {
 return cp==9||cp==10||cp==11||cp==12||cp==13||cp==32||cp==0x85||cp==0xa0||
  cp==0x1680||(cp>=0x2000&&cp<=0x200a)||cp==0x2028||cp==0x2029||cp==0x202f||
  cp==0x205f||cp==0x3000;
}
bool unicode_digit(std::uint32_t cp) {
 return (cp>='0'&&cp<='9')||(cp>=0x660&&cp<=0x669)||(cp>=0x6f0&&cp<=0x6f9)||
  (cp>=0x966&&cp<=0x96f)||(cp>=0xff10&&cp<=0xff19);
}
bool unicode_punctuation(std::uint32_t cp) {
 if(cp<128) return (cp>=33&&cp<=47)||(cp>=58&&cp<=64)||(cp>=91&&cp<=96)||(cp>=123&&cp<=126);
 return (cp>=0x2000&&cp<=0x206f)||(cp>=0x2e00&&cp<=0x2e7f)||
  (cp>=0x3001&&cp<=0x303f)||(cp>=0xfe10&&cp<=0xfe1f)||
  (cp>=0xfe30&&cp<=0xfe4f)||(cp>=0xff01&&cp<=0xff0f)||
  (cp>=0xff1a&&cp<=0xff20)||(cp>=0xff3b&&cp<=0xff40)||
  (cp>=0xff5b&&cp<=0xff65)||(cp>=0x1f000&&cp<=0x1faff);
}
enum class PreTokenClass { letters, numbers, other };
PreTokenClass pretoken_class(std::uint32_t cp) {
 if(unicode_digit(cp)) return PreTokenClass::numbers;
 if(unicode_space(cp)) return PreTokenClass::other;
 if(unicode_punctuation(cp)) return PreTokenClass::other;
 if((cp>='A'&&cp<='Z')||(cp>='a'&&cp<='z')||cp>=0x80) return PreTokenClass::letters;
 return PreTokenClass::other;
}
std::vector<std::string_view> gpt2_pretokenize(std::string_view text) {
 std::vector<std::string_view> pieces;
 std::size_t position=0;
 constexpr std::array<std::string_view,7> contractions{"'re","'ve","'ll","'s","'t","'m","'d"};
 while(position<text.size()) {
  bool contraction=false;
  if(text[position]=='\'') {
   for(const auto suffix:contractions) {
    if(position+suffix.size()<=text.size()) {
     bool equal=true;
     for(std::size_t i=0;i<suffix.size();++i)
      if(static_cast<char>(std::tolower(static_cast<unsigned char>(text[position+i])))!=suffix[i]) { equal=false; break; }
     if(equal) { pieces.push_back(text.substr(position,suffix.size())); position+=suffix.size(); contraction=true; break; }
    }
   }
  }
  if(contraction) continue;
  auto peek=[&](std::size_t at,std::uint32_t& cp,std::size_t& next) {
   next=at; return next_utf8(text,next,cp);
  };
  std::uint32_t cp{}; std::size_t next{};
  peek(position,cp,next);
  if(unicode_space(cp)) {
   const auto start=position;
   std::size_t scan=position;
   while(scan<text.size()) {
    std::uint32_t current{}; std::size_t after{};
    peek(scan,current,after);
    if(!unicode_space(current)) break;
    scan=after;
   }
   const auto run=scan-position;
   if(scan<text.size()&&run>1&&text[scan-1]==' ') {
    pieces.push_back(text.substr(position,run-1));
    position=scan-1;
   } else if(scan<text.size()&&run==1&&cp==' ') {
    position=next;
    std::uint32_t following{}; std::size_t after{};
    peek(position,following,after);
    const auto kind=pretoken_class(following);
    while(position<text.size()) {
     std::uint32_t current{}; std::size_t current_after{};
     peek(position,current,current_after);
     if(pretoken_class(current)!=kind||unicode_space(current)) break;
     position=current_after;
    }
    pieces.push_back(text.substr(start,position-start));
   } else {
    pieces.push_back(text.substr(position,run));
    position=scan;
   }
   continue;
  }
  const auto start=position;
  const auto kind=pretoken_class(cp);
  position=next;
  while(position<text.size()) {
   std::uint32_t current{}; std::size_t after{};
   peek(position,current,after);
   if(unicode_space(current)||pretoken_class(current)!=kind) break;
   position=after;
  }
  pieces.push_back(text.substr(start,position-start));
 }
 return pieces;
}
}
Result<SentencePieceTokenizer> SentencePieceTokenizer::from_gguf(const GgufFile& model) {
 const auto model_it=model.metadata().find("tokenizer.ggml.model");
 bool gpt2=false;
 if(model_it!=model.metadata().end()) {
  const auto* name=std::get_if<std::string>(&model_it->second);
  if(!name) return Result<SentencePieceTokenizer>::failure("tokenizer_unsupported","Tokenizer model metadata is not a string");
  gpt2=(*name=="gpt2"||*name=="bpe"||*name=="llama-bpe");
  if(!gpt2&&*name!="llama"&&*name!="spm"&&*name!="sentencepiece")
   return Result<SentencePieceTokenizer>::failure("tokenizer_unsupported","Unsupported GGUF tokenizer model: "+*name);
 }
 const auto* vocab=model.array("tokenizer.ggml.tokens");
 if(!vocab||vocab->empty())
  return Result<SentencePieceTokenizer>::failure("tokenizer_vocab_missing","GGUF does not contain tokenizer.ggml.tokens");
 SentencePieceTokenizer result;
 result.gpt2_bpe_=gpt2;
 result.byte_fallback_.fill(-1);
 result.tokens_.reserve(vocab->size());
 for(std::size_t id=0;id<vocab->size();++id) {
  const auto* token=std::get_if<std::string>(&(*vocab)[id]);
  if(!token) return Result<SentencePieceTokenizer>::failure("tokenizer_vocab_invalid","Vocabulary contains a non-string token");
  result.tokens_.push_back(*token);
  if(gpt2) {
   result.token_to_id_.emplace(*token,static_cast<std::int32_t>(id));
   if((token->starts_with("<|")&&token->ends_with("|>"))||
      *token=="<s>"||*token=="</s>"||*token=="<unk>"||*token=="<pad>")
    result.special_tokens_.emplace_back(*token,static_cast<std::int32_t>(id));
  } else {
   unsigned char byte{};
   if(parse_byte_piece(*token,byte)) result.byte_fallback_[byte]=static_cast<std::int32_t>(id);
   std::size_t node=0;
   for(unsigned char ch:*token) {
    const auto found=result.trie_[node].edges.find(ch);
    if(found!=result.trie_[node].edges.end()) node=found->second;
    else {
     const auto next=result.trie_.size();
     result.trie_[node].edges.emplace(ch,next);
     result.trie_.push_back({});
     node=next;
    }
   }
   result.trie_[node].token_id=static_cast<std::int32_t>(id);
  }
 }
 result.scores_.assign(result.tokens_.size(),0.0f);
 if(!gpt2) {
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
 } else {
  const auto* merges=model.array("tokenizer.ggml.merges");
  if(!merges||merges->empty())
   return Result<SentencePieceTokenizer>::failure("tokenizer_merges_missing","GPT-2 BPE tokenizer requires tokenizer.ggml.merges");
  for(std::size_t rank=0;rank<merges->size();++rank) {
   const auto* merge=std::get_if<std::string>(&(*merges)[rank]);
   if(!merge) return Result<SentencePieceTokenizer>::failure("tokenizer_merges_invalid","BPE merge entries must be strings");
   const auto separator=merge->find(' ');
   if(separator==std::string::npos||separator==0||separator+1>=merge->size())
    return Result<SentencePieceTokenizer>::failure("tokenizer_merges_invalid","Malformed BPE merge pair");
   result.merge_ranks_.emplace(pair_key(std::string_view(*merge).substr(0,separator),
      std::string_view(*merge).substr(separator+1)),static_cast<std::uint32_t>(rank));
  }
  std::sort(result.special_tokens_.begin(),result.special_tokens_.end(),
   [](const auto& a,const auto& b){return a.first.size()>b.first.size();});
 }
 result.bos_id_=metadata_id(model,"tokenizer.ggml.bos_token_id");
 result.eos_id_=metadata_id(model,"tokenizer.ggml.eos_token_id");
 result.unknown_id_=metadata_id(model,"tokenizer.ggml.unknown_token_id");
 if(result.unknown_id_<0) result.unknown_id_=0;
 for(auto id:{result.bos_id_,result.eos_id_,result.unknown_id_})
  if(id>=static_cast<std::int32_t>(result.tokens_.size()))
   return Result<SentencePieceTokenizer>::failure("tokenizer_special_id","Special token id exceeds vocabulary size");
 return Result<SentencePieceTokenizer>::success(std::move(result));
}
Result<std::vector<std::int32_t>> SentencePieceTokenizer::encode_bpe(std::string_view text,bool add_bos) const {
 if(text.empty()) return Result<std::vector<std::int32_t>>::failure("tokenizer_empty_input","Cannot tokenize an empty string");
 std::vector<std::int32_t> ids;
 if(add_bos&&bos_id_>=0) ids.push_back(bos_id_);
 const auto encode_segment=[&](std::string_view segment)->Result<void> {
  for(const auto pretoken:gpt2_pretokenize(segment)) {
   const auto encoded=encode_gpt2_bytes(pretoken);
   std::vector<std::string> pieces;
   std::size_t position=0;
   while(position<encoded.size()) {
    const auto begin=position; std::uint32_t cp{};
    next_utf8(encoded,position,cp);
    pieces.emplace_back(encoded.substr(begin,position-begin));
   }
   while(pieces.size()>1) {
    std::uint32_t best_rank=std::numeric_limits<std::uint32_t>::max();
    std::size_t best_index=pieces.size();
    for(std::size_t i=0;i+1<pieces.size();++i) {
     const auto found=merge_ranks_.find(pair_key(pieces[i],pieces[i+1]));
     if(found!=merge_ranks_.end()&&found->second<best_rank) {
      best_rank=found->second; best_index=i;
     }
    }
    if(best_index==pieces.size()) break;
    const auto merged=pieces[best_index]+pieces[best_index+1];
    pieces[best_index]=merged;
    pieces.erase(pieces.begin()+static_cast<std::ptrdiff_t>(best_index+1));
   }
   for(const auto& piece:pieces) {
    const auto found=token_to_id_.find(piece);
    if(found==token_to_id_.end())
     return Result<void>::failure("tokenizer_bpe_token_missing","BPE output piece is absent from the GGUF vocabulary");
    ids.push_back(found->second);
   }
  }
  return Result<void>::success();
 };
 std::size_t cursor=0;
 while(cursor<text.size()) {
  std::size_t next_special=std::string_view::npos;
  const std::pair<std::string,std::int32_t>* selected=nullptr;
  for(const auto& special:special_tokens_) {
   const auto found=text.find(special.first,cursor);
   if(found!=std::string_view::npos&&(next_special==std::string_view::npos||found<next_special)) {
    next_special=found; selected=&special;
   }
  }
  const auto stop=next_special==std::string_view::npos?text.size():next_special;
  auto encoded=encode_segment(text.substr(cursor,stop-cursor));
  if(!encoded) return Result<std::vector<std::int32_t>>::failure(encoded.error().code,encoded.error().message);
  if(!selected) break;
  ids.push_back(selected->second);
  cursor=next_special+selected->first.size();
 }
 return Result<std::vector<std::int32_t>>::success(std::move(ids));
}
Result<std::string> SentencePieceTokenizer::decode_bpe(std::span<const std::int32_t> ids) const {
 std::string output;
 for(const auto id:ids) {
  if(id<0||static_cast<std::size_t>(id)>=tokens_.size())
   return Result<std::string>::failure("tokenizer_id_invalid","Token id is outside the vocabulary");
  if(id==bos_id_||id==eos_id_) continue;
  const auto& token=tokens_[static_cast<std::size_t>(id)];
  const bool special=std::any_of(special_tokens_.begin(),special_tokens_.end(),
   [&](const auto& entry){return entry.second==id;});
  if(special) output.append(token);
  else output.append(decode_gpt2_bytes(token));
 }
 return Result<std::string>::success(std::move(output));
}
Result<std::vector<std::int32_t>> SentencePieceTokenizer::encode(std::string_view text,bool add_bos) const {
 if(gpt2_bpe_) return encode_bpe(text,add_bos);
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
 if(gpt2_bpe_) return decode_bpe(ids);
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
