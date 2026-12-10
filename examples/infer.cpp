#include <blud/inference/cpu_inference.hpp>
#include <charconv>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace {
void usage(std::ostream& out) {
 out << "Usage: blud_infer [options] MODEL.gguf PROMPT...\n\n"
     << "Options:\n"
     << "  --max-tokens N       Maximum generated tokens (default: 128)\n"
     << "  --temperature F      Sampling temperature, 0 selects greedily (default: 0.7)\n"
     << "  --top-k N            Keep the N most likely tokens (default: 40)\n"
     << "  --top-p F            Nucleus probability threshold (default: 0.95)\n"
     << "  --repeat-penalty F   Repetition penalty (default: 1.0)\n"
     << "  --seed N              Deterministic sampling seed (default: 0)\n"
     << "  --threads N           Native CPU worker count (default: hardware concurrency)\n"
     << "  --stop TEXT           Stop before TEXT; may be repeated\n"
     << "  --system TEXT         Optional system message\n"
     << "  --help                Show this help\n";
}

bool parse_unsigned(std::string_view text, unsigned& value) {
 if(text.empty()) return false;
 unsigned parsed=0;
 const auto result=std::from_chars(text.data(),text.data()+text.size(),parsed);
 if(result.ec!=std::errc{}||result.ptr!=text.data()+text.size()) return false;
 value=parsed;
 return true;
}

bool parse_seed(std::string_view text, std::uint64_t& value) {
 if(text.empty()) return false;
 std::uint64_t parsed=0;
 const auto result=std::from_chars(text.data(),text.data()+text.size(),parsed);
 if(result.ec!=std::errc{}||result.ptr!=text.data()+text.size()) return false;
 value=parsed;
 return true;
}

bool parse_float(std::string_view text, float& value) {
 if(text.empty()) return false;
 std::string copy(text);
 char* end=nullptr;
 errno=0;
 const float parsed=std::strtof(copy.c_str(),&end);
 if(errno!=0||end!=copy.c_str()+copy.size()||!std::isfinite(parsed)) return false;
 value=parsed;
 return true;
}

bool take_value(int argc,char** argv,int& index,std::string_view option,std::string_view& value) {
 if(index+1>=argc) {
  std::cerr << option << " requires a value\n";
  return false;
 }
 value=argv[++index];
 return true;
}
}

int main(int argc,char** argv) {
 if(argc==1) {
  usage(std::cerr);
  return 2;
 }

 unsigned max_tokens=128;
 float temperature=0.7f;
 blud::inference::SamplingConfig sampling{};
 std::string system_prompt;
 std::vector<std::string> stop_sequences;
 std::filesystem::path model_path;
 std::string prompt;

 for(int index=1;index<argc;++index) {
  const std::string_view argument=argv[index];
  if(argument=="--help"||argument=="-h") {
   usage(std::cout);
   return 0;
  }
  if(argument.rfind("--",0)==0) {
   std::string_view value;
   if(argument=="--max-tokens") {
    if(!take_value(argc,argv,index,argument,value)||!parse_unsigned(value,max_tokens)||max_tokens==0) {
     std::cerr << "--max-tokens must be a positive integer\n";
     return 2;
    }
   } else if(argument=="--temperature") {
    if(!take_value(argc,argv,index,argument,value)||!parse_float(value,temperature)||temperature<0.0f) {
     std::cerr << "--temperature must be a finite non-negative number\n";
     return 2;
    }
   } else if(argument=="--top-k") {
    unsigned parsed=0;
    if(!take_value(argc,argv,index,argument,value)||!parse_unsigned(value,parsed)) {
     std::cerr << "--top-k must be a non-negative integer\n";
     return 2;
    }
    sampling.top_k=parsed;
   } else if(argument=="--top-p") {
    float parsed=0.0f;
    if(!take_value(argc,argv,index,argument,value)||!parse_float(value,parsed)||parsed<=0.0f||parsed>1.0f) {
     std::cerr << "--top-p must be greater than 0 and at most 1\n";
     return 2;
    }
    sampling.top_p=parsed;
   } else if(argument=="--repeat-penalty") {
    float parsed=0.0f;
    if(!take_value(argc,argv,index,argument,value)||!parse_float(value,parsed)||parsed<=0.0f) {
     std::cerr << "--repeat-penalty must be a positive finite number\n";
     return 2;
    }
    sampling.repeat_penalty=parsed;
   } else if(argument=="--seed") {
    if(!take_value(argc,argv,index,argument,value)||!parse_seed(value,sampling.seed)) {
     std::cerr << "--seed must be an unsigned integer\n";
     return 2;
    }
   } else if(argument=="--threads") {
    unsigned parsed=0;
    if(!take_value(argc,argv,index,argument,value)||!parse_unsigned(value,parsed)||parsed==0) {
     std::cerr << "--threads must be a positive integer\n";
     return 2;
    }
    sampling.cpu_threads=parsed;
   } else if(argument=="--stop") {
    if(!take_value(argc,argv,index,argument,value)||value.empty()) {
     std::cerr << "--stop requires a non-empty value\n";
     return 2;
    }
    stop_sequences.emplace_back(value);
   } else if(argument=="--system") {
    if(!take_value(argc,argv,index,argument,value)) return 2;
    system_prompt=std::string(value);
   } else {
    std::cerr << "Unknown option: " << argument << "\n";
    usage(std::cerr);
    return 2;
   }
  } else if(model_path.empty()) {
   model_path=std::filesystem::path(std::string(argument));
  } else {
   if(!prompt.empty()) prompt.push_back(' ');
   prompt.append(argument);
  }
 }

 if(model_path.empty()||prompt.empty()) {
  std::cerr << "A model path and prompt are required\n";
  usage(std::cerr);
  return 2;
 }

 sampling.temperature=temperature;
 auto provider=blud::inference::BludCpuProvider::load(model_path,sampling);
 if(!provider) {
  std::cerr << "Model load failed [" << provider.error().code << "]: "
            << provider.error().message << '\n';
  return 1;
 }

 blud::GenerationRequest request;
 if(!system_prompt.empty())
  request.messages.push_back({blud::MessageRole::system,std::move(system_prompt),{}, {}, {}});
 request.messages.push_back({blud::MessageRole::user,std::move(prompt),{}, {}, {}});
 request.max_tokens=max_tokens;
 request.temperature=temperature;
 request.stop_sequences=std::move(stop_sequences);
 std::string streamed;
 request.on_partial=[&](std::string_view partial) {
  if(partial.size()>streamed.size()) std::cout << partial.substr(streamed.size()) << std::flush;
  streamed.assign(partial);
 };
 auto response=provider.value()->generate(request);
 if(!response) {
  std::cerr << "Generation failed [" << response.error().code << "]: "
            << response.error().message << '\n';
  return 1;
 }
 if(streamed.empty()) std::cout << response.value().text;
 std::cout << '\n';
 return 0;
}
