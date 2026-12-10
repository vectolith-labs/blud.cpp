#include <blud/inference/gguf.hpp>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

int main(int argc,char** argv) {
 if(argc<2) {
  std::cerr<<"usage: blud_real_quant_tests <real-quantized.gguf> [..]\n";
  return 2;
 }
 for(int arg=1;arg<argc;++arg) {
  const std::filesystem::path path(argv[arg]);
  if(!std::filesystem::exists(path)) {
   std::cerr<<"missing real quantization fixture: "<<path<<"\n";
   return 1;
  }
  auto model=blud::inference::GgufFile::open(path);
  if(!model) {
   std::cerr<<"GGUF parse failed for "<<path<<": "<<model.error().code<<": "<<model.error().message<<"\n";
   return 1;
  }
  const auto filename=path.filename().string();
  blud::inference::GgmlType expected{};
  if(filename.find("Q2_K")!=std::string::npos) expected=blud::inference::GgmlType::q2_k;
  else if(filename.find("Q3_K")!=std::string::npos) expected=blud::inference::GgmlType::q3_k;
  else if(filename.find("Q4_K")!=std::string::npos) expected=blud::inference::GgmlType::q4_k;
  else if(filename.find("Q5_K")!=std::string::npos) expected=blud::inference::GgmlType::q5_k;
  else if(filename.find("Q6_K")!=std::string::npos) expected=blud::inference::GgmlType::q6_k;
  else if(filename.find("IQ3_XXS")!=std::string::npos) expected=blud::inference::GgmlType::iq3_xxs;
  else if(filename.find("IQ3_S")!=std::string::npos) expected=blud::inference::GgmlType::iq3_s;
  else if(filename.find("IQ4_NL")!=std::string::npos) expected=blud::inference::GgmlType::iq4_nl;
  else if(filename.find("IQ4_XS")!=std::string::npos) expected=blud::inference::GgmlType::iq4_xs;
  else if(filename.find("TQ1_0")!=std::string::npos) expected=blud::inference::GgmlType::tq1_0;
  else if(filename.find("TQ2_0")!=std::string::npos) expected=blud::inference::GgmlType::tq2_0;
  else if(filename.find("BF16")!=std::string::npos) expected=blud::inference::GgmlType::bf16;
  else {
   std::cerr<<"unrecognized real K-quant fixture name: "<<filename<<"\n";
   return 1;
  }
  bool found=false,validated=false;
  for(const auto& [name,tensor]:model.value().tensors()) {
   if(tensor.type!=expected) continue;
   found=true;
   if(tensor.dimensions.size()!=2) continue;
   auto decoded=model.value().tensor_f32(name);
   if(!decoded) {
    std::cerr<<"K-quant decode failed for "<<name<<": "<<decoded.error().message<<"\n";
    return 1;
   }
   if(!validated) {
    const auto columns=static_cast<std::size_t>(tensor.dimensions[0]);
    std::vector<float> input(columns);
    for(std::size_t i=0;i<columns;++i) input[i]=std::sin(static_cast<float>(i+1))*0.01f;
    auto direct=model.value().tensor_matvec(name,input);
    auto scalar=model.value().tensor_matvec(name,input,1);
    auto row=model.value().tensor_row(name,0);
    if(!direct||!scalar||!row) {
     std::cerr<<"direct K-quant matrix operation failed for "<<name<<"\n";
     return 1;
    }
    for(std::size_t i=0;i<columns;++i) {
     if(std::abs(row.value()[i]-decoded.value()[i])>1.0e-5f) {
      std::cerr<<"K-quant row decode mismatch for "<<name<<"\n";
      return 1;
     }
    }
    for(std::size_t r=0;r<direct.value().size();++r) {
     if(std::abs(direct.value()[r]-scalar.value()[r])>1.0e-5f) {
      std::cerr<<"parallel and single-thread matvec disagree for "<<name<<" row "<<r<<"\n";
      return 1;
     }
     double reference=0.0;
     for(std::size_t col=0;col<columns;++col)
      reference+=static_cast<double>(decoded.value()[r*columns+col])*input[col];
     if(std::abs(static_cast<double>(direct.value()[r])-reference)>1.0e-4) {
      std::cerr<<"K-quant direct matvec mismatch for "<<name<<" row "<<r<<"\n";
      return 1;
     }
    }
    validated=true;
    break;
   }
  }
  if(!found||!validated) {
   std::cerr<<"real fixture does not contain the expected K-quant tensor type: "<<filename<<"\n";
   return 1;
  }
  std::cout<<"validated real quantization "<<filename<<" tensor_operations=row+matvec\n";
 }
 return 0;
}
