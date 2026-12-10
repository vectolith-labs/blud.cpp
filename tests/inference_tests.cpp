#include <blud/inference/kernels.hpp>
#include <blud/inference/sampler.hpp>
#include <array>
#include <cassert>
#include <cmath>
#include <limits>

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
 auto rope_vector=std::array<float,4>{1,2,3,4};
 assert(CpuKernels::rope(rope_vector,1,4,2));
 assert(std::abs(rope_vector[0]-(std::cos(2.0f)-3.0f*std::sin(2.0f)))<1e-5f);
 assert(std::abs(rope_vector[2]-(std::sin(2.0f)+3.0f*std::cos(2.0f)))<1e-5f);
 assert(std::abs(rope_vector[1]-(2.0f*std::cos(0.02f)-4.0f*std::sin(0.02f)))<1e-5f);
 assert(std::abs(rope_vector[3]-(2.0f*std::sin(0.02f)+4.0f*std::cos(0.02f)))<1e-5f);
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
 auto masked=greedy.sample(std::array<float,2>{
  -std::numeric_limits<float>::infinity(),-std::numeric_limits<float>::infinity()});
 assert(!masked && masked.error().code=="sampler_numeric" &&
        masked.error().message=="All candidate logits are masked");
 auto nan=greedy.sample(std::array<float,2>{0.0f,std::numeric_limits<float>::quiet_NaN()});
 assert(!nan && nan.error().code=="sampler_numeric" &&
        nan.error().message=="Logits contain NaN or positive infinity");
 auto positive_infinity=greedy.sample(std::array<float,2>{0.0f,std::numeric_limits<float>::infinity()});
 assert(!positive_infinity && positive_infinity.error().code=="sampler_numeric" &&
        positive_infinity.error().message=="Logits contain NaN or positive infinity");
 return 0;
}
