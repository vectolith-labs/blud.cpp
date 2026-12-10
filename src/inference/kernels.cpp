#include "blud/inference/kernels.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace blud::inference {
Result<std::vector<float>> CpuKernels::matmul(std::span<const float> a,std::size_t rows,
 std::size_t inner,std::span<const float> b,std::size_t columns) {
 if(rows==0||inner==0||columns==0||a.size()!=rows*inner||b.size()!=inner*columns)
  return Result<std::vector<float>>::failure("kernel_shape","Matrix dimensions do not match input buffers");
 std::vector<float> out(rows*columns,0.0f);
 // i-k-j order reuses each A scalar and walks both B and output contiguously.
 for(std::size_t i=0;i<rows;++i) for(std::size_t k=0;k<inner;++k) {
  const float av=a[i*inner+k];
  const auto* brow=b.data()+k*columns; auto* crow=out.data()+i*columns;
  for(std::size_t j=0;j<columns;++j) crow[j]+=av*brow[j];
 }
 return Result<std::vector<float>>::success(std::move(out));
}
Result<std::vector<float>> CpuKernels::rms_norm(std::span<const float> input,
 std::span<const float> weight,float epsilon) {
 if(input.empty()||input.size()!=weight.size()||!(epsilon>0.0f))
  return Result<std::vector<float>>::failure("kernel_shape","RMSNorm input, weight and epsilon are invalid");
 double sum=0.0; for(float x:input) sum+=static_cast<double>(x)*x;
 const float scale=1.0f/std::sqrt(static_cast<float>(sum/static_cast<double>(input.size()))+epsilon);
 std::vector<float> out(input.size());
 for(std::size_t i=0;i<input.size();++i) out[i]=input[i]*scale*weight[i];
 return Result<std::vector<float>>::success(std::move(out));
}
Result<void> CpuKernels::softmax(std::span<float> values) {
 if(values.empty()) return Result<void>::failure("kernel_shape","Softmax requires at least one value");
 const float maximum=*std::max_element(values.begin(),values.end());
 double sum=0.0;
 for(float& x:values) { x=std::exp(x-maximum); sum+=x; }
 if(!(sum>0.0)||!std::isfinite(sum)) return Result<void>::failure("kernel_numeric","Softmax normalization is not finite");
 const float inverse=static_cast<float>(1.0/sum); for(float& x:values) x*=inverse;
 return Result<void>::success();
}
Result<void> CpuKernels::silu(std::span<float> values) {
 for(float& x:values) x=x/(1.0f+std::exp(-x));
 return Result<void>::success();
}
Result<void> CpuKernels::add_in_place(std::span<float> target,std::span<const float> source) {
 if(target.size()!=source.size()) return Result<void>::failure("kernel_shape","Add operands have different lengths");
 for(std::size_t i=0;i<target.size();++i) target[i]+=source[i];
 return Result<void>::success();
}
Result<void> CpuKernels::multiply_in_place(std::span<float> target,std::span<const float> source) {
 if(target.size()!=source.size()) return Result<void>::failure("kernel_shape","Multiply operands have different lengths");
 for(std::size_t i=0;i<target.size();++i) target[i]*=source[i];
 return Result<void>::success();
}
Result<void> CpuKernels::rope(std::span<float> values,std::size_t heads,
 std::size_t dimension,std::size_t position,float theta) {
 if(heads==0||dimension==0||dimension%2!=0||values.size()!=heads*dimension||!(theta>0.0f))
  return Result<void>::failure("kernel_shape","RoPE dimensions or theta are invalid");
 // Llama uses the NeoX/split-half layout: rotate the first and second
 // halves of each head, rather than adjacent even/odd elements.
 const auto half=dimension/2;
 for(std::size_t h=0;h<heads;++h) for(std::size_t i=0;i<half;++i) {
  const float frequency=1.0f/std::pow(theta,static_cast<float>(2*i)/static_cast<float>(dimension));
  const float angle=static_cast<float>(position)*frequency;
  const float c=std::cos(angle),s=std::sin(angle);
  const auto index=h*dimension+i;
  const float x=values[index],y=values[index+half];
  values[index]=x*c-y*s;
  values[index+half]=x*s+y*c;
 }
 return Result<void>::success();
}
Result<std::size_t> CpuKernels::argmax(std::span<const float> values) {
 if(values.empty()) return Result<std::size_t>::failure("kernel_shape","Argmax requires at least one value");
 return Result<std::size_t>::success(static_cast<std::size_t>(std::distance(values.begin(),std::max_element(values.begin(),values.end()))));
}
} // namespace blud::inference
