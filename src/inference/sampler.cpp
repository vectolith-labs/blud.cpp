#include "blud/inference/sampler.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace blud::inference {
Sampler::Sampler(SamplingConfig config):config_(config),random_(config.seed) {}
Result<std::int32_t> Sampler::sample(std::span<const float> logits,
 std::span<const std::int32_t> recent_tokens) {
 if(logits.empty()) return Result<std::int32_t>::failure("sampler_empty_logits","Cannot sample an empty logits vector");
 if(config_.temperature<0.0f||config_.top_p<=0.0f||config_.top_p>1.0f||
    config_.repeat_penalty<=0.0f||!std::isfinite(config_.temperature)||
    !std::isfinite(config_.top_p)||!std::isfinite(config_.repeat_penalty))
  return Result<std::int32_t>::failure("sampler_config","Invalid sampling configuration");
 if(std::any_of(logits.begin(),logits.end(),[](float value){return std::isnan(value)||value==std::numeric_limits<float>::infinity();}))
  return Result<std::int32_t>::failure("sampler_numeric","Logits contain NaN or positive infinity");
 std::vector<float> scores(logits.begin(),logits.end());
 if(*std::max_element(scores.begin(),scores.end())==-std::numeric_limits<float>::infinity())
  return Result<std::int32_t>::failure("sampler_numeric","All candidate logits are masked");
 const auto recent_count=std::min(config_.repeat_window,recent_tokens.size());
 for(std::size_t i=recent_tokens.size()-recent_count;i<recent_tokens.size();++i) {
  const auto token=recent_tokens[i];
  if(token<0||static_cast<std::size_t>(token)>=scores.size()) continue;
  auto& score=scores[static_cast<std::size_t>(token)];
  score=score>0.0f?score/config_.repeat_penalty:score*config_.repeat_penalty;
 }
 if(config_.temperature==0.0f) {
  const auto it=std::max_element(scores.begin(),scores.end());
  return Result<std::int32_t>::success(static_cast<std::int32_t>(std::distance(scores.begin(),it)));
 }
 for(auto& score:scores) score/=config_.temperature;
 std::vector<std::size_t> order(scores.size());
 std::iota(order.begin(),order.end(),0);
 const auto compare=[&](std::size_t a,std::size_t b){return scores[a]>scores[b];};
 if(config_.top_k>0&&config_.top_k<order.size()) {
  std::partial_sort(order.begin(),order.begin()+static_cast<std::ptrdiff_t>(config_.top_k),order.end(),compare);
  order.resize(config_.top_k);
 } else std::sort(order.begin(),order.end(),compare);
 const float maximum=scores[order.front()];
 std::vector<double> probabilities(order.size());
 double total=0.0;
 for(std::size_t i=0;i<order.size();++i) { probabilities[i]=std::exp(static_cast<double>(scores[order[i]]-maximum)); total+=probabilities[i]; }
 if(!(total>0.0)||!std::isfinite(total))
  return Result<std::int32_t>::failure("sampler_numeric","Logits cannot be normalized");
 if(config_.top_p<1.0f) {
  double cumulative=0.0; std::size_t keep=0;
  for(;keep<order.size();++keep) { cumulative+=probabilities[keep]/total; if(cumulative>=config_.top_p) {++keep;break;} }
  keep=std::max<std::size_t>(1,keep); order.resize(keep); probabilities.resize(keep);
  total=std::accumulate(probabilities.begin(),probabilities.end(),0.0);
 }
 std::discrete_distribution<std::size_t> distribution(probabilities.begin(),probabilities.end());
 return Result<std::int32_t>::success(static_cast<std::int32_t>(order[distribution(random_)]));
}
} // namespace blud::inference
