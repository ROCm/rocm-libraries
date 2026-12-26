#include "perf_model/predicted_time.h"

#include "perf_model/mlp.h"

#include <cmath>
#include <vector>

namespace hipconv
{

void predict_configs(const Device& dev, const ConvParams& par, std::vector<ScoredKernel>& scored)
{
    for(ScoredKernel& s : scored)
    {
        s.predicted_ms  = PREDICTED_TIME_UNAVAILABLE;
        s.above_trained = false;
        s.below_trained = s.kernel->ranks_below_trained(dev, par);
    }
    if(perf_model::model_of(dev) == perf_model::Model::None)
        return;
    std::vector<const ConvKernel*> configs;
    std::vector<std::size_t> trained;
    configs.reserve(scored.size());
    trained.reserve(scored.size());
    for(std::size_t i = 0; i < scored.size(); ++i)
        if(perf_model::is_trained(dev, scored[i].kernel))
        {
            configs.push_back(scored[i].kernel);
            trained.push_back(i);
        }
        else
            scored[i].above_trained = scored[i].kernel->ranks_above_trained(dev, par);
    if(configs.empty())
        return;
    std::vector<float> log_time_us(configs.size());
    perf_model::predict_layer(dev, par, configs.data(), configs.size(), log_time_us.data());
    for(std::size_t j = 0; j < trained.size(); ++j)
        scored[trained[j]].predicted_ms = 1e-3f * std::exp(log_time_us[j]);
}

float predicted_time(ConvKernel* kernel, const Device& dev, const ConvParams& par)
{
    std::vector<ScoredKernel> scored{{kernel, PREDICTED_TIME_UNAVAILABLE}};
    predict_configs(dev, par, scored);
    return scored[0].predicted_ms;
}

} // namespace hipconv
