#pragma once

namespace hipconv
{

// The time get_predicted_time reports where the device's architecture has no performance model,
// or its model was not trained on the kernel's family.
inline constexpr float PREDICTED_TIME_UNAVAILABLE = -1.0f;

// Whether a reported time is a prediction.
inline constexpr bool has_predicted_time(float ms)
{
    return ms >= 0.0f;
}

} // namespace hipconv
