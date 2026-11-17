#ifndef CALIBRATION_INTEGRATE_RK4_HPP
#define CALIBRATION_INTEGRATE_RK4_HPP

#include <functional>

namespace Calibration
{

    template <typename State, typename Scalar = double>
    State integrateRk4(std::function<State(const State &, Scalar)> f,
                       const State &x,
                       Scalar t,
                       Scalar dt)
    {
        constexpr Scalar half{static_cast<Scalar>(1) / static_cast<Scalar>(2)};
        constexpr Scalar two{static_cast<Scalar>(2)};
        constexpr Scalar six{static_cast<Scalar>(6)};

        const State k1 = f(x, t);
        const State k2 = f(x + k1 * (dt * half), t + dt * half);
        const State k3 = f(x + k2 * (dt * half), t + dt * half);
        const State k4 = f(x + k3 * dt, t + dt);

        return x + (k1 + k2 * two + k3 * two + k4) * (dt / six);
    }
} // namespace Calibration

#endif /* CALIBRATION_INTEGRATE_RK4_HPP */