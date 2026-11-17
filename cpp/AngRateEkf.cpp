#include "AngRateEkf.hpp"

namespace Calibration
{
    AngRateEkf::AngRateEkf(const AngRateConfig &config)
        : CdEkf<double, 6, 1>(makeX0(), makeP0(config)),
          m_config(config)
    {
    }

    void AngRateEkf::step(const std::chrono::steady_clock::time_point &time,
                          const Calibration::Vector<3> &measurement)
    {
        // Update only if not initialized
        if (!m_init)
        {
            stepUpdate(measurement);
            m_lastTime = time;
            m_init = true;
            return;
        }

        // Get dt
        const double dtS =
            std::chrono::duration<double>(time - m_lastTime).count();
        m_lastTime = time;

        // Predict and update
        stepPredict(dtS);
        stepUpdate(measurement);
    }

    void AngRateEkf::stepPredict(double dt)
    {
        auto f = [](const VecX &x, const VecU & /*u*/, double dt_) -> VecX
        {
            VecX xn;
            xn(0) = x(0) + x(3) * dt_; // p
            xn(1) = x(1) + x(4) * dt_; // q
            xn(2) = x(2) + x(5) * dt_; // r
            xn(3) = x(3);              // dp
            xn(4) = x(4);              // dq
            xn(5) = x(5);              // dr
            return xn;
        };

        auto F = [](const VecX & /*x*/, const VecU & /*u*/) -> MatXX
        {
            // angular acceleration updates the rate states
            MatXX Fc = MatXX::Zero();
            Fc(0, 3) = 1.0;
            Fc(1, 4) = 1.0;
            Fc(2, 5) = 1.0;
            return Fc;
        };

        auto Q = [this]() -> MatXX
        {
            MatXX Qk = MatXX::Identity();
            Qk(0, 0) = Qk(1, 1) = Qk(2, 2) = m_config.rateQ;
            Qk(3, 3) = Qk(4, 4) = Qk(5, 5) = m_config.accelQ;
            return Qk;
        };

        // Empty control input
        VecU u;

        this->predict(u, dt, f, F, Q);
    }

    void AngRateEkf::stepUpdate(const Calibration::Vector<3> &z)
    {
        const MatZZ<3> R = MatZZ<3>::Identity() * m_config.gyroR;

        auto h = [](const VecX &x) -> VecZ<3>
        {
            VecZ<3> zhat;
            zhat(0) = x(0); // p
            zhat(1) = x(1); // q
            zhat(2) = x(2); // r
            return zhat;
        };

        auto H = [](const VecX & /*x*/) -> MatZX<3>
        {
            MatZX<3> Hk = MatZX<3>::Zero();
            Hk(0, 0) = 1.0; // p
            Hk(1, 1) = 1.0; // q
            Hk(2, 2) = 1.0; // r
            return Hk;
        };

        this->template update<3>(z, R, h, H);
    }

    Calibration::Vector<3> AngRateEkf::getRates() const
    {
        auto &s = this->getState();
        return {s(0), s(1), s(2)};
    }

    AngRateEkf::VecX AngRateEkf::makeX0()
    {
        return VecX::Zero();
    }

    AngRateEkf::MatXX AngRateEkf::makeP0(const AngRateConfig &config)
    {
        MatXX P = MatXX::Zero();
        P(0, 0) = P(1, 1) = P(2, 2) = config.rateP0;
        P(3, 3) = P(4, 4) = P(5, 5) = config.accelP0;
        return P;
    }

} // namespace Calibration