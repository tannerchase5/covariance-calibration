#include "Ball1DEkf.hpp"

namespace Calibration
{
    Ball1DEkf::Ball1DEkf(const Ball1DEkfConfig &config, double p0, double v0)
        : CdEkf<double, 2, 1>(makeX0(p0, v0), makeP0(config)),
          m_config(config)
    {
    }

    void Ball1DEkf::stepPredict(double dt)
    {
        // no control input
        const VecU u{0.0};
        this->predict(
            u,
            dt,
            [this](const VecX &x, const VecU &uu, double dtf)
            {
                return propagateState(x, uu, dtf, this->m_config.g);
            },
            stateProcessJacobian,
            [this]()
            { return processNoiseCovariance(this->m_config); });
    }

    void Ball1DEkf::stepUpdatePosition(double pMeas)
    {
        const VecZ<NZ> z{pMeas};
        const MatZZ<NZ> R = MatZZ<NZ>::Identity() * m_config.posR;
        this->template update<NZ>(z, R, measurementModel, measurementJacobian);
    }

    double Ball1DEkf::getPosition() const
    {
        return this->getState()(0);
    }

    double Ball1DEkf::getVelocity() const
    {
        return this->getState()(1);
    }

    CdEkf<double, 2, 1>::VecX Ball1DEkf::makeX0(double p0, double v0)
    {
        VecX x;
        x(0) = p0;
        x(1) = v0;
        return x;
    }

    CdEkf<double, 2, 1>::MatXX Ball1DEkf::makeP0(const Ball1DEkfConfig &config)
    {
        MatXX P = MatXX::Zero();
        P(0, 0) = config.posP0;
        P(1, 1) = config.velP0;
        return P;
    }

    CdEkf<double, 2, 1>::VecX Ball1DEkf::propagateState(const VecX &x,
                                                        const VecU &u,
                                                        double dt,
                                                        double g)
    {
        // Integrate constant acceleration
        VecX xn;
        xn(0) = x(0) + x(1) * dt;
        xn(1) = x(1) + (-g + u(0)) * dt;
        return xn;
    }

    CdEkf<double, 2, 1>::MatXX
    Ball1DEkf::stateProcessJacobian(const VecX & /*x*/, const VecU & /*u*/)
    {
        // dp/dt = v  -> d(dp)/dp = 0, d(dp)/dv = 1
        // dv/dt = -g -> d(dv)/dp = 0, d(dv)/dv = 0
        MatXX Fc = MatXX::Zero();
        Fc(0, 1) = 1.0;
        return Fc;
    }

    CdEkf<double, 2, 1>::MatXX
    Ball1DEkf::processNoiseCovariance(const Ball1DEkfConfig &config)
    {
        MatXX Qk = MatXX::Zero();
        Qk(0, 0) = config.posQ;
        Qk(1, 1) = config.velQ;
        return Qk;
    }

    CdEkf<double, 2, 1>::VecZ<1> Ball1DEkf::measurementModel(const VecX &x)
    {
        VecZ<NZ> zhat;
        zhat(0) = x(0);
        return zhat;
    }

    CdEkf<double, 2, 1>::MatZX<1> Ball1DEkf::measurementJacobian(const VecX & /*x*/)
    {
        MatZX<NZ> Hk = MatZX<NZ>::Zero();
        Hk(0, 0) = 1.0;
        return Hk;
    }
} // namespace Calibration
