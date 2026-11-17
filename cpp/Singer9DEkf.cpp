#include "Singer9DEkf.hpp"
#include "integrateRk4.hpp"
#include <cmath>

namespace Calibration
{
    Singer9DEkf::Singer9DEkf(const Singer9DEkfConfig &config,
                             const Calibration::Vector<3> &p0,
                             const Calibration::Vector<3> &v0)
        : CdEkf<double, 9, 1>(makeX0(p0, v0), makeP0(config)),
          m_config(config)
    {
    }

    void Singer9DEkf::stepPredict(double dt)
    {
        // no control input
        const VecU u{0.0};
        const double tau = m_config.tau;
        this->predict(
            u,
            dt,
            [tau](const VecX &x, const VecU &uu, double dtp)
            {
                return propagateState(x, uu, dtp, tau);
            },
            [tau](const VecX & /*x*/, const VecU & /*u*/)
            {
                return stateProcessJacobian(tau);
            },
            [this]()
            { return processNoiseCovariance(this->m_config); });
    }

    void Singer9DEkf::stepUpdateRadar(double range,
                                      double azimuth,
                                      double elevation)
    {
        const VecZ<NZ> z{range, azimuth, elevation};

        MatZZ<NZ> R = MatZZ<NZ>::Zero();
        R(0, 0) = m_config.rangeR;
        R(1, 1) = m_config.azimuthR;
        R(2, 2) = m_config.elevationR;

        auto h = [azimuth](const VecX &x)
        {
            VecZ<NZ> zhat = measurementModel(x);
            zhat(1) = azimuth - wrapPi(azimuth - zhat(1));
            return zhat;
        };

        this->template update<NZ>(z, R, h, measurementJacobian);
    }

    Calibration::Vector<3> Singer9DEkf::getPosition() const
    {
        return this->getState().segment<3>(0);
    }

    Calibration::Vector<3> Singer9DEkf::getVelocity() const
    {
        return this->getState().segment<3>(3);
    }

    Calibration::Vector<3> Singer9DEkf::getAcceleration() const
    {
        return this->getState().segment<3>(6);
    }

    CdEkf<double, 9, 1>::VecX
    Singer9DEkf::makeX0(const Calibration::Vector<3> &p0,
                        const Calibration::Vector<3> &v0)
    {
        VecX x = VecX::Zero();
        x.segment<3>(0) = p0;
        x.segment<3>(3) = v0;
        // acceleration initialised to zero
        return x;
    }

    CdEkf<double, 9, 1>::MatXX
    Singer9DEkf::makeP0(const Singer9DEkfConfig &config)
    {
        MatXX P = MatXX::Zero();
        P(0, 0) = P(1, 1) = P(2, 2) = config.posP0;
        P(3, 3) = P(4, 4) = P(5, 5) = config.velP0;
        P(6, 6) = P(7, 7) = P(8, 8) = config.accelP0;
        return P;
    }

    CdEkf<double, 9, 1>::VecX Singer9DEkf::propagateState(const VecX &x,
                                                          const VecU & /*u*/,
                                                          double dt,
                                                          double tau)
    {
        auto f = [tau](const VecX &x, double /*t*/)
        {
            VecX xdot;
            xdot.segment<3>(0) = x.segment<3>(3);        // ṗ = v
            xdot.segment<3>(3) = x.segment<3>(6);        // v̇ = a
            xdot.segment<3>(6) = -x.segment<3>(6) / tau; // ȧ = -a/τ
            return xdot;
        };

        return Calibration::integrateRk4<VecX, double>(f, x, 0.0, dt);
    }

    CdEkf<double, 9, 1>::MatXX Singer9DEkf::stateProcessJacobian(double tau)
    {
        MatXX Fc = MatXX::Zero();
        for (int i = 0; i < 3; ++i)
        {
            Fc(i, i + 3) = 1.0;            // ṗ = v
            Fc(i + 3, i + 6) = 1.0;        // v̇ = a
            Fc(i + 6, i + 6) = -1.0 / tau; // ȧ = -a/τ
        }
        return Fc;
    }

    CdEkf<double, 9, 1>::MatXX
    Singer9DEkf::processNoiseCovariance(const Singer9DEkfConfig &config)
    {
        MatXX Qk = MatXX::Zero();
        const double qa = 2.0 * config.maneuverVar / config.tau;
        Qk(6, 6) = Qk(7, 7) = Qk(8, 8) = qa;
        return Qk;
    }

    CdEkf<double, 9, 1>::VecZ<3> Singer9DEkf::measurementModel(const VecX &x)
    {
        const double px = x(0);
        const double py = x(1);
        const double pz = x(2);
        const double rho = std::sqrt(px * px + py * py);

        VecZ<NZ> zhat;
        zhat(0) = std::sqrt(px * px + py * py + pz * pz); // range
        zhat(1) = std::atan2(py, px);                     // azimuth
        zhat(2) = std::atan2(-pz, rho);                   // elevation
        return zhat;
    }

    CdEkf<double, 9, 1>::MatZX<3>
    Singer9DEkf::measurementJacobian(const VecX &x)
    {
        const double px = x(0);
        const double py = x(1);
        const double pz = x(2);
        const double rho2 = px * px + py * py;
        const double rho = std::sqrt(rho2);
        const double r2 = rho2 + pz * pz;
        const double r = std::sqrt(r2);

        MatZX<NZ> Hk = MatZX<NZ>::Zero();
        // Row 0: ∂range/∂p
        Hk(0, 0) = px / r;
        Hk(0, 1) = py / r;
        Hk(0, 2) = pz / r;
        // Row 1: ∂azimuth/∂p
        Hk(1, 0) = -py / rho2;
        Hk(1, 1) = px / rho2;
        // Row 2: ∂elevation/∂p
        Hk(2, 0) = px * pz / (r2 * rho);
        Hk(2, 1) = py * pz / (r2 * rho);
        Hk(2, 2) = -rho / r2;
        // Cols 3-8: ∂h/∂(v, a) = 0  (already zero)
        return Hk;
    }

    double Singer9DEkf::wrapPi(double angle)
    {
        return std::remainder(angle, 2.0 * Calibration::PI);
    }
} // namespace Calibration
