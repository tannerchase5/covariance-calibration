#include "AttitudeEkf.hpp"
#include "Common.hpp"
#include "integrateRk4.hpp"
#include "normalizeQuat.hpp"
#include "rotFromQuat.hpp"

namespace Calibration
{
    AttitudeEkf::AttitudeEkf(const AttitudeEkfConfig &config,
                             double ax,
                             double ay,
                             double az)
        : CdEkf<double, 7, 3>(makeX0(config, ax, ay, az), makeP0(config)),
          m_config(config)
    {
    }

    void AttitudeEkf::stepPredict(double gx, double gy, double gz, double dt)
    {
        const VecU u{gx, gy, gz};
        this->predict(u, dt, propagateState, stateProcessJacobian, [this]()
                      { return processNoiseCovariance(this->m_config); });
        postNormalise();
    }

    void AttitudeEkf::stepUpdateAccel(double ax, double ay, double az)
    {
        // Measurement vector
        const VecZ<NZ> z{ax, ay, az};
        // Difference between measurement magnitude and necessary for update
        const double excess =
            std::abs(z.norm() - std::abs(Calibration::GRAVITY_MSS));

        // Reject measurement if linear acceleration is detected
        if (excess > m_config.linearAccelThreshold)
        {
            return;
        }

        // Adaptive measurement noise
        const double rScale = 1.0 + (excess * m_config.adaptRScale) *
                                        (excess * m_config.adaptRScale);
        // Measurement noise covariance
        const MatZZ<NZ> R = MatZZ<NZ>::Identity() * m_config.accelR * rScale;

        // Compute residual/innovation
        const VecX &x = this->getState();
        const MatXX &P = this->getCovariance();
        const MatZX<NZ> H = measurementJacobian(x);
        const MatZZ<NZ> S = H * P * H.transpose() + R;
        const VecZ<NZ> y = z - measurementModel(x);
        // Compute Mahalanobis distance of residual and reject if too large
        const double d2 =
            static_cast<double>((y.transpose() * S.inverse() * y)(0));
        if (d2 > m_config.chi2Gate)
        {
            return;
        }

        // Update the measurement
        this->template update<NZ>(z, R, measurementModel, measurementJacobian);
        postNormalise();
    }

    Calibration::Vector<4> AttitudeEkf::getQuat() const
    {
        auto &s = this->getState();
        return {s(0), s(1), s(2), s(3)};
    }

    Calibration::Vector<3> AttitudeEkf::getBias() const
    {
        auto &s = this->getState();
        return {s(4), s(5), s(6)};
    }

    CdEkf<double, 7, 3>::VecX AttitudeEkf::makeX0(
        const AttitudeEkfConfig &config, double ax, double ay, double az)
    {
        // Initialize quat and biases to 0
        VecX x = VecX::Zero();

        const double accelNorm = std::sqrt(ax * ax + ay * ay + az * az);
        // Invalid accel measurement, return default state
        if (accelNorm < 1e-6 ||
            std::abs(accelNorm - std::abs(Calibration::GRAVITY_MSS)) >
                config.linearAccelThreshold)
        {
            x(0) = 1.0; // unit quaternion
            return x;
        }
        ax /= accelNorm;
        ay /= accelNorm;
        az /= accelNorm;

        // Estimate initial attitude from accel measurement, assuming only
        // gravity is measured
        x(0) = 1.0 - az; // qw
        x(1) = -ay;      // qx
        x(2) = ax;       // qy
        // qz = 0 since we assume no initial yaw

        // Handle the singularity (Happens when az = 1.0, i.e., upside down)
        if (x(0) < 1e-6)
        {
            x(0) = 0.0;
            x(1) = 1.0; // 180 degree rotation about x-axis
            x(2) = 0.0;
            // qz = 0 since we assume no initial yaw
        }

        // normalise quaternion
        x.segment<4>(0) = Calibration::normaliseQuat(x.segment<4>(0));

        return x;
    }

    CdEkf<double, 7, 3>::MatXX
    AttitudeEkf::makeP0(const AttitudeEkfConfig &config)
    {
        MatXX P = MatXX::Zero();
        P(0, 0) = P(1, 1) = P(2, 2) = P(3, 3) = config.quatP0;
        P(4, 4) = P(5, 5) = P(6, 6) = config.biasP0;
        return P;
    }

    CdEkf<double, 7, 3>::VecX
    AttitudeEkf::propagateState(const VecX &x, const VecU &u, double dt)
    {
        auto f = [&](const VecX &x, double /*t*/)
        {
            // w = w_meas - bias
            const double p = u(0) - x(4);
            const double q = u(1) - x(5);
            const double r = u(2) - x(6);

            // Quaternion kinematics: q̇ = ½ Ω(ω) q
            VecX xdot = VecX::Zero();
            xdot(0) = 0.5 * (-p * x(1) - q * x(2) - r * x(3)); // q̇w
            xdot(1) = 0.5 * (p * x(0) + r * x(2) - q * x(3));  // q̇x
            xdot(2) = 0.5 * (q * x(0) - r * x(1) + p * x(3));  // q̇y
            xdot(3) = 0.5 * (r * x(0) + q * x(1) - p * x(2));  // q̇z
            return xdot;
        };

        VecX xn = Calibration::integrateRk4<VecX, double>(f, x, 0.0, dt);

        // Keep quaternion unit-length
        xn.segment<4>(0) = Calibration::normaliseQuat(xn.segment<4>(0));
        return xn;
    }

    CdEkf<double, 7, 3>::MatXX AttitudeEkf::stateProcessJacobian(const VecX &x,
                                                                 const VecU &u)
    {
        MatXX Fc = MatXX::Zero();

        // ∂q̇/∂q  =  ½ Ω(ω)
        const double p = u(0) - x(4);
        const double q = u(1) - x(5);
        const double r = u(2) - x(6);
        Fc(0, 1) = -0.5 * p;
        Fc(0, 2) = -0.5 * q;
        Fc(0, 3) = -0.5 * r;
        Fc(1, 0) = 0.5 * p;
        Fc(1, 2) = 0.5 * r;
        Fc(1, 3) = -0.5 * q;
        Fc(2, 0) = 0.5 * q;
        Fc(2, 1) = -0.5 * r;
        Fc(2, 3) = 0.5 * p;
        Fc(3, 0) = 0.5 * r;
        Fc(3, 1) = 0.5 * q;
        Fc(3, 2) = -0.5 * p;

        const double qw = x(0);
        const double qx = x(1);
        const double qy = x(2);
        const double qz = x(3);

        // ∂q̇/∂b  =  −∂q̇/∂ω  (ω = u−b, so ∂ω/∂b = −I)
        // bx column
        Fc(0, 4) = 0.5 * qx;
        Fc(1, 4) = -0.5 * qw;
        Fc(2, 4) = -0.5 * qz;
        Fc(3, 4) = 0.5 * qy;
        // by column
        Fc(0, 5) = 0.5 * qy;
        Fc(1, 5) = 0.5 * qz;
        Fc(2, 5) = -0.5 * qw;
        Fc(3, 5) = -0.5 * qx;
        // bz column
        Fc(0, 6) = 0.5 * qz;
        Fc(1, 6) = -0.5 * qy;
        Fc(2, 6) = 0.5 * qx;
        Fc(3, 6) = -0.5 * qw;

        // ∂ḃ/∂(anything) = 0  (already zero from MatXX::Zero())
        return Fc;
    }

    CdEkf<double, 7, 3>::MatXX
    AttitudeEkf::processNoiseCovariance(const AttitudeEkfConfig &config)
    {
        MatXX Qk = MatXX::Zero();
        Qk(0, 0) = Qk(1, 1) = Qk(2, 2) = Qk(3, 3) = config.quatQ;
        Qk(4, 4) = Qk(5, 5) = Qk(6, 6) = config.biasQ;
        return Qk;
    }

    CdEkf<double, 7, 3>::VecZ<3> AttitudeEkf::measurementModel(const VecX &x)
    {
        const VecZ<NZ> zhat =
            Calibration::rotFromQuat(x(0), x(1), x(2), x(3)).transpose() *
            VecZ<NZ>{0.0, 0.0, -Calibration::GRAVITY_MSS};
        return zhat;
    }

    CdEkf<double, 7, 3>::MatZX<3> AttitudeEkf::measurementJacobian(const VecX &x)
    {
        MatZX<NZ> Hk = MatZX<NZ>::Zero();

        const double qw = x(0);
        const double qx = x(1);
        const double qy = x(2);
        const double qz = x(3);

        const double scale = 2.0 * Calibration::GRAVITY_MSS;

        // Row 0: ∂hx/∂q
        Hk(0, 0) = scale * qy;
        Hk(0, 1) = -scale * qz;
        Hk(0, 2) = scale * qw;
        Hk(0, 3) = -scale * qx;

        // Row 1: ∂hy/∂q
        Hk(1, 0) = -scale * qx;
        Hk(1, 1) = -scale * qw;
        Hk(1, 2) = -scale * qz;
        Hk(1, 3) = -scale * qy;

        // Row 2: ∂hz/∂q
        Hk(2, 0) = -scale * qw;
        Hk(2, 1) = scale * qx;
        Hk(2, 2) = scale * qy;
        Hk(2, 3) = -scale * qz;

        // Cols 4-6 : ∂h/∂b = 0  (already zero)
        return Hk;
    }

    void AttitudeEkf::postNormalise()
    {
        VecX s = this->getState();
        s.segment<4>(0) = Calibration::normaliseQuat(s.segment<4>(0));
        this->setState(s);
    }
} // namespace Calibration