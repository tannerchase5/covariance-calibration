#ifndef CALIBRATION_SINGER_9D_EKF_HPP
#define CALIBRATION_SINGER_9D_EKF_HPP

#include "CdEkf.hpp"

namespace Calibration
{

    struct Singer9DEkfConfig
    {
        /** @brief initial position covariance (100 m std dev) */
        double posP0{100.0 * 100.0};
        /** @brief initial velocity covariance (50 m/s std dev) */
        double velP0{50.0 * 50.0};
        /** @brief initial acceleration covariance (3 m/s² std dev) */
        double accelP0{3.0 * 3.0};
        /** @brief maneuver (acceleration) correlation time constant τ (s) */
        double tau{20.0};
        /** @brief maneuver acceleration variance σm² ((m/s²)²); acceleration
         * process noise is Q = 2σm²/τ */
        double maneuverVar{3.0 * 3.0};
        /** @brief radar range measurement noise (10 m std dev) */
        double rangeR{10.0 * 10.0};
        /** @brief radar azimuth measurement noise (2 mrad std dev) */
        double azimuthR{2e-3 * 2e-3};
        /** @brief radar elevation measurement noise (2 mrad std dev) */
        double elevationR{2e-3 * 2e-3};
    };

    /**
     * @class Singer9DEkf
     * @brief 9-state EKF for 3D target tracking with a Singer acceleration
     * model and radar measurements.
     * State: x = [pos | vel | accel] = [px py pz | vx vy vz | ax ay az]
     * Measurement: z = [range azimuth elevation] ([m], [rad], [rad])
     * Where:
     *  - position is NED [m] relative to the radar at the origin
     *  - azimuth is measured from north (x) towards east (y)
     *  - elevation is positive above the radar (-z)
     */
    class Singer9DEkf : public CdEkf<double, 9, 1>
    {
    public:
        /**
         * @brief constructor initialising state from an initial guess
         * (acceleration initialised to zero)
         * @param config ekf configuration parameters
         * @param p0 initial position estimate, NED (m)
         * @param v0 initial velocity estimate, NED (m/s)
         */
        Singer9DEkf(const Singer9DEkfConfig &config,
                    const Calibration::Vector<3> &p0,
                    const Calibration::Vector<3> &v0);

        /**
         * @brief predicts filter forward to produce a-priori state estimate
         * @param dt time to predict forward (s)
         */
        void stepPredict(double dt);

        /**
         * @brief updates filter state with a radar measurement to produce
         * a-posteriori state estimate
         * @param range range to target (m)
         * @param azimuth azimuth to target (rad)
         * @param elevation elevation to target (rad)
         * @note azimuth innovation is wrapped to [-π, π]
         */
        void stepUpdateRadar(double range, double azimuth, double elevation);

        /**
         * @brief gets current position estimate (NED)
         * @returns 3D vector [px py pz] (m)
         */
        Calibration::Vector<3> getPosition() const;
        /**
         * @brief gets current velocity estimate (NED)
         * @returns 3D vector [vx vy vz] (m/s)
         */
        Calibration::Vector<3> getVelocity() const;
        /**
         * @brief gets current acceleration estimate (NED)
         * @returns 3D vector [ax ay az] (m/s²)
         */
        Calibration::Vector<3> getAcceleration() const;

    private:
        /**
         * @brief create initial state vector
         * @param p0 initial position estimate (m)
         * @param v0 initial velocity estimate (m/s)
         */
        static VecX makeX0(const Calibration::Vector<3> &p0,
                           const Calibration::Vector<3> &v0);
        /**
         * @brief create initial covariance matrix
         * @param config ekf configuration parameters
         */
        static MatXX makeP0(const Singer9DEkfConfig &config);

        /**
         * @brief state process model for prediction step f, propagating state
         * forward by dt, integrating the continuous model with RK4
         * @param x current state vector
         * @param u control vector (unused)
         * @param dt time to propagate forward (s)
         * @param tau maneuver time constant (s)
         *
         *  ṗ = v,  v̇ = a,  ȧ = -a/τ (+ w)
         */
        static VecX
        propagateState(const VecX &x, const VecU &u, double dt, double tau);
        /**
         * @brief continuous-time Jacobian of state process model, F
         * @param tau maneuver time constant (s)
         *
         *  F = ⎡ 0  I  0    ⎤
         *      ⎢ 0  0  I    ⎥
         *      ⎣ 0  0 -I/τ  ⎦
         */
        static MatXX stateProcessJacobian(double tau);
        /**
         * @brief process noise covariance, Q (continuous, acceleration only)
         * @param config ekf configuration parameters
         *
         *  Q = diag(0₃, 0₃, 2σm²/τ · I₃)
         */
        static MatXX processNoiseCovariance(const Singer9DEkfConfig &config);

        /** @brief number of measurement dimensions */
        static constexpr int NZ{3};
        /**
         * @brief measurement model for update step h, mapping state to expected
         * measurement
         * @param x current state vector
         * @returns expected measurement vector
         *
         *  ρ = sqrt(px² + py²),  r = sqrt(px² + py² + pz²)
         *  h(x) = [ r,  atan2(py, px),  atan2(-pz, ρ) ]
         */
        static VecZ<NZ> measurementModel(const VecX &x);
        /**
         * @brief measurement Jacobian for update step H
         * @param x current state vector
         * @returns measurement Jacobian matrix
         *
         *  ∂r/∂p   = [ px/r,  py/r,  pz/r ]
         *  ∂az/∂p  = [ -py/ρ²,  px/ρ²,  0 ]
         *  ∂el/∂p  = [ px·pz/(r²ρ),  py·pz/(r²ρ),  -ρ/r² ]
         *  ∂h/∂(v, a) = 0
         * @note singular when the target is directly above/below the radar
         * (ρ = 0)
         */
        static MatZX<NZ> measurementJacobian(const VecX &x);

        /**
         * @brief wraps an angle to [-π, π]
         * @param angle angle (rad)
         */
        static double wrapPi(double angle);

        /** @brief configuration parameters */
        const Singer9DEkfConfig m_config;
    };
} // namespace Calibration

#endif /* CALIBRATION_SINGER_9D_EKF_HPP */
