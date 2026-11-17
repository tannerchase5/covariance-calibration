#ifndef CALIBRATION_BALL_1D_EKF_HPP
#define CALIBRATION_BALL_1D_EKF_HPP

#include "CdEkf.hpp"

namespace Calibration
{

    struct Ball1DEkfConfig
    {
        /** @brief gravitational acceleration used by the model (m/s²) */
        double g{9.81};
        /** @brief initial position covariance (10 cm std dev) */
        double posP0{0.1 * 0.1};
        /** @brief initial velocity covariance (1 m/s std dev) */
        double velP0{1.0 * 1.0};
        /** @brief position process noise */
        double posQ{1e-4};
        /** @brief velocity process noise */
        double velQ{1e-2};
        /** @brief position measurement noise (5 cm std dev) */
        double posR{0.05 * 0.05};
    };

    /**
     * @class Ball1DEkf
     * @brief 2-state EKF for 1D vertical ball motion under gravity.
     * State: x = [p v] (position [m], velocity [m/s], up positive)
     * Control: u = [a] (additional acceleration [m/s²], 0 for a free toss)
     * Measurement: z = [p] (position [m])
     */
    class Ball1DEkf : public CdEkf<double, 2, 1>
    {
    public:
        /**
         * @brief constructor initialising state from an initial guess
         * @param config ekf configuration parameters
         * @param p0 initial position estimate (m)
         * @param v0 initial velocity estimate (m/s)
         */
        Ball1DEkf(const Ball1DEkfConfig &config, double p0, double v0);

        /**
         * @brief predicts filter forward to produce a-priori state estimate
         * @param dt time to predict forward (s)
         */
        void stepPredict(double dt);

        /**
         * @brief updates filter state with measurement to produce a-posteriori
         * state estimate
         * @param pMeas position measurement (m)
         */
        void stepUpdatePosition(double pMeas);

        /**
         * @brief gets current position estimate
         * @returns position (m)
         */
        double getPosition() const;
        /**
         * @brief gets current velocity estimate
         * @returns velocity (m/s)
         */
        double getVelocity() const;

    private:
        /**
         * @brief create initial state vector
         * @param p0 initial position estimate (m)
         * @param v0 initial velocity estimate (m/s)
         */
        static VecX makeX0(double p0, double v0);
        /**
         * @brief create initial covariance matrix
         * @param config ekf configuration parameters
         */
        static MatXX makeP0(const Ball1DEkfConfig &config);

        /**
         * @brief state process model for prediction step f, propagating state
         * forward by dt given control u (constant acceleration, Euler step)
         * @param x current state vector
         * @param u control vector (additional acceleration)
         * @param dt time to propagate forward (s)
         * @param g gravitational acceleration (m/s²)
         *
         *  ṗ = v,  v̇ = -g + a
         */
        static VecX propagateState(const VecX &x, const VecU &u, double dt, double g);
        /**
         * @brief continuous-time Jacobian of state process model, F
         * @param x current state vector
         * @param u control vector
         *
         *  F = ⎡ 0  1 ⎤
         *      ⎣ 0  0 ⎦
         */
        static MatXX stateProcessJacobian(const VecX &x, const VecU &u);
        /**
         * @brief process noise covariance, Q
         * @param config ekf configuration parameters
         */
        static MatXX processNoiseCovariance(const Ball1DEkfConfig &config);

        /** @brief number of measurement dimensions */
        static constexpr int NZ{1};
        /**
         * @brief measurement model for update step h, mapping state to expected
         * measurement
         * @param x current state vector
         * @returns expected measurement vector, h(x) = p
         */
        static VecZ<NZ> measurementModel(const VecX &x);
        /**
         * @brief measurement Jacobian for update step H
         * @param x current state vector
         * @returns measurement Jacobian matrix, H = [1 0]
         */
        static MatZX<NZ> measurementJacobian(const VecX &x);

        /** @brief configuration parameters */
        const Ball1DEkfConfig m_config;
    };
} // namespace Calibration

#endif /* CALIBRATION_BALL_1D_EKF_HPP */
