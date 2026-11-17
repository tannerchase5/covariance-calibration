#ifndef CALIBRATION_ATTITUDE_EKF_HPP
#define CALIBRATION_ATTITUDE_EKF_HPP

#include "CdEkf.hpp"

namespace Calibration
{

    struct AttitudeEkfConfig
    {
        /** @brief initial quaternion covariance */
        double quatP0{0.1};
        /** @brief quaternion process noise */
        double quatQ{3e-4};
        /** @brief initial bias covariance */
        double biasP0{1e-4};
        /** @brief bias process noise */
        double biasQ{1e-6};
        /** @brief accelerometer measurement noise */
        double accelR{0.3};
        /** @brief hard threshold for gating accel measurements */
        double linearAccelThreshold{1.5};
        /** @brief chi^2 3-DOF mahalanobis threshold */
        double chi2Gate{6.251};
        /** @brief scale for measurement covariance once thresholded R *=
         * 1+(diff*this)^2*/
        double adaptRScale{100.0};
    };

    /**
     * @class AttitudeEkf
     * @brief 7-state EKF for attitude estimation with gyro bias estimation.
     * State: x = [quat | biases] = [qw qx qy qz | bx by bz]
     * Control: u = [gx gy gz] (raw gyro measurements, [rad/s], body frame)
     * Measurement: z = [ax ay az] (raw accel measurements [m/s/s], body frame)
     * Where:
     *  - quat is the body to NED quaternion
     *  - biases are gyro biases in the body frame
     *  - body frame is right-handed, with x forward, y right, z down
     */
    class AttitudeEkf : public CdEkf<double, 7, 3>
    {
    public:
        /**
         * @brief constructor initialising state from initial accel reading
         * @param config ekf configuration parameters
         * @param ax initial accel measurement x (m/s²)
         * @param ay initial accel measurement y (m/s²)
         * @param az initial accel measurement z (m/s²)
         */
        AttitudeEkf(const AttitudeEkfConfig &config,
                    double ax,
                    double ay,
                    double az);

        /**
         * @brief predicts filter forward to produce a-priori state estimate
         * @param gx raw gyro measurement x (rad/s)
         * @param gy raw gyro measurement y (rad/s)
         * @param gz raw gyro measurement z (rad/s)
         * @param dt time to predict forward (s)
         */
        void stepPredict(double gx, double gy, double gz, double dt);

        /**
         * @brief updates filter state with measurement to produce a-posteriori
         * state estimate
         * @param ax raw accel measurement x (m/s²)
         * @param ay raw accel measurement y (m/s²)
         * @param az raw accel measurement z (m/s²)
         * @note only applied update when |a| ≈ g (quasi-static, no linear
         * accel)
         */
        void stepUpdateAccel(double ax, double ay, double az);

        /**
         * @brief gets current attitude estimate as a quaternion (body to NED)
         * @returns 4D vector [qw qx qy qz]
         */
        Calibration::Vector<4> getQuat() const;
        /**
         * @brief gets current gyro bias estimate (body frame)
         * @returns 3D vector [bx by bz]
         */
        Calibration::Vector<3> getBias() const;

    private:
        /**
         * @brief create initial state vector
         * @param config ekf configuration parameters
         * @param ax initial accel measurement x (m/s²)
         * @param ay initial accel measurement y (m/s²)
         * @param az initial accel measurement z (m/s²)
         * @note initial attitude is estimated from accel measurement, assuming
         * only gravity is measured (quasi-static, no linear accel)
         */
        static VecX
        makeX0(const AttitudeEkfConfig &config, double ax, double ay, double az);
        /**
         * @brief create initial covariance matrix
         * @param config ekf configuration parameters
         */
        static MatXX makeP0(const AttitudeEkfConfig &config);

        /**
         * @brief state process model for prediction step f, propagating state
         * forward by dt given control u
         * @param x current state vector
         * @param u control vector (raw gyro measurements)
         * @param dt time to propagate forward (s)
         *
         *  q̇ = ½ Ω(ω)·q,   ω = u − b, ḃ = 0  (random-walk bias model)
         *
         *  Ω(ω) =  ⎡  0  -p  -q  -r ⎤
         *          ⎢  p   0   r  -q ⎥
         *          ⎢  q  -r   0   p ⎥
         *          ⎣  r   q  -p   0 ⎦
         */
        static VecX propagateState(const VecX &x, const VecU &u, double dt);
        /**
         * @brief continuous-time Jacobian of state process model, F
         * @param x current state vector
         * @param u control vector (raw gyro measurements)
         *
         * ∂q̇/∂q  = ½ Ω(ω)   (4×4 top-left block)
         *
         * ∂q̇/∂b  = −∂q̇/∂ω  (since ∂ω/∂b = −I₃)
         *  col bx: [+qx/2, -qw/2, -qz/2, +qy/2]ᵀ
         *  col by: [+qy/2, +qz/2, -qw/2, -qx/2]ᵀ
         *  col bz: [+qz/2, -qy/2, +qx/2, -qw/2]ᵀ
         */
        static MatXX stateProcessJacobian(const VecX &x, const VecU &u);
        /**
         * @brief process noise covariance, Q
         * @param config ekf configuration parameters
         */
        static MatXX processNoiseCovariance(const AttitudeEkfConfig &config);

        /** @brief number of measurement dimensions */
        static constexpr int NZ{3};
        /**
         * @brief measurement model for update step h, mapping state to expected
         * measurement
         * @param x current state vector
         * @returns expected measurement vector
         *
         * Measurement model (NED, gravity = [0,0,-G]):
         *   h(x) = Rᵀ·[0,0,-G]  =  [ -2G(qx*qz - qw*qy),
         *                           -2G(qy*qz + qw*qx),
         *                           -G(qw^2 - qx^2 - qy^2 + qz^2) ]
         */
        static VecZ<3> measurementModel(const VecX &x);
        /**
         * @brief measurement Jacobian for update step H, mapping state to
         * expected measurement
         * @param x current state vector
         * @returns measurement Jacobian matrix
         *
         * Measurement Jacobian ∂h/∂q (3x4):
         *  ∂hx: [2G·qy,  -2G·qz, 2G·qw,  -2G·qx]
         *  ∂hy: [ -2G·qx,  -2G·qw,  -2G·qz,  -2G·qy]
         *  ∂hz: [ -2G·qw,  2G·qx, 2G·qy,     -2G·qz]
         *  ∂h/∂b = 0  (bias doesn't enter measurement)
         */
        static MatZX<3> measurementJacobian(const VecX &x);

        /**
         * @brief normalises quaternion portion of state to unit length, to
         * prevent drift over time. Called after each predict and update step.
         */
        void postNormalise();

        /** @brief configuration parameters */
        const AttitudeEkfConfig m_config;
    };
} // namespace Calibration

#endif /* CALIBRATION_ATTITUDE_EKF_HPP */