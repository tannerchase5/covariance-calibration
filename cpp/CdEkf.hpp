#ifndef CALIBRATION_CD_EKF_HPP
#define CALIBRATION_CD_EKF_HPP

#include "Common.hpp"
#include <functional>

namespace Calibration
{
    /**
     * @class CdEkf
     * @brief Template class for generic implementation of a continuous-discrete
     * extended kalman filter
     */
    template <class T, size_t NX, size_t NU>
    class CdEkf
    {
    public:
        // State type definitions
        using VecX = Calibration::Vector<NX>;
        using VecU = Calibration::Vector<NU>;
        using MatXX = Calibration::Matrix<NX, NX>;

        // Measurement type definitions
        template <size_t NZ>
        using VecZ = Calibration::Vector<NZ>;

        template <size_t NZ>
        using MatZZ = Calibration::Matrix<NZ, NZ>;

        template <size_t NZ>
        using MatZX = Calibration::Matrix<NZ, NX>;

        CdEkf(const VecX &x0, const MatXX &P0) : m_x(x0), m_P(P0) {}

        const VecX &getState() const { return m_x; }

        const MatXX &getCovariance() const { return m_P; }

        /** @brief internals of the most recent predict() call */
        struct PredictRecord
        {
            /** @brief number of predict() calls so far */
            unsigned long count{0};
            /** @brief time predicted forward (s) */
            double dt{0.0};
            /** @brief control used */
            VecU u{VecU::Zero()};
            /** @brief state at half step, where the Jacobian was evaluated */
            VecX xMid{VecX::Zero()};
            /** @brief continuous Jacobian at xMid */
            MatXX F{MatXX::Zero()};
            /** @brief (I - dt/2 F)^-1 */
            MatXX N{MatXX::Zero()};
            /** @brief N (I + dt/2 F) */
            MatXX M{MatXX::Zero()};
            /** @brief dt N Q N^T, process noise added to P */
            MatXX Qd{MatXX::Zero()};
        };

        /** @brief internals of the most recent update() call */
        struct UpdateRecord
        {
            /** @brief number of update() calls so far */
            unsigned long count{0};
            /** @brief measurement */
            Eigen::VectorXd z;
            /** @brief predicted measurement h(x-) */
            Eigen::VectorXd zhat;
            /** @brief innovation z - h(x-) */
            Eigen::VectorXd y;
            /** @brief measurement Jacobian */
            Eigen::MatrixXd H;
            /** @brief measurement noise covariance */
            Eigen::MatrixXd R;
            /** @brief innovation covariance */
            Eigen::MatrixXd S;
            /** @brief Kalman gain */
            Eigen::MatrixXd K;
        };

        const PredictRecord &getLastPredict() const { return m_lastPredict; }

        const UpdateRecord &getLastUpdate() const { return m_lastUpdate; }

    protected:
        /**
         * @brief predicts filter forward to produce a-priori state estimate
         * @param u control to use for prediction period (assumed constant)
         * @param dt time to predict forward (s)
         * @param f continuous state process model consuming current state,
         * control, and dt
         * @param F jacobean of state process model w.r.t states and controls
         * @param Q prediction process noise
         */
        void predict(const VecU &u,
                     double dt,
                     std::function<VecX(const VecX &, const VecU &, double)> f,
                     std::function<MatXX(const VecX &, const VecU &)> F,
                     std::function<MatXX(void)> Q)
        {
            // Compute half dt
            const double dth = dt * 0.5;
            // Compute state at half dt
            const VecX xh = f(m_x, u, dth);
            // Compute jacobean at half dt
            const MatXX J_12 = F(xh, u);

            // Finish integrating state
            m_x = f(xh, u, dth);
            // Update covariance
            const MatXX N_12 = (MatXX::Identity() - dth * J_12).inverse();
            const MatXX M_12 = N_12 * (MatXX::Identity() + dth * J_12);
            m_P = M_12 * m_P * M_12.transpose() +
                  dt * N_12 * Q() * N_12.transpose();
            // Enforce symmetry
            m_P = 0.5 * (m_P + m_P.transpose());

            // Record internals
            ++m_lastPredict.count;
            m_lastPredict.dt = dt;
            m_lastPredict.u = u;
            m_lastPredict.xMid = xh;
            m_lastPredict.F = J_12;
            m_lastPredict.N = N_12;
            m_lastPredict.M = M_12;
            m_lastPredict.Qd = dt * N_12 * Q() * N_12.transpose();
        }

        /**
         * @brief updates filter state with measurement
         * @param z measurement vector
         * @param R measurement covariance
         * @param f_h nonlinear state to measurement observation model
         * consuming state
         * @param f_H jacobean of observation model consuming state
         */
        template <size_t NZ>
        void update(const VecZ<NZ> &z,
                    const MatZZ<NZ> &R,
                    std::function<VecZ<NZ>(const VecX &)> f_h,
                    std::function<MatZX<NZ>(const VecX &)> f_H)
        {
            // Compute observation matrix
            const MatZX<NZ> H = f_H(m_x);
            // Compute residual (innovation)
            const VecZ<NZ> y = z - f_h(m_x);
            // Compute residual covariance
            const MatZZ<NZ> S = H * m_P * H.transpose() + R;
            // Compute kalman gain
            const Calibration::Matrix<NX, NZ> K = m_P * H.transpose() * S.inverse();

            // Record internals
            ++m_lastUpdate.count;
            m_lastUpdate.z = z;
            m_lastUpdate.zhat = f_h(m_x);
            m_lastUpdate.y = y;
            m_lastUpdate.H = H;
            m_lastUpdate.R = R;
            m_lastUpdate.S = S;
            m_lastUpdate.K = K;

            // Update state
            m_x += K * y;
            // Update covariance (Joseph form)
            const MatXX IKH = MatXX::Identity() - K * H;
            m_P = IKH * m_P * IKH.transpose() + K * R * K.transpose();
            // Enforce symmetry
            m_P = 0.5 * (m_P + m_P.transpose());
        }

        /**
         * @brief allow post-update normalisation step (e.g. for quaternions)
         * @param x state vector to normalise in-place
         */
        void setState(const VecX &x) { m_x = x; }

    private:
        /** @brief state estimate */
        VecX m_x{};
        /** @brief state covariance */
        MatXX m_P{};
        /** @brief internals of the most recent predict() */
        PredictRecord m_lastPredict{};
        /** @brief internals of the most recent update() */
        UpdateRecord m_lastUpdate{};
    };
} // namespace Calibration

#endif /* CALIBRATION_CD_EKF_HPP */