#ifndef CALIBRATION_ANG_RATE_EKF_HPP
#define CALIBRATION_ANG_RATE_EKF_HPP

#include "CdEkf.hpp"
#include <chrono>

namespace Calibration
{
    struct AngRateConfig
    {
        /** @brief initial rate covariance */
        double rateP0{0.5};
        /** @brief rate process noise */
        double rateQ{1e-4};
        /** @brief initial accel covariance */
        double accelP0{5.0};
        /** @brief accel process noise */
        double accelQ{1e-2};
        /** @brief gyro measurement noise */
        double gyroR{0.01};
    };

    /**
     * @class AngRateEkf
     * @brief 6-state for body angular rates with acceleration approximation
     * State: x = [vel | accel] = [p q r | dp dq dr]
     * Measurement: z = [gx gy gz] (unbiased gyro measurements, [rad/s], body
     * frame where body frame is right-handed, with x forward, y right, z down
     */
    class AngRateEkf : public CdEkf<double, 6, 1>
    {
    public:
        /**
         * @brief constructor initializing config and state
         * @param config ekf configuration parameters
         */
        AngRateEkf(const AngRateConfig &config);

        /**
         * @brief update the filter with a measurement
         * @param time measurement time of validity
         * @param measurement unbiased gyro measurements [gx gy gz] [rad/s],
         * body frame
         */
        void step(const std::chrono::steady_clock::time_point &time,
                  const Calibration::Vector<3> &measurement);

        /**
         * @brief get current estimate of body angular rates [p q r]
         * @returns estimate of body angular rates [p q r]
         */
        Calibration::Vector<3> getRates() const;

    private:
        /**
         * @brief predict the filter forward in time
         * @param dt how far in seconds to step the filter
         */
        void stepPredict(double dt);
        /**
         * @brief update the filter with a measurement
         * @param z measurement to update the filter with [gx gy gz]
         */
        void stepUpdate(const Calibration::Vector<3> &z);

        /**
         * @brief create initial state vector
         */
        static VecX makeX0();
        /**
         * @brief create initial covariance matrix
         * @param config ekf configuration parameters
         */
        static MatXX makeP0(const AngRateConfig &config);

        /** @brief configuration parameters */
        const AngRateConfig m_config;
        /** @brief time of last measurement update */
        std::chrono::steady_clock::time_point m_lastTime{};
        /** @brief if filter/time has been initialized */
        bool m_init{false};
    };
} // namespace Calibration

#endif /* CALIBRATION_ANG_RATE_EKF_HPP */