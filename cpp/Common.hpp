#ifndef CALIBRATION_COMMON_HPP
#define CALIBRATION_COMMON_HPP

#include <Eigen/Dense>

namespace Calibration
{
    template <int N>
    using Vector = Eigen::Vector<double, N>;

    template <int M, int N>
    using Matrix = Eigen::Matrix<double, M, N>;

    static constexpr double PI{3.14159265358979323846};
    static constexpr double GRAVITY_MSS{9.80665};
} // namespace Calibration

#endif /* CALIBRATION_COMMON_HPP */
