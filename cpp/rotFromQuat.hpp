#ifndef CALIBRATION_ROT_FROM_QUAT_HPP
#define CALIBRATION_ROT_FROM_QUAT_HPP

#include "Common.hpp"

namespace Calibration
{
    /**
     * @brief Rotation matrix from unit quaternion q=[qw,qx,qy,qz].
     */
    Calibration::Matrix<3, 3> rotFromQuat(double qw, double qx, double qy, double qz);
} // namespace Calibration

#endif /* CALIBRATION_ROT_FROM_QUAT_HPP */