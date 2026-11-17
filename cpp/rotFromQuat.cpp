#include "rotFromQuat.hpp"

namespace Calibration
{
    Calibration::Matrix<3, 3> rotFromQuat(double qw, double qx, double qy, double qz)
    {
        Calibration::Matrix<3, 3> R;
        R(0, 0) = qw * qw + qx * qx - qy * qy - qz * qz;
        R(0, 1) = 2.0 * (qx * qy - qw * qz);
        R(0, 2) = 2.0 * (qx * qz + qw * qy);
        R(1, 0) = 2.0 * (qx * qy + qw * qz);
        R(1, 1) = qw * qw - qx * qx + qy * qy - qz * qz;
        R(1, 2) = 2.0 * (qy * qz - qw * qx);
        R(2, 0) = 2.0 * (qx * qz - qw * qy);
        R(2, 1) = 2.0 * (qy * qz + qw * qx);
        R(2, 2) = qw * qw - qx * qx - qy * qy + qz * qz;
        return R;
    }
} // namespace Calibration