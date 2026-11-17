#ifndef CALIBRATION_NORMALIZE_QUAT_HPP
#define CALIBRATION_NORMALIZE_QUAT_HPP

#include "Common.hpp"

namespace Calibration
{
    /**
     * @brief normalises a quaternion vector to unit length, if norm is above a
     * small threshold
     * @param x quaternion vector to normalise, in the form [qw qx qy qz]
     * @returns normalised quaternion vector, or input if norm is too small to
     * avoid numerical issues
     */
    Calibration::Vector<4> normaliseQuat(Calibration::Vector<4> x);
} // namespace Calibration

#endif /* CALIBRATION_NORMALIZE_QUAT_HPP */