#include "normalizeQuat.hpp"

namespace Calibration
{
    Calibration::Vector<4> normaliseQuat(Calibration::Vector<4> x)
    {
        const double norm = x.norm();
        if (norm > 1e-9)
        {
            return x / norm;
        }
        return x;
    }
} // namespace Calibration