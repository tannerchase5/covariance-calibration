#include "DatasetIo.hpp"
#include <filesystem>
#include <iostream>

int main(int argc, char **argv)
{
    const std::filesystem::path dataset = argc > 1 ? argv[1] : "dataset";
    const std::filesystem::path config = argc > 2 ? argv[2] : "fields.json";
    try
    {
        const Calibration::Fields fields = Calibration::readFields(config);
        for (const auto &scenario : Calibration::SCENARIOS)
        {
            std::cout << scenario << "\n";
            Calibration::expandBall(dataset, scenario, fields);
            Calibration::expandSinger(dataset, scenario, fields);
            Calibration::expandAttitude(dataset, scenario, fields);
        }
    }
    catch (const std::exception &e)
    {
        std::cerr << "error: " << e.what() << "\n"
                  << "usage: expand_dataset [dataset dir] [fields.json]\n";
        return 1;
    }
    return 0;
}
