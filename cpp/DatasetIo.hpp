#ifndef CALIBRATION_DATASET_IO_HPP
#define CALIBRATION_DATASET_IO_HPP

#include "Common.hpp"
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace Calibration
{
    /** @brief field name, whether it is written to the output */
    using Fields = std::map<std::string, bool>;

    /** @brief scenario folders in each dataset stream */
    inline const std::vector<std::string> SCENARIOS{"nominal", "noise_mismatch", "unmodeled",
                                                    "nongaussian", "timing", "mixed"};

    /**
     * @brief reads the field selection: a flat JSON object of name: bool
     * @param path config file
     */
    Fields readFields(const std::filesystem::path &path);

    /**
     * @struct Csv
     * @brief numeric CSV table, blank cells read as NaN
     */
    struct Csv
    {
        std::map<std::string, std::size_t> columns;
        std::vector<std::vector<double>> rows;

        double get(std::size_t row, const std::string &name) const;
        bool has(std::size_t row, const std::string &name) const;
        Eigen::VectorXd vec(std::size_t row, const std::vector<std::string> &names) const;
    };

    /**
     * @brief reads a CSV with a header row as float32 values; non-numeric
     * cells (e.g. split names) also read as NaN
     * @param path csv file
     */
    Csv readCsv(const std::filesystem::path &path);

    /**
     * @class NpzTable
     * @brief named columns, one row per update, written as an uncompressed
     * numpy .npz (float32, int32 for indices). Disabled fields are skipped.
     */
    class NpzTable
    {
    public:
        explicit NpzTable(const Fields &fields) : m_fields(fields) {}

        void scalar(const std::string &name, double value);
        void integer(const std::string &name, double value);
        void vector(const std::string &name, const Eigen::VectorXd &v);
        void matrix(const std::string &name, const Eigen::MatrixXd &m);
        /** @brief symmetric matrix as its upper triangle, row-major */
        void upper(const std::string &name, const Eigen::MatrixXd &m);

        void write(const std::filesystem::path &path) const;

    private:
        struct Column
        {
            std::vector<int> shape;
            bool isInt{false};
            std::vector<float> values;
        };

        void add(const std::string &name, const std::vector<int> &shape,
                 const std::vector<double> &values, bool isInt);

        const Fields &m_fields;
        std::vector<std::string> m_order;
        std::map<std::string, Column> m_columns;
    };

    /**
     * @brief runs Ball1DEkf over dataset/ball1d/<scenario> and writes its
     * filter.npz
     */
    void expandBall(const std::filesystem::path &dataset, const std::string &scenario,
                    const Fields &fields);

    /**
     * @brief runs Singer9DEkf over dataset/singer9d/<scenario> and writes its
     * filter.npz
     */
    void expandSinger(const std::filesystem::path &dataset, const std::string &scenario,
                      const Fields &fields);

    /**
     * @brief runs AttitudeEkf, and AngRateEkf cascaded on gyro minus the
     * attitude filter's bias estimate (as in flight), over
     * dataset/attitude/<scenario>; writes attitude/ and angrate/ filter.npz
     */
    void expandAttitude(const std::filesystem::path &dataset, const std::string &scenario,
                        const Fields &fields);
} // namespace Calibration

#endif /* CALIBRATION_DATASET_IO_HPP */
