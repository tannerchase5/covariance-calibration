#include "DatasetIo.hpp"
#include "AngRateEkf.hpp"
#include "AttitudeEkf.hpp"
#include "Ball1DEkf.hpp"
#include "Singer9DEkf.hpp"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <regex>
#include <sstream>
#include <stdexcept>

namespace Calibration
{
    namespace fs = std::filesystem;

    // ------------------------------------------------------------------
    // Input: field selection and CSV
    // ------------------------------------------------------------------

    Fields readFields(const fs::path &path)
    {
        std::ifstream in(path);
        if (!in)
        {
            throw std::runtime_error("cannot open " + path.string());
        }
        const std::string text((std::istreambuf_iterator<char>(in)), {});
        const std::regex entry("\"(\\w+)\"\\s*:\\s*(true|false)");
        Fields fields;
        for (auto it = std::sregex_iterator(text.begin(), text.end(), entry);
             it != std::sregex_iterator(); ++it)
        {
            fields[(*it)[1]] = (*it)[2] == "true";
        }
        return fields;
    }

    double Csv::get(std::size_t row, const std::string &name) const
    {
        return rows[row][columns.at(name)];
    }

    bool Csv::has(std::size_t row, const std::string &name) const
    {
        return !std::isnan(get(row, name));
    }

    Eigen::VectorXd Csv::vec(std::size_t row, const std::vector<std::string> &names) const
    {
        Eigen::VectorXd v(names.size());
        for (std::size_t i = 0; i < names.size(); ++i)
        {
            v(i) = get(row, names[i]);
        }
        return v;
    }

    Csv readCsv(const fs::path &path)
    {
        std::ifstream in(path);
        if (!in)
        {
            throw std::runtime_error("cannot open " + path.string());
        }
        Csv csv;
        std::string line;
        auto next = [&]()
        {
            const bool ok = static_cast<bool>(std::getline(in, line));
            if (!line.empty() && line.back() == '\r')
            {
                line.pop_back(); // CRLF checkouts
            }
            return ok;
        };
        next();
        std::stringstream header(line);
        for (std::string name; std::getline(header, name, ',');)
        {
            const std::size_t index = csv.columns.size();
            csv.columns[name] = index;
        }
        while (next())
        {
            std::vector<double> row;
            std::stringstream cells(line + ",");
            for (std::string cell; std::getline(cells, cell, ',');)
            {
                // stored values are float32
                char *end = nullptr;
                const double value = std::strtof(cell.c_str(), &end);
                row.push_back(end != cell.c_str() && *end == '\0'
                                  ? value
                                  : std::numeric_limits<double>::quiet_NaN());
            }
            csv.rows.push_back(row);
        }
        return csv;
    }

    // ------------------------------------------------------------------
    // Output: .npz table
    // ------------------------------------------------------------------

    void NpzTable::scalar(const std::string &name, double value)
    {
        add(name, {}, {value}, false);
    }

    void NpzTable::integer(const std::string &name, double value)
    {
        add(name, {}, {value}, true);
    }

    void NpzTable::vector(const std::string &name, const Eigen::VectorXd &v)
    {
        add(name, {static_cast<int>(v.size())}, {v.data(), v.data() + v.size()}, false);
    }

    void NpzTable::matrix(const std::string &name, const Eigen::MatrixXd &m)
    {
        std::vector<double> values;
        for (int r = 0; r < m.rows(); ++r)
        {
            for (int c = 0; c < m.cols(); ++c)
            {
                values.push_back(m(r, c));
            }
        }
        add(name, {static_cast<int>(m.rows()), static_cast<int>(m.cols())}, values, false);
    }

    void NpzTable::upper(const std::string &name, const Eigen::MatrixXd &m)
    {
        std::vector<double> values;
        for (int r = 0; r < m.rows(); ++r)
        {
            for (int c = r; c < m.cols(); ++c)
            {
                values.push_back(m(r, c));
            }
        }
        add(name, {static_cast<int>(values.size())}, values, false);
    }

    void NpzTable::add(const std::string &name, const std::vector<int> &shape,
                       const std::vector<double> &values, bool isInt)
    {
        const auto field = m_fields.find(name);
        if (field == m_fields.end() || !field->second)
        {
            return;
        }
        if (!m_columns.count(name))
        {
            m_order.push_back(name);
            m_columns[name] = {shape, isInt, {}};
        }
        auto &column = m_columns[name].values;
        for (const double v : values)
        {
            column.push_back(static_cast<float>(v));
        }
    }

    namespace
    {
        void put16(std::string &s, std::uint32_t v)
        {
            s += static_cast<char>(v & 0xff);
            s += static_cast<char>((v >> 8) & 0xff);
        }

        void put32(std::string &s, std::uint32_t v)
        {
            put16(s, v & 0xffff);
            put16(s, v >> 16);
        }

        std::uint32_t crc32(const std::string &data)
        {
            std::uint32_t crc = 0xffffffff;
            for (const unsigned char byte : data)
            {
                crc ^= byte;
                for (int i = 0; i < 8; ++i)
                {
                    crc = (crc >> 1) ^ (0xedb88320 & (0u - (crc & 1)));
                }
            }
            return ~crc;
        }
    } // namespace

    void NpzTable::write(const fs::path &path) const
    {
        fs::create_directories(path.parent_path());
        std::ofstream out(path, std::ios::binary);
        std::string directory;
        for (const auto &name : m_order)
        {
            // .npy: magic, version 1.0, header padded to 64 bytes, data
            const Column &c = m_columns.at(name);
            std::size_t width = 1;
            for (const int n : c.shape)
            {
                width *= static_cast<std::size_t>(n);
            }
            std::string shape = "(" + std::to_string(c.values.size() / width) + ",";
            for (const int n : c.shape)
            {
                shape += " " + std::to_string(n) + ",";
            }
            if (!c.shape.empty())
            {
                shape.pop_back();
            }
            std::string header = "{'descr': '" + std::string(c.isInt ? "<i4" : "<f4") +
                                 "', 'fortran_order': False, 'shape': " + shape + "), }";
            header += std::string(63 - (10 + header.size()) % 64, ' ') + "\n";
            std::string npy = "\x93NUMPY\x01";
            npy += '\0';
            put16(npy, static_cast<std::uint32_t>(header.size()));
            npy += header;
            for (const float v : c.values)
            {
                std::uint32_t bits;
                if (c.isInt)
                {
                    bits = static_cast<std::uint32_t>(static_cast<std::int32_t>(v));
                }
                else
                {
                    std::memcpy(&bits, &v, sizeof(bits));
                }
                put32(npy, bits);
            }

            // zip entry (stored, no compression)
            const std::string file = name + ".npy";
            const std::uint32_t crc = crc32(npy);
            const auto offset = static_cast<std::uint32_t>(out.tellp());
            std::string local;
            put32(local, 0x04034b50);
            put16(local, 20);
            put16(local, 0);
            put16(local, 0);
            put32(local, 0);
            put32(local, crc);
            put32(local, static_cast<std::uint32_t>(npy.size()));
            put32(local, static_cast<std::uint32_t>(npy.size()));
            put16(local, static_cast<std::uint32_t>(file.size()));
            put16(local, 0);
            out << local << file << npy;

            put32(directory, 0x02014b50);
            put16(directory, 20);
            directory += local.substr(4, 26);
            put16(directory, 0);
            put16(directory, 0);
            put16(directory, 0);
            put32(directory, 0);
            put32(directory, offset);
            directory += file;
        }
        const auto start = static_cast<std::uint32_t>(out.tellp());
        std::string end;
        put32(end, 0x06054b50);
        put32(end, 0);
        put16(end, static_cast<std::uint32_t>(m_order.size()));
        put16(end, static_cast<std::uint32_t>(m_order.size()));
        put32(end, static_cast<std::uint32_t>(directory.size()));
        put32(end, start);
        put16(end, 0);
        out << directory << end;
    }

    // ------------------------------------------------------------------
    // Logging: one table row per applied update
    // ------------------------------------------------------------------

    namespace
    {
        /**
         * @struct Step
         * @brief bookkeeping between applied updates
         */
        struct Step
        {
            int runId{0};
            int k{0};
            double t{0.0};
            double dtSinceUpdate{0.0};
            int nPredicts{0};

            void predicted(double dt)
            {
                t += dt;
                dtSinceUpdate += dt;
                ++nPredicts;
            }

            void updated()
            {
                dtSinceUpdate = 0.0;
                nPredicts = 0;
            }
        };

        /**
         * @brief logs one applied update; call right after the update
         * @param xPrior state before the update
         * @param pPrior covariance before the update
         * @param hasControl false for filters with no control input (u logged as 0)
         */
        template <class Ekf>
        void logUpdate(NpzTable &table, const Step &step, const Eigen::VectorXd &xTrue,
                       const Eigen::VectorXd &xPrior, const Eigen::MatrixXd &pPrior,
                       const Ekf &ekf, bool hasControl = true)
        {
            const auto &pr = ekf.getLastPredict();
            const auto &ur = ekf.getLastUpdate();
            const Eigen::VectorXd xPost = ekf.getState();
            const Eigen::MatrixXd pPost = ekf.getCovariance();
            const Eigen::VectorXd ePrior = xTrue - xPrior;
            const Eigen::VectorXd ePost = xTrue - xPost;

            table.integer("run_id", step.runId);
            table.integer("k", step.k);
            table.scalar("t", step.t);
            table.scalar("dt", pr.dt);
            table.scalar("dt_since_update", step.dtSinceUpdate);
            table.integer("n_predicts", step.nPredicts);
            table.vector("u", hasControl ? Eigen::VectorXd(pr.u)
                                         : Eigen::VectorXd(Eigen::VectorXd::Zero(pr.u.size())));
            table.vector("x_true", xTrue);
            table.vector("x_mid", pr.xMid);
            table.matrix("F", pr.F);
            table.matrix("N", pr.N);
            table.matrix("M", pr.M);
            table.upper("Qd", pr.Qd);
            table.vector("x_prior", xPrior);
            table.upper("P_prior", pPrior);
            table.vector("z", ur.z);
            table.vector("zhat", ur.zhat);
            table.vector("y", ur.y);
            table.matrix("H", ur.H);
            table.upper("R", ur.R);
            table.upper("S", ur.S);
            table.matrix("K", ur.K);
            table.vector("x_post", xPost);
            table.upper("P_post", pPost);
            table.vector("e_prior", ePrior);
            table.vector("e_post", ePost);
            table.scalar("nees_prior", ePrior.dot(pPrior.ldlt().solve(ePrior)));
            table.scalar("nees_post", ePost.dot(pPost.ldlt().solve(ePost)));
            table.scalar("nis", ur.y.dot(ur.S.ldlt().solve(ur.y)));
        }

        /** @brief calls f(first, end) for each run's block of sim.csv rows */
        template <class F>
        void forEachRun(const Csv &sim, F f)
        {
            for (std::size_t first = 0; first < sim.rows.size();)
            {
                std::size_t end = first;
                while (end < sim.rows.size() && sim.get(end, "run_id") == sim.get(first, "run_id"))
                {
                    ++end;
                }
                f(first, end);
                first = end;
            }
        }

        std::chrono::steady_clock::time_point clockAt(double t)
        {
            return std::chrono::steady_clock::time_point(
                std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                    std::chrono::duration<double>(t)));
        }
    } // namespace

    // ------------------------------------------------------------------
    // Expansion: run each filter over its stream
    // ------------------------------------------------------------------

    void expandBall(const fs::path &dataset, const std::string &scenario,
                    const Fields &fields)
    {
        const Csv sim = readCsv(dataset / "ball1d" / scenario / "sim.csv");
        const Csv runs = readCsv(dataset / "ball1d" / scenario / "runs.csv");
        NpzTable table(fields);
        std::size_t run = 0;
        forEachRun(sim, [&](std::size_t first, std::size_t end)
                   {
            Ball1DEkf ekf(Ball1DEkfConfig{}, runs.get(run, "filter_p0"),
                          runs.get(run, "filter_v0"));
            Step step{static_cast<int>(runs.get(run++, "run_id"))};
            for (std::size_t r = first; r < end; ++r)
            {
                ekf.stepPredict(sim.get(r, "dt"));
                step.predicted(sim.get(r, "dt"));
                if (!sim.has(r, "z"))
                {
                    continue;
                }
                const Eigen::VectorXd xPrior = ekf.getState();
                const Eigen::MatrixXd pPrior = ekf.getCovariance();
                ekf.stepUpdatePosition(sim.get(r, "z"));
                step.k = static_cast<int>(sim.get(r, "k"));
                logUpdate(table, step, sim.vec(r, {"p", "v"}), xPrior, pPrior, ekf);
                step.updated();
            } });
        table.write(dataset / "ball1d" / scenario / "filter.npz");
    }

    void expandSinger(const fs::path &dataset, const std::string &scenario,
                      const Fields &fields)
    {
        const Csv sim = readCsv(dataset / "singer9d" / scenario / "sim.csv");
        const Csv runs = readCsv(dataset / "singer9d" / scenario / "runs.csv");
        NpzTable table(fields);
        std::size_t run = 0;
        forEachRun(sim, [&](std::size_t first, std::size_t end)
                   {
            Singer9DEkf ekf(Singer9DEkfConfig{},
                            runs.vec(run, {"filter_px", "filter_py", "filter_pz"}),
                            runs.vec(run, {"filter_vx", "filter_vy", "filter_vz"}));
            Step step{static_cast<int>(runs.get(run++, "run_id"))};
            for (std::size_t r = first; r < end; ++r)
            {
                ekf.stepPredict(sim.get(r, "dt"));
                step.predicted(sim.get(r, "dt"));
                if (!sim.has(r, "range"))
                {
                    continue;
                }
                const Eigen::VectorXd xPrior = ekf.getState();
                const Eigen::MatrixXd pPrior = ekf.getCovariance();
                ekf.stepUpdateRadar(sim.get(r, "range"), sim.get(r, "azimuth"),
                                    sim.get(r, "elevation"));
                step.k = static_cast<int>(sim.get(r, "k"));
                logUpdate(table, step,
                          sim.vec(r, {"px", "py", "pz", "vx", "vy", "vz", "ax", "ay", "az"}),
                          xPrior, pPrior, ekf);
                step.updated();
            } });
        table.write(dataset / "singer9d" / scenario / "filter.npz");
    }

    void expandAttitude(const fs::path &dataset, const std::string &scenario,
                        const Fields &fields)
    {
        const Csv sim = readCsv(dataset / "attitude" / scenario / "sim.csv");
        NpzTable table(fields);
        NpzTable rateTable(fields);
        forEachRun(sim, [&](std::size_t first, std::size_t end)
                   {
            // k = 0: the attitude filter initialises from the first accel sample
            const Eigen::VectorXd a0 = sim.vec(first, {"ax", "ay", "az"});
            AttitudeEkf ekf(AttitudeEkfConfig{}, a0(0), a0(1), a0(2));
            AngRateEkf rate(AngRateConfig{});
            Step step{static_cast<int>(sim.get(first, "run_id"))};
            rate.step(clockAt(0.0), sim.vec(first, {"gx", "gy", "gz"}) - ekf.getBias());

            for (std::size_t r = first + 1; r < end; ++r)
            {
                const double dt = sim.get(r, "dt");
                const Eigen::VectorXd g = sim.vec(r, {"gx", "gy", "gz"});
                step.k = static_cast<int>(sim.get(r, "k"));
                ekf.stepPredict(g(0), g(1), g(2), dt);
                step.predicted(dt);
                if (sim.has(r, "ax"))
                {
                    const Eigen::VectorXd xPrior = ekf.getState();
                    const Eigen::MatrixXd pPrior = ekf.getCovariance();
                    const auto count = ekf.getLastUpdate().count;
                    ekf.stepUpdateAccel(sim.get(r, "ax"), sim.get(r, "ay"), sim.get(r, "az"));
                    // updates rejected by the filter's gates produce no row
                    if (ekf.getLastUpdate().count != count)
                    {
                        logUpdate(table, step,
                                  sim.vec(r, {"qw", "qx", "qy", "qz", "bx", "by", "bz"}),
                                  xPrior, pPrior, ekf);
                        step.updated();
                    }
                }

                // step() predicts and updates in one call, so recover the
                // prior from its records: x- = x+ - K y, P- = M P M^T + Qd
                const Eigen::MatrixXd pLast = rate.getCovariance();
                rate.step(clockAt(step.t), g - ekf.getBias());
                const auto &pr = rate.getLastPredict();
                const auto &ur = rate.getLastUpdate();
                Eigen::MatrixXd pPrior = pr.M * pLast * pr.M.transpose() + pr.Qd;
                pPrior = 0.5 * (pPrior + pPrior.transpose());
                logUpdate(rateTable, {step.runId, step.k, step.t, dt, 1},
                          sim.vec(r, {"wx", "wy", "wz", "alpha_x", "alpha_y", "alpha_z"}),
                          rate.getState() - ur.K * ur.y, pPrior, rate, false);
            } });
        table.write(dataset / "attitude" / scenario / "filter.npz");
        rateTable.write(dataset / "angrate" / scenario / "filter.npz");
    }
} // namespace Calibration
