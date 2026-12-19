#include "terrain25d/OmplIntegration.hpp"
#include "terrain25d/SemExposure.hpp"
#include "terrain25d/RpBit.hpp"

#include <ompl/config.h>
#include <ompl/util/Console.h>
#include <boost/json.hpp>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <thread>

namespace bj = boost::json;
namespace fs = std::filesystem;
using namespace terrain25d;
using Clock = std::chrono::steady_clock;

double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

bj::value number(double x) {
    return std::isfinite(x) ? bj::value(x) : bj::value(nullptr);
}

void saveJson(const fs::path &file, const bj::value &value) {
    std::ofstream out(file);
    if (!out)
        throw std::runtime_error("cannot write " + file.string());
    out << bj::serialize(value) << '\n';
}

std::string utcTimestamp() {
    const auto now = std::chrono::system_clock::now();
    const auto milliseconds =
        std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
    const auto whole = std::chrono::system_clock::to_time_t(now);
    std::tm value = *std::gmtime(&whole);
    std::ostringstream out;
    out << std::put_time(&value, "%Y-%m-%dT%H:%M:%S") << '.' << std::setw(3) << std::setfill('0')
        << (milliseconds % 1000) << 'Z';

    return out.str();
}

void savePhase(const fs::path &output, const char *phase) {
    bj::object value{{"phase", phase}, {"updated_utc", utcTimestamp()}};
    if (std::string(phase) == "SOLVING")
        value["solve_started_utc"] = value["updated_utc"];
    const auto temporary = output / "phase.json.tmp", target = output / "phase.json";
    saveJson(temporary, value);

    // Only a diagnostic control file is replaced here; raw results are separate.
    std::error_code error;
    for (int attempt = 0; attempt < 10; ++attempt) {
#ifdef _WIN32
        // A parent reader can briefly hold this control file open on Windows.
        fs::remove(target, error);

        if (error) {
            if (attempt == 9)
                throw fs::filesystem_error("replace phase control file", target, error);

            std::this_thread::sleep_for(std::chrono::milliseconds(50 * (attempt + 1)));
            continue;
        }
#endif
        // POSIX rename replaces the control file atomically, with no missing gap.
        fs::rename(temporary, target, error);
        if (!error)
            return;
        if (attempt == 9)
            throw fs::filesystem_error("commit phase control file", temporary, target, error);
        std::this_thread::sleep_for(std::chrono::milliseconds(50 * (attempt + 1)));
    }
}

bj::object counterJson(const Counters &c, const PolicyCounters &p) {
    return {{"height_queries", c.height_queries},
            {"state_validity_calls", c.state_validity_calls},
            {"motion_cost_calls", p.motion_cost_calls},
            {"motion_validity_calls", c.motion_validity_calls},
            {"full_surface_cost_calls", c.full_surface_cost_calls},
            {"triangle_visits", c.triangle_visits},
            {"motion_heuristic_calls", p.motion_heuristic_calls},
            {"bvh_node_visits", c.bvh_node_visits},
            {"collision_candidates", c.collision_candidates},
            {"collision_narrow_checks", c.collision_narrow_checks},
            {"sampler_invalid_interval_calls", p.sampler_invalid_interval_calls},
            {"sampler_lower_bound_rejected_calls", p.sampler_lower_bound_rejected_calls},
            {"sampler_proposal_limit_calls", p.sampler_proposal_limit_calls},
            {"safety_state_checks", p.safety_state_checks},
            {"safety_motion_checks", p.safety_motion_checks},
            {"safety_geometry_rejections", p.safety_geometry_rejections},
            {"safety_support_rejections", p.safety_support_rejections},
            {"safety_risk_rejections", p.safety_risk_rejections},
            {"safety_slope_rejections", p.safety_slope_rejections},
            {"atlas_sample_proposals", p.atlas_sample_proposals},
            {"ellipse_sample_proposals", p.ellipse_sample_proposals},
            {"from_start_heuristic_calls", p.from_start_calls},
            {"to_goal_heuristic_calls", p.to_goal_calls},
            {"cost_to_go_calls", p.cost_to_go_calls},
            {"sampler_allocations", p.sampler_allocations},
            {"sampler_one_bound_calls", p.sampler_one_bound_calls},
            {"sampler_interval_calls", p.sampler_interval_calls},
            {"sampler_finite_bound_calls", p.sampler_finite_bound_calls},
            {"sample_proposals", p.sample_proposals},
            {"samples_returned_before_validity", p.samples_returned},
            {"rejected_bounds", p.rejected_bounds},
            {"rejected_nodata", p.rejected_nodata},
            {"rejected_heuristic", p.rejected_heuristic},
            {"sampler_exhausted_calls", p.exhausted_calls},
            {"informed_measure_calls", p.measure_calls},
            {"finite_bound_sample_proposals", p.finite_bound_sample_proposals},
            {"finite_bound_samples_returned", p.finite_bound_samples_returned},
            {"finite_bound_rejected_bounds", p.finite_bound_rejected_bounds},
            {"finite_bound_rejected_nodata", p.finite_bound_rejected_nodata},
            {"finite_bound_rejected_heuristic", p.finite_bound_rejected_heuristic}};
}

void savePath(const fs::path &directory, const std::vector<Point> &path, const Terrain &map) {
    fs::create_directories(directory);
    std::ofstream xy(directory / "path_xy.csv"), surface(directory / "path_surface.csv");
    xy << std::setprecision(17) << "x_m,y_m\n";
    surface << std::setprecision(17) << "x_m,y_m,z_m\n";
    for (auto q : path)
        xy << q.x << ',' << q.y << '\n';

    if (path.size() == 1) {
        double z = 0;
        if (!map.height(path[0], z))
            throw std::runtime_error("path NoData");
        surface << path[0].x << ',' << path[0].y << ',' << z << '\n';
    }

    for (std::size_t i = 1; i < path.size(); ++i) {
        auto edge = map.surfaceEdge(path[i - 1], path[i]);
        if (!edge.has_data)
            throw std::runtime_error("path contains NoData");

        for (std::size_t k = i == 1 ? 0 : 1; k < edge.points.size(); ++k) {
            auto p = edge.points[k];
            surface << p.x << ',' << p.y << ',' << p.z << '\n';
        }
    }
}

SemExposureConfig parseSemExposure(const bj::object &value) {
    for (const auto &entry : value)
        if (entry.key() != "lambda" && entry.key() != "risk_scale")
            throw std::runtime_error("unknown sem_exposure field: " + std::string(entry.key()));

    SemExposureConfig config;
    if (const auto *weight = value.if_contains("lambda"))
        config.lambda = bj::value_to<double>(*weight);
    if (const auto *scale = value.if_contains("risk_scale"))
        config.risk_scale = bj::value_to<double>(*scale);

    if (!std::isfinite(config.lambda) || config.lambda < 0. || config.risk_scale != 40.)
        throw std::runtime_error(
            "sem_exposure requires finite nonnegative lambda and risk_scale40");
    return config;
}

void addMetrics(bj::object &target, const bj::object &metrics) {
    for (const auto &field : metrics)
        target[field.key()] = field.value();
}

#include "RpBitWorker.inc"
#include "RpRefineReplayWorker.inc"
#include "RpBitFastWorker.inc"
#include "RpLatticeWorker.inc"
#include "RpOmplWorker.inc"

int main(int argc, char **argv) {
    try {
        if (argc != 3)
            throw std::runtime_error("usage: terrain_benchmark REQUEST.json OUTPUT_DIRECTORY");

        std::ifstream input(argv[1]);
        std::stringstream buffer;
        buffer << input.rdbuf();
        auto request = bj::parse(buffer.str()).as_object();
        fs::path output(argv[2]);
        fs::create_directories(output);
        const bool cloudHandshake = request.if_contains("cloud_phase_handshake") &&
                                    bj::value_to<bool>(request.at("cloud_phase_handshake"));
        if (cloudHandshake)
            savePhase(output, "SETUP");
        auto logname = (output / "ompl.log").string();
        ompl::msg::OutputHandlerFile omplLog(logname.c_str());
        ompl::msg::useOutputHandler(&omplLog);
        ompl::msg::setLogLevel(ompl::msg::LOG_INFO);

        if (request.if_contains("rp_refine_replay"))
            return runRpRefineReplayWorker(request, output, cloudHandshake);
        if (request.if_contains("rp_lattice"))
            return runRpLatticeWorker(request, output, cloudHandshake);
        if (request.if_contains("rp_ompl"))
            return runRpOmplWorker(request, output, cloudHandshake);
        if (request.if_contains("rp_bit_fast"))
            return runRpBitFastWorker(request, output, cloudHandshake);
        if (request.if_contains("rp_bit"))
            return runRpBitWorker(request, output, cloudHandshake);

        throw std::runtime_error(
            "request names no planner: "
            "rp_bit, rp_bit_fast, rp_lattice, rp_ompl or rp_refine_replay required");
    } catch (const std::exception &error) {
        ompl::msg::noOutputHandler();
        std::cerr << error.what() << '\n';
        return 2;
    }
}
