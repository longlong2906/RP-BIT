#pragma once

#include "terrain25d/RpBitFast.hpp"

#include <functional>
#include <map>

// Sampling-based baselines for RP-BIT*: OMPL's own BIT*, ABIT*, AIT* and Informed RRT*
// minimising the same J = L_H + lambda * E / 40 in the same safe domain. They share RP-BIT*'s
// edge integral, the slope shortcut of its validity checks (C2) and, with `refine`, rpRefine
// on its lazy schedule (C3). They do not use the risk potential: the bounds are 3D
// straight-line distances and the sampler is TerrainInformedSampler with the safe atlas. EIT*
// is absent: OMPL 1.7 validates its edges by isolated states only, never by checkMotion.
namespace terrain25d {

// Batch size of the batch planners, and the sample unit
// of the stop rule and of refinement for every planner.
inline constexpr unsigned RP_OMPL_UNIT = 100;

struct RpOmplOptions {
    std::string planner;  // bitstar, abitstar, aitstar or informed_rrtstar
    double lambda = 33.;
    bool refine = false;
    RpRefineOptions refinement;
    double budget_s = 20., stop_relative_eps = 1e-3;
    unsigned window_samples = 4000;  // a multiple of RP_OMPL_UNIT; 0 disables the convergence stop
    std::uint64_t planner_seed = 11;

    // Tests only; the worker never sets these.
    bool fast_validity = true;    // false: the exact slope computation on every check
    unsigned test_max_units = 0;  // fixed-work limit
    std::function<bool(Point, Point)>
        test_motion_filter;  // rejects further motions; states stay as they are
};

// Calls of the informed sampler. `valid` counts drawn states that passed the state check made
// right after the draw; Informed RRT* checks motions, not raw samples, so it stays zero there.
struct RpOmplDraws {
    std::uint64_t calls = 0;
    std::uint64_t drawn = 0;
    std::uint64_t failed = 0;
    std::uint64_t valid = 0;
    bool pending = false;
};

// Costs, bounds and cost-to-go of `inner`, unchanged; only its informed sampler is counted.
ob::OptimizationObjectivePtr rpOmplObjective(const ob::SpaceInformationPtr &si,
                                             std::shared_ptr<RpObjective> inner,
                                             RpOmplDraws &draws);

struct RpOmplUnit {
    // searched: samples of batches the planner has finished searching, or finished RRT* iterations.
    std::uint64_t unit = 0;
    std::uint64_t searched = 0;
    std::uint64_t stale = 0;
    double elapsed_s = 0.;
    double planner_cost = 0.;
    double published = 0.;
    double refine_s = 0.;
};

struct RpOmplRunResult {
    RpRunResult run;       // run.batches: units seen by the stop rule
    RpFastCounters slope;  // slope_certified, slope_exact and refine_deferred are used
    RpOmplDraws draws;
    std::uint64_t late_incumbents = 0;
    std::uint64_t cost_mismatches = 0;
    double policy_s = 0.;
    double problem_s = 0.;
    double envelope_s = 0.;
    double planner_s = 0.;
    std::string planner_class;
    std::map<std::string, std::string> planner_params;  // read back from OMPL after setup
    std::vector<RpOmplUnit> units;
};

// The clock starts before the safety policy and the planner are created, as for RP-BIT*.
RpOmplRunResult runRpOmpl(const Terrain &map, std::shared_ptr<const SafetyField> field, Point start,
                          Point goal, const RpOmplOptions &options);

}  // namespace terrain25d
