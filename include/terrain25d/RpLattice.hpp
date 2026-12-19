#pragma once

#include "terrain25d/RpBitFast.hpp"

// Baseline "lattice + rpRefine", no BIT*: the lattice stage of RP-BIT*
// (its C4 seed) run on its own.
//   c4    the RP-BIT* seed search unchanged: A* over open SEM cell centres
//         guided by the goal potential, at most RP_FAST_SEED_EXPANSIONS node
//         expansions, lattice steps not checked by the safety policy;
//   safe  the same search restricted to lattice steps (and the start / goal
//         connectors) that pass the full safety policy, footprint geometry and
//         swept slope included; no expansion limit below the cell count.
// Both merge the lattice steps with rpRefine's shortcut pass, refine with
// rpRefine, check every edge with SafetyPolicy and publish at most one path.
// RP-BIT* itself is unchanged.
namespace terrain25d {

struct RpLatticeOptions {
    double lambda = 30.;
    bool safe_steps = false;  // false: c4, true: safe
    RpRefineOptions refinement;
    double budget_s = 20.;
};

struct RpLatticeResult {
    std::string status = "NO_SOLUTION", termination = "LATTICE_SEARCH_COMPLETE";

    // published, no_lattice_path, lattice_path_undefined, lattice_unsafe,
    // time_budget (RP-BIT* calls lattice_unsafe seed_unsafe)
    std::string lattice_status = "not_run";
    double actual_wall_s = 0.;
    double elapsed_s = 0.;
    double policy_s = 0.;
    double potential_s = 0.;
    double envelope_s = 0.;
    double search_s = 0.;
    double refine_s = 0.;

    std::uint64_t expansions = 0;
    std::uint64_t expansion_limit = 0;
    std::uint64_t step_checks = 0;
    std::uint64_t step_rejections = 0;
    std::uint64_t refinements = 0;

    RpFastCounters slope;     // slope_certified / slope_exact of the safe step checks
    RpCounters rp;            // refine_edge_evaluations / refine_validity_checks
    std::vector<Point> path;  // the published path; empty if none
    RpPathCost cost;
};

// The A* of rpFastSeedPath with the potential passed in. A null `step` gives
// rpFastSeedPath's path bit for bit; otherwise a lattice step a -> b (and start -> first
// centre, last centre -> goal) is used only if step(a,b). `outOfTime` is asked every
// 1000 expansions; when it answers true the search stops, empty, with timedOut set.
std::vector<Point> rpLatticePath(const SafetyPolicy &policy, const RiskPotential &toGoal,
                                 double lambda, const Terrain &terrain, Point start, Point goal,
                                 std::uint64_t maxExpansions,
                                 const std::function<bool(Point, Point)> &step,
                                 const std::function<bool()> &outOfTime, std::uint64_t &expansions,
                                 bool &timedOut);

// The clock starts before the safety policy and the goal potential are created, as in RP-BIT*.
RpLatticeResult runRpLattice(const Terrain &map, std::shared_ptr<const SafetyField> field,
                             Point start, Point goal, const RpLatticeOptions &options);

}  // namespace terrain25d
