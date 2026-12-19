#pragma once

#include "terrain25d/RpBit.hpp"

// RP-BIT*: the base version (RpBit.hpp) made faster without touching its objective, bounds,
// sampler, safety policy or refinement. Every mechanism has its own switch:
//   C1 batch_growth   the convergence window counts samples and uses few large batches;
//   C2 fast_validity  BIT*'s validity checks skip the exact swept-slope computation
//                     where a conservative slope envelope already certifies it;
//   C3 lazy_refine    an incumbent is refined when its raw cost has dropped by eps since
//                     the last refined one, and always before the window may close;
//   C4 seed           a lattice path from the risk potential is refined and published
//                     first; BIT* then samples only where a better path can pass.
// With every switch off, batch_min = 200 and window_samples = 200 * M, a run is the base run.
namespace terrain25d {

// C4: node expansions allowed for the seed search.
inline constexpr std::uint64_t RP_FAST_SEED_EXPANSIONS = 60000;

struct RpFastOptions {
    RpBitOptions planner;
    bool refine = true;
    RpRefineOptions refinement;
    double budget_s = 20., stop_relative_eps = 1e-3;
    unsigned window_samples = 1000;  // stale informed samples before the stop; 0 disables it
    unsigned batch_min = 200;  // batch size after the first solution (and the smallest later one)
    bool batch_growth = false;
    bool fast_validity = false;
    bool lazy_refine = false;
    bool seed = false;
    unsigned test_max_iterations = 0;  // fixed-work limit for reproducibility tests
    std::uint64_t planner_seed = 11;
};

// Upper bound of the triangle gradient magnitude around each terrain cell, built from
// Terrain::height at the grid nodes. certifies() is true only if every triangle within
// the footprint radius of the segment has a slope strictly below the cap by a margin,
// so SafetyPolicy's exact swept-slope test would pass; false means "not proven".
class RpFastSlopeEnvelope {
public:
    explicit RpFastSlopeEnvelope(const Terrain &terrain);
    bool certifies(Point a, Point b, double slopeCapDeg) const;

    int reach() const { return reach_; }  // window half-width in cells

private:
    int nx_ = 0, ny_ = 0, reach_ = 0;
    double x0_ = 0., y0_ = 0., dx_ = 0., dy_ = 0., step_ = 0.;
    mutable double cap_ = -1., limit_ = 0.;  // gradient limit of the last cap asked for
    std::vector<double> envelope_;           // per cell; +infinity where data is missing nearby
};

struct RpFastCounters {
    std::uint64_t slope_certified = 0;  // C2: BIT* checks settled by the envelope
    std::uint64_t slope_exact = 0;      // C2: BIT* checks settled by the exact computation
    std::uint64_t refine_deferred = 0;  // C3: batch boundaries that left a new incumbent unrefined
    std::uint64_t bounded_samples = 0;  // C4: random samples drawn under the published-J bound
    std::uint64_t seed_expansions = 0;  // C4: nodes expanded by the seed search
};

// The reason SafetyPolicy::rejectionReason(a,b) returns, with the same test order
// (SEM cells, footprint geometry, swept slope); only the slope computation may be skipped.
std::string rpFastRejectionReason(const SafetyPolicy &policy, const Terrain &terrain,
                                  const RpFastSlopeEnvelope &envelope, Point a, Point b,
                                  RpFastCounters &counters);

// The planner SEM field of a request: the text exchange read by SafetyField::load, or
// the same cells in the binary container SAFE_SEM_FIELD_B1 of tools/rp_bit_fast_field.py
// (little-endian hosts). Either way SafetyField's constructor validates every cell.
SafetyField rpFastLoadField(const std::string &path);

// Next batch's random-sample count: batch_min, then as many as are already stale or
// drawn (doubling), never beyond the window.
unsigned rpFastNextBatch(std::uint64_t stale, unsigned drawn, const RpFastOptions &options);

// C4: path over the centres of open SEM cells from start to goal, guided by the goal
// potential. Empty when there is none within the expansion limit. Not validated here.
std::vector<Point> rpFastSeedPath(const SafetyPolicy &policy, const RpObjective &objective,
                                  const Terrain &terrain, Point start, Point goal,
                                  std::uint64_t maxExpansions, std::uint64_t &expansions);

// State at the moment BIT* has just opened batch `batch`.
struct RpFastBatch {
    unsigned batch = 0;
    unsigned random_samples = 0;
    unsigned iterations = 0;
    double elapsed_s = 0.;
    double bitstar_cost = 0.;
    double refine_s = 0.;
    double published = 0.;
    std::uint64_t stale_samples = 0;
};

struct RpFastRunResult {
    RpRunResult run;  // same fields and meaning as a base run
    double policy_s = 0.;
    double problem_s = 0.;
    double envelope_s = 0.;
    double seed_s = 0.;
    std::string seed_status = "disabled";
    std::vector<RpFastBatch> batches;
    RpFastCounters counters;
};

// The clock starts before the safety policy, potentials and planner are created, as in runRpBit.
RpFastRunResult runRpBitFast(const Terrain &map, std::shared_ptr<const SafetyField> field,
                             Point start, Point goal, const RpFastOptions &options);

}  // namespace terrain25d
