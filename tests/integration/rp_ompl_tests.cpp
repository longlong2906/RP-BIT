#include "terrain25d/RpOmpl.hpp"

#include <ompl/base/ScopedState.h>
#include <ompl/util/Console.h>
#include <iostream>
#include <limits>
#include <random>

using namespace terrain25d;
namespace {

const double INF = std::numeric_limits<double>::infinity();
const char *const PLANNERS[] = {"bitstar", "abitstar", "aitstar", "informed_rrtstar"};

void check(bool ok, const std::string &message) {
    if (!ok)
        throw std::runtime_error(message);
}

bool samePath(const std::vector<Point> &a, const std::vector<Point> &b) {
    if (a.size() != b.size())
        return false;

    for (std::size_t i = 0; i < a.size(); ++i)
        if (a[i].x != b[i].x || a[i].y != b[i].y)
            return false;

    return true;
}

// Fixtures of the RP-BIT* tests (tests/integration/rp_bit_fast_tests.cpp),
// repeated because that file is registered. 8 m x 8 m undulating terrain
// (0.5 m cells) with a 0.1 m risk raster of random blocks.
Terrain fineTerrain() {
    std::vector<double> heights;
    for (unsigned j = 0; j <= 16; ++j)
        for (unsigned i = 0; i <= 16; ++i)
            heights.push_back(.3 * std::sin(.25 * i) * std::cos(.5 * j / 3.));

    return Terrain(17, 17, 0, 0, .5, .5, heights, std::vector<int>(256), {}, .1, 0, 35);
}

std::shared_ptr<const SafetyField> fineField(unsigned seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> unit(0., 1.);
    std::vector<double> risks(6400);
    std::vector<int> support(6400, 1);
    for (int bj = 0; bj < 10; ++bj)
        for (int bi = 0; bi < 10; ++bi) {
            const double roll = unit(rng);
            const double risk = roll < .12 ? 41. : roll < .5 ? .2 * unit(rng) : 39. * unit(rng);
            const bool missing = unit(rng) < .04 && !(bi < 2 && bj < 2) && !(bi > 7 && bj > 7);
            for (int j = 8 * bj; j < 8 * bj + 8; ++j)
                for (int i = 8 * bi; i < 8 * bi + 8; ++i) {
                    const bool corner = (bi < 2 && bj < 2) || (bi > 7 && bj > 7);
                    risks[j * 80 + i] = missing ? 0. : corner ? 1. : risk;
                    support[j * 80 + i] = missing ? 0 : 1;
                }
        }

    return std::make_shared<const SafetyField>(80, 80, 0, 0, .1, 8, 8, std::move(support),
                                               std::move(risks));
}

// 12 m x 12 m, 0.2 m cells, footprint radius 0.4 m, 60-degree model
// limit: gentle waves, a ramp of about 40 degrees for 5 <= x <= 7 that
// only the swept-slope test rejects, a NoData hole and an obstacle.
Terrain steepTerrain() {
    const int n = 61;
    std::vector<double> heights;
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
            const double x = .2 * i, y = .2 * j;
            double z =
                .15 * std::sin(.8 * x) * std::cos(.6 * y) + .839 * std::clamp(x - 5., 0., 2.);
            if (i >= 44 && i <= 46 && j >= 12 && j <= 14)
                z = std::numeric_limits<double>::quiet_NaN();
            heights.push_back(z);
        }

    return Terrain(n, n, 0, 0, .2, .2, heights, std::vector<int>((n - 1) * (n - 1)),
                   {Rect{2., 8., 3., 9.}}, .3, .1, 60);
}

std::shared_ptr<const SafetyField> steepField() {
    std::vector<double> risks(14400);
    std::vector<int> support(14400, 1);
    for (int j = 0; j < 120; ++j)
        for (int i = 0; i < 120; ++i) {
            risks[j * 120 + i] = 1. + 4. * ((i / 15 + j / 15) % 3);
            if (i >= 30 && i < 36 && j >= 40 && j < 46) {
                support[j * 120 + i] = 0;
                risks[j * 120 + i] = 0.;
            }

            if (i >= 80 && i < 84 && j >= 90 && j < 96)
                risks[j * 120 + i] = 41.;
        }

    return std::make_shared<const SafetyField>(120, 120, 0, 0, .1, 12, 12, std::move(support),
                                               std::move(risks));
}

// 8 m x 8 m, flat, one risk value everywhere: every state and every motion is safe.
Terrain flatTerrain() {
    return Terrain(41, 41, 0, 0, .2, .2, std::vector<double>(1681, 0.), std::vector<int>(1600), {},
                   .3, .1, 35);
}

std::shared_ptr<const SafetyField> flatField(double risk) {
    return std::make_shared<const SafetyField>(80, 80, 0, 0, .1, 8, 8, std::vector<int>(6400, 1),
                                               std::vector<double>(6400, risk));
}

RpOmplOptions arm(const char *planner, bool refine, unsigned window = 1000, double budget = 60.) {
    RpOmplOptions options;
    options.planner = planner;
    options.refine = refine;
    options.window_samples = window;
    options.budget_s = budget;
    options.planner_seed = 7;

    return options;
}

void publicationsAreSafe(const RpOmplRunResult &out, const SafetyPolicy &policy, Point start,
                         Point goal, double budget, const std::string &what) {
    double last = INF, stamp = 0.;
    for (const auto &item : out.run.publications) {
        check(item.cost.valid && item.cost.objective < last,
              what + ": publication is not strictly improving");
        check(item.elapsed_s >= stamp && item.elapsed_s <= budget,
              what + ": publication out of time order or after the budget");

        last = item.cost.objective;
        stamp = item.elapsed_s;

        check(item.path.front().x == start.x && item.path.front().y == start.y &&
                  item.path.back().x == goal.x && item.path.back().y == goal.y,
              what + ": publication does not join start and goal");
        for (std::size_t i = 1; i < item.path.size(); ++i)
            check(policy.validMotion(item.path[i - 1], item.path[i]),
                  what + ": published an unsafe edge");
    }

    check(out.run.rp.heuristic_violations == 0,
          what + ": a bound exceeded the true cost on a real incumbent");
    check(out.cost_mismatches == 0, what + ": the planner's cost is not the J of its path");
}

// Every arm: safe, strictly improving publications, its own planner
// class and settings, and a stop that follows from its unit log.
void arms() {
    const auto map = fineTerrain();
    const auto field = fineField(31);
    const Point start{.75, .65}, goal{7.25, 7.35};
    const SafetyPolicy policy(map, field, 40., 35.);
    for (const char *planner : PLANNERS)
        for (const bool refine : {false, true}) {
            const std::string what = std::string(planner) + (refine ? "+refine" : "");
            const auto out = runRpOmpl(map, field, start, goal, arm(planner, refine));
            check(out.run.status == "EXACT_SOLUTION" && !out.run.publications.empty(),
                  what + ": no solution");
            check(out.run.termination == "CONVERGED_NO_IMPROVEMENT",
                  what + ": stopped by " + out.run.termination);

            publicationsAreSafe(out, policy, start, goal, 60., what);
            unsigned refined = 0;
            for (const auto &item : out.run.publications)
                refined += item.origin == "rp_refinement";
            check(refine ? refined > 0 && out.run.refinements > 0
                         : refined == 0 && out.run.refinements == 0,
                  what + ": wrong refinement events");
            check(out.run.rp.potential_evaluations == 0 && out.run.rp.box_bound_calls == 0,
                  what + ": a baseline used the risk potential");
            check(out.slope.slope_certified + out.slope.slope_exact > 0 &&
                      out.run.counters.safety_motion_checks > 0,
                  what + ": no edge was checked");
            check(out.draws.calls == out.draws.drawn + out.draws.failed && out.draws.drawn > 0,
                  what + ": draws are not counted");

            const std::string name = planner;
            check(out.planner_class ==
                      "ompl::geometric::" + std::string(name == "bitstar"    ? "BITstar"
                                                        : name == "abitstar" ? "ABITstar"
                                                        : name == "aitstar"  ? "AITstar"
                                                                             : "InformedRRTstar"),
                  what + ": wrong planner class " + out.planner_class);
            check(!out.planner_params.empty(), what + ": no parameters read back");

            // The log obeys the registered rule, restated here.
            std::uint64_t searched = 0, stale = 0;
            double reference = INF;
            for (std::size_t k = 0; k < out.units.size(); ++k) {
                const auto &u = out.units[k];
                check(u.unit > 0 && (k == 0 || u.unit > out.units[k - 1].unit),
                      what + ": units do not increase");
                check(
                    u.searched == RP_OMPL_UNIT * (name == "informed_rrtstar" ? u.unit : u.unit - 1),
                    what + ": wrong count of searched samples");

                const auto completed = u.searched - searched;
                searched = u.searched;
                if (std::isfinite(u.published)) {
                    if (u.published < reference * (1. - 1e-3)) {
                        reference = u.published;
                        stale = 0;
                    } else {
                        stale += completed;
                    }
                }

                check(u.stale == stale, what + ": stale samples do not follow from the log");
                check(k + 1 == out.units.size() || u.stale < 1000,
                      what + ": ran on after the window closed");
            }

            check(!out.units.empty() && out.units.back().stale >= 1000,
                  what + ": converged without a full window");
            if (name == "aitstar")
                check(out.units.back().unit == out.draws.valid / RP_OMPL_UNIT,
                      what + ": a unit is not 100 valid samples");

            if (name == "informed_rrtstar")
                check(out.draws.valid == 0 &&
                          out.run.iterations / RP_OMPL_UNIT == out.units.back().unit,
                      what + ": a unit is not 100 iterations");

            std::cout << "  " << what << ": J " << out.run.publications.back().cost.objective
                      << ", " << out.units.back().searched << " samples, " << out.run.actual_wall_s
                      << " s, " << out.run.refinements << " refinements ("
                      << out.slope.refine_deferred << " deferred); " << out.draws.calls
                      << " draws (" << out.draws.failed << " failed, " << out.draws.valid
                      << " valid), " << out.run.iterations << " iterations, "
                      << out.run.counters.safety_motion_checks << " motion checks, "
                      << out.run.counters.motion_heuristic_calls << " bounds, "
                      << out.run.counters.motion_cost_calls << " costs, " << out.run.raw_incumbents
                      << " incumbents\n";
        }
}

// Every planner asks the motion validator about each edge. First nothing
// but the motions is rejected; then a wall of zero width stands between
// valid states, which a check of isolated states along an edge cannot see.
void edgesAreChecked() {
    const auto map = flatTerrain();
    const auto field = flatField(1.);
    const SafetyPolicy policy(map, field, 40., 35.);
    const Point west{1.5, 2.}, east{6.5, 2.};

    const auto crosses = [](Point a, Point b) {
        if ((a.x < 4.) == (b.x < 4.))
            return false;

        const double t = (4. - a.x) / (b.x - a.x);
        return a.y + t * (b.y - a.y) < 6.;
    };

    for (const char *planner : PLANNERS)
        for (const bool refine : {false, true}) {
            auto options = arm(planner, refine, 0, 1.);
            options.test_motion_filter = [](Point, Point) { return false; };
            const auto none = runRpOmpl(map, field, west, east, options);
            check(none.run.status == "NO_SOLUTION" && none.run.publications.empty() &&
                      none.run.raw_incumbents == 0,
                  std::string(planner) + ": found a path although every motion is rejected");
            check(none.run.termination == "TIME_BUDGET" && none.run.actual_wall_s < 2.,
                  std::string(planner) + ": did not stop on time");
        }

    for (const char *planner : PLANNERS) {
        auto options = arm(planner, false);
        options.test_motion_filter = [&](Point a, Point b) { return !crosses(a, b); };
        const auto walled = runRpOmpl(map, field, west, east, options);
        check(!walled.run.publications.empty(),
              std::string(planner) + ": no path round the thin wall");

        publicationsAreSafe(walled, policy, west, east, 60., planner);
        for (const auto &item : walled.run.publications)
            for (std::size_t i = 1; i < item.path.size(); ++i)
                check(!crosses(item.path[i - 1], item.path[i]),
                      std::string(planner) + ": an edge crosses the thin wall");
    }
}

// C2: the slope shortcut changes no verdict, so a run
// of fixed work is the same run with or without it.
void slopeShortcut() {
    const auto map = steepTerrain();
    const auto field = steepField();
    const Point start{1., 6.}, goal{4.6, 11.};
    for (const char *planner : PLANNERS) {
        auto options = arm(planner, false, 0);
        options.test_max_units = 8;
        const auto fast = runRpOmpl(map, field, start, goal, options);
        options.fast_validity = false;
        const auto exact = runRpOmpl(map, field, start, goal, options);
        const std::string what = planner;
        check(fast.run.termination == "WORK_BUDGET" && exact.run.termination == "WORK_BUDGET" &&
                  fast.run.batches == 8,
              what + ": fixed work not reached");
        check(fast.slope.slope_certified > 0 &&
                  exact.slope.slope_certified + exact.slope.slope_exact == 0,
              what + ": wrong slope counters");
        check(!fast.run.publications.empty() &&
                  fast.run.publications.size() == exact.run.publications.size() &&
                  fast.run.iterations == exact.run.iterations &&
                  fast.draws.drawn == exact.draws.drawn &&
                  fast.run.counters.safety_motion_checks == exact.run.counters.safety_motion_checks,
              what + ": the shortcut changed the search");

        for (std::size_t k = 0; k < fast.run.publications.size(); ++k)
            check(samePath(fast.run.publications[k].path, exact.run.publications[k].path) &&
                      fast.run.publications[k].cost.objective ==
                          exact.run.publications[k].cost.objective,
                  what + ": the shortcut changed a path");
    }
}

// Stops, invalid queries and options.
void limits() {
    const auto map = fineTerrain();
    const auto field = fineField(31);

    const SafetyPolicy policy(map, field, 40., 35.);
    const auto flat = flatTerrain();
    const auto riskless = flatField(0.);
    const Point start{.75, .65}, goal{7.25, 7.35};
    for (const char *planner : PLANNERS)
        for (const bool refine : {false, true}) {
            const std::string what = std::string(planner) + (refine ? "+refine" : "");
            const auto timed = runRpOmpl(map, field, start, goal, arm(planner, refine, 0, .3));
            check(timed.run.termination == "TIME_BUDGET" && timed.run.actual_wall_s < 1.5,
                  what + ": the time budget is not enforced");

            publicationsAreSafe(timed, policy, start, goal, .3, what);

            // Closer than the automatic RRT* range, so every planner
            // can find the straight edge, whose J is the bound.
            const auto bound =
                runRpOmpl(flat, riskless, {3., 3.}, {4., 4.}, arm(planner, refine, 0, 10.));
            check(bound.run.termination == "LOWER_BOUND_REACHED" && bound.run.actual_wall_s < 5. &&
                      bound.run.publications.back().path.size() == 2,
                  what + ": did not stop at the lower bound (" + bound.run.termination + ")");

            const auto identity = runRpOmpl(map, field, start, start, arm(planner, refine));
            check(identity.run.termination == "ANALYTIC_IDENTITY_QUERY" &&
                      identity.run.publications.size() == 1 &&
                      identity.run.publications[0].path.size() == 1 &&
                      identity.run.publications[0].cost.objective == 0.,
                  what + ": identity query");

            const auto badStart = runRpOmpl(map, field, {-1., 0.}, goal, arm(planner, refine)),
                       badGoal = runRpOmpl(map, field, start, {9., 9.}, arm(planner, refine));
            check(badStart.run.status == "INVALID_START" && badStart.run.publications.empty(),
                  what + ": invalid start");
            check(badGoal.run.status == "INVALID_GOAL" && badGoal.run.publications.empty(),
                  what + ": invalid goal");
        }

    const auto rejected = [&](RpOmplOptions options) {
        try {
            runRpOmpl(map, field, start, goal, options);
        } catch (const std::runtime_error &) {
            return true;
        }

        return false;
    };

    check(rejected(arm("eitstar", false)), "an unknown planner must be rejected");
    check(rejected(arm("bitstar", false, 150)),
          "a window that is not a multiple of 100 must be rejected");
    check(rejected(arm("bitstar", false, 1000, 0.)), "a non-positive budget must be rejected");
}

// The counted objective is RP-BIT*'s J without the
// potential: the same costs, bounds and cost-to-go.
void objective() {
    const auto map = fineTerrain();
    const auto field = fineField(31);
    const Point start{.75, .65}, goal{7.25, 7.35};
    auto safety = std::make_shared<const SafetyPolicy>(map, field, 40., 35.);
    PolicyCounters policy;
    RpCounters rp;
    RpBitOptions common;
    common.lambda = 33.;
    common.potential = false;
    auto problem = makeRpProblem(map, safety, start, goal, common, policy, rp);
    RpOmplDraws draws;
    const auto counted = rpOmplObjective(problem.si, problem.objective, draws);
    const auto *target = problem.pdef->getGoal().get();
    check(counted->hasCostToGoHeuristic() &&
              counted->getDescription() == problem.objective->getDescription(),
          "objective identity");

    std::mt19937_64 rng(5);
    std::uniform_real_distribution<double> xy(.2, 7.8);
    ob::ScopedState<> a(problem.space), b(problem.space);
    unsigned positive = 0;
    for (int k = 0; k < 200; ++k) {
        setPoint(a.get(), {xy(rng), xy(rng)});
        setPoint(b.get(), {xy(rng), xy(rng)});
        const double bound = counted->costToGo(a.get(), target).value();
        check(bound == problem.objective->costToGo(a.get(), target).value(),
              "cost-to-go is not forwarded");
        check(counted->motionCost(a.get(), b.get()).value() ==
                      problem.objective->motionCost(a.get(), b.get()).value() &&
                  counted->motionCostHeuristic(a.get(), b.get()).value() ==
                      problem.objective->motionCostHeuristic(a.get(), b.get()).value(),
              "edge cost or bound is not forwarded");

        const Point q = point(a.get());
        double qz = 0., gz = 0.;
        check(map.height(q, qz) && map.height(goal, gz), "fixture height");

        const double straight = std::hypot(distanceXY(q, goal), qz - gz);
        check(std::abs(bound - straight) <= 1e-12 * straight,
              "the baseline bound must be the straight line");

        positive += bound > 0.;
    }

    check(positive == 200, "the cost-to-go bound is missing");
    const auto sampler = counted->allocInformedStateSampler(problem.pdef, 100);
    for (int k = 0; k < 50; ++k) {
        const bool ok = sampler->sampleUniform(a.get(), ob::Cost(INF));
        check(draws.pending == ok, "a successful draw must be flagged");
    }

    check(draws.calls == 50 && draws.drawn + draws.failed == 50 && draws.drawn > 0 &&
              draws.valid == 0,
          "draw counters");
    check(!sampler->sampleUniform(a.get(), ob::Cost(0.)) && !draws.pending && draws.failed > 0,
          "a failed draw must not be flagged");
}

}  // namespace

int main() {
    try {
        ompl::msg::setLogLevel(ompl::msg::LOG_NONE);
        objective();
        std::cout << "objective: ok\n";
        arms();
        std::cout << "arms: ok\n";
        edgesAreChecked();
        std::cout << "edges: ok\n";
        slopeShortcut();
        std::cout << "slope shortcut: ok\n";
        limits();
        std::cout << "PASS OMPL baselines: safe publications, every edge checked, "
                     "stop rule, C2 identity, limits\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
