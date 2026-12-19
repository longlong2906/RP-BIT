#include "terrain25d/RpLattice.hpp"

#include <ompl/util/Console.h>
#include <iostream>
#include <limits>
#include <random>

using namespace terrain25d;
namespace {

void check(bool ok, const char *message) {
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

// 12 m x 12 m, 0.2 m cells, footprint radius 0.4 m, 60-degree model limit: a ramp of about 40
// degrees for 5 <= x <= 7 that only the swept-slope test rejects, a NoData hole and an obstacle.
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

void safeJoin(const RpLatticeResult &run, const SafetyPolicy &policy, Point start, Point goal,
              const char *what) {
    check(run.status == "EXACT_SOLUTION" && run.lattice_status == "published" && run.cost.valid &&
              run.path.size() >= 2,
          what);
    check(run.path.front().x == start.x && run.path.front().y == start.y &&
              run.path.back().x == goal.x && run.path.back().y == goal.y,
          "published path does not join start and goal");

    for (std::size_t i = 1; i < run.path.size(); ++i)
        check(policy.validMotion(run.path[i - 1], run.path[i]), "published an unsafe edge");
}

std::string fastName(const std::string &status) {
    return status == "lattice_unsafe" ? "seed_unsafe" : status;
}

// c4 is RP-BIT*'s seed stage on its own: the same lattice
// path (bit for bit) and the same published path and J.
void c4Identity() {
    struct Case {
        Terrain map;
        std::shared_ptr<const SafetyField> field;
        Point start, goal;
    };

    std::vector<Case> cases;
    for (const unsigned seed : {31u, 32u, 33u, 34u})
        cases.push_back({fineTerrain(), fineField(seed), {.75, .65}, {7.25, 7.35}});
    cases.push_back({steepTerrain(), steepField(), {1., 1.}, {11., 11.}});
    cases.push_back({steepTerrain(), steepField(), {1., 6.}, {4., 11.}});

    unsigned published = 0, unsafe = 0;
    for (const auto &item : cases) {
        auto safety = std::make_shared<const SafetyPolicy>(item.map, item.field, 40., 35.);
        PolicyCounters counters;
        RpCounters rp;
        RpBitOptions planner;
        planner.lambda = 33.;
        auto problem =
            makeRpProblem(item.map, safety, item.start, item.goal, planner, counters, rp);
        const RiskPotential toGoal(*item.field, 40., 33., item.goal);
        std::uint64_t a = 0, b = 0;
        bool timedOut = true;
        const auto reference = rpFastSeedPath(*safety, *problem.objective, item.map, item.start,
                                              item.goal, RP_FAST_SEED_EXPANSIONS, a);
        const auto mine = rpLatticePath(*safety, toGoal, 33., item.map, item.start, item.goal,
                                        RP_FAST_SEED_EXPANSIONS, nullptr, nullptr, b, timedOut);
        check(samePath(reference, mine) && a == b && !timedOut,
              "c4 lattice path differs from rpFastSeedPath");

        RpFastOptions fast;
        fast.planner.lambda = 33.;
        fast.seed = true;
        fast.batch_min = 500;
        fast.window_samples = 4000;
        fast.planner_seed = 7;
        fast.test_max_iterations = 1;
        fast.budget_s = 60.;

        const auto seeded = runRpBitFast(item.map, item.field, item.start, item.goal, fast);
        RpLatticeOptions options;
        options.lambda = 33.;
        options.budget_s = 60.;
        const auto lattice = runRpLattice(item.map, item.field, item.start, item.goal, options);
        check(seeded.seed_status == fastName(lattice.lattice_status) &&
                  seeded.counters.seed_expansions == lattice.expansions,
              "c4 status or expansions differ from the RP-BIT* seed");

        if (lattice.lattice_status == "published") {
            ++published;
            const auto &first = seeded.run.publications.front();
            check(first.origin == "lattice_seed_refined" && samePath(first.path, lattice.path) &&
                      first.cost.objective == lattice.cost.objective,
                  "c4 published path differs from the RP-BIT* seed publication");

            safeJoin(lattice, *safety, item.start, item.goal, "c4 publication");
        } else {
            unsafe += lattice.lattice_status == "lattice_unsafe";
            check(lattice.path.empty() && lattice.status == "NO_SOLUTION",
                  "c4 failure must publish nothing");
        }

        check(lattice.step_checks == 0 && lattice.expansion_limit == RP_FAST_SEED_EXPANSIONS,
              "c4 must not check lattice steps");
    }

    std::cout << "c4 identity: " << cases.size() << " queries, " << published << " published, "
              << unsafe << " lattice_unsafe\n";
    check(published >= 4, "identity fixtures publish too rarely");
}

// safe: every lattice step passes the safety policy,
// so a wall the SEM field does not know is avoided.
void safeSteps() {
    Terrain walled(41, 41, 0, 0, .2, .2, std::vector<double>(1681, 0.), std::vector<int>(1600),
                   {Rect{3.6, 1., 4.4, 7.}}, .3, .1, 35);
    auto open = std::make_shared<const SafetyField>(
        80, 80, 0, 0, .1, 8, 8, std::vector<int>(6400, 1), std::vector<double>(6400, 1.));
    const Point west{1.5, 4.}, east{6.5, 4.};
    const SafetyPolicy policy(walled, open, 40., 35.);
    RpLatticeOptions options;
    options.lambda = 33.;
    const auto c4 = runRpLattice(walled, open, west, east, options);
    check(c4.lattice_status == "lattice_unsafe" && c4.path.empty(),
          "c4 must fail on a wall the SEM field does not know");

    options.safe_steps = true;
    const auto safe = runRpLattice(walled, open, west, east, options),
               again = runRpLattice(walled, open, west, east, options);
    safeJoin(safe, policy, west, east, "safe lattice did not go round the wall");
    check(samePath(safe.path, again.path) && safe.cost.objective == again.cost.objective,
          "safe lattice is not reproducible");
    check(safe.step_checks > 0 && safe.step_rejections > 0 && safe.expansion_limit == 6400,
          "safe lattice did not check its steps");

    // The raw lattice path itself is safe step by step.
    const RiskPotential toGoal(*open, 40., 33., east);
    std::uint64_t expansions = 0;
    bool timedOut = false;
    const auto step = [&](Point a, Point b) { return policy.validMotion(a, b); };
    const auto lattice = rpLatticePath(policy, toGoal, 33., walled, west, east, 6400, step, nullptr,
                                       expansions, timedOut);
    check(lattice.size() > 2, "no safe lattice path round the wall");

    for (std::size_t i = 1; i < lattice.size(); ++i)
        check(policy.validMotion(lattice[i - 1], lattice[i]),
              "safe lattice path has an unsafe step");

    // Swept slope: the 40-degree ramp is SEM-open, so only the
    // safe variant avoids it; both slope paths are exercised.
    const auto steep = steepTerrain();
    const auto steepRisk = steepField();
    const SafetyPolicy steepPolicy(steep, steepRisk, 40., 35.);

    // Along the foot of the ramp: the envelope cannot certify
    // every step there, so the exact slope test runs too.
    const auto along = runRpLattice(steep, steepRisk, {4.6, 1.}, {4.6, 11.}, options);
    safeJoin(along, steepPolicy, {4.6, 1.}, {4.6, 11.}, "safe lattice failed along the steep ramp");
    check(along.slope.slope_certified > 0 && along.slope.slope_exact > 0,
          "steep fixture does not exercise both slope paths");

    // The ramp spans the whole map: c4 crosses it (unsafe), safe finds that no crossing exists.
    const auto crossing = runRpLattice(steep, steepRisk, {1., 1.}, {11., 11.}, options);
    check(crossing.lattice_status == "no_lattice_path" && crossing.step_rejections > 0,
          "safe lattice must not cross the 40-degree ramp");

    std::cout << "safe: walled J " << safe.cost.objective << ", " << safe.expansions
              << " expansions, " << safe.step_checks << " checks, " << safe.step_rejections
              << " rejected; steep " << along.slope.slope_certified << " certified / "
              << along.slope.slope_exact << " exact\n";
}

// Failures and limits: a disconnected field, the expansion limit and the time budget.
void limits() {
    auto support = std::vector<int>(6400, 1);
    auto risks = std::vector<double>(6400, 1.);
    for (int j = 0; j < 80; ++j)
        for (int i = 38; i < 42; ++i) {
            support[j * 80 + i] = 0;
            risks[j * 80 + i] = 0.;
        }

    auto split = std::make_shared<const SafetyField>(80, 80, 0, 0, .1, 8, 8, support, risks);
    Terrain flat(41, 41, 0, 0, .2, .2, std::vector<double>(1681, 0.), std::vector<int>(1600), {},
                 .3, .1, 35);
    const Point west{1.5, 4.}, east{6.5, 4.};
    RpLatticeOptions options;
    options.lambda = 33.;

    for (const bool safe : {false, true}) {
        options.safe_steps = safe;
        const auto none = runRpLattice(flat, split, west, east, options);
        check(none.lattice_status == "no_lattice_path" && none.status == "NO_SOLUTION" &&
                  none.path.empty(),
              "a disconnected field must give no path");
    }

    const auto map = fineTerrain();
    const auto field = fineField(31);
    const SafetyPolicy policy(map, field, 40., 35.);
    const RiskPotential toGoal(*field, 40., 33., {7.25, 7.35});
    std::uint64_t expansions = 0;
    bool timedOut = false;
    check(rpLatticePath(policy, toGoal, 33., map, {.75, .65}, {7.25, 7.35}, 3, nullptr, nullptr,
                        expansions, timedOut)
                  .empty() &&
              !timedOut,
          "expansion limit is not enforced");

    // Across the steep ramp with safe steps the search must
    // exhaust thousands of cells, so the time check fires.
    const auto steep = steepTerrain();
    const auto steepRisk = steepField();
    const SafetyPolicy steepPolicy(steep, steepRisk, 40., 35.);
    const RiskPotential steepGoal(*steepRisk, 40., 33., {11., 11.});
    const auto step = [&](Point a, Point b) { return steepPolicy.validMotion(a, b); };
    const auto stopped = rpLatticePath(
        steepPolicy, steepGoal, 33., steep, {1., 1.}, {11., 11.}, 14400, step, [] { return true; },
        expansions, timedOut);
    check(stopped.empty() && timedOut && expansions == 1000,
          "the time check must stop the search at 1000 expansions");

    options.safe_steps = false;
    options.budget_s = 1e-12;
    const auto late = runRpLattice(map, field, {.75, .65}, {7.25, 7.35}, options);
    check(late.lattice_status == "time_budget" && late.termination == "TIME_BUDGET" &&
              late.path.empty(),
          "the budget is not enforced");

    bool threw = false;
    try {
        options.budget_s = 0.;
        runRpLattice(map, field, {.75, .65}, {7.25, 7.35}, options);
    } catch (const std::runtime_error &) {
        threw = true;
    }

    check(threw, "a non-positive budget must be rejected");
}

}  // namespace

int main() {
    try {
        ompl::msg::setLogLevel(ompl::msg::LOG_NONE);
        c4Identity();
        safeSteps();
        limits();
        std::cout << "PASS lattice baseline: c4 equals the RP-BIT* seed, "
                     "safe steps avoid unknown walls, limits\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
