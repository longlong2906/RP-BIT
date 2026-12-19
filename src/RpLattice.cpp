#include "terrain25d/RpLattice.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <queue>

namespace terrain25d {
namespace {

const double INF = std::numeric_limits<double>::infinity();

// As in src/RpBitFast.cpp: the potential is KAPPA * (8-connected lattice distance); dividing by
// it gives a lattice-scale cost-to-go that only guides the search. No optimality is claimed.
const double KAPPA = .92387953251;
using Clock = std::chrono::steady_clock;

double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

bool same(Point a, Point b) {
    return a.x == b.x && a.y == b.y;
}

}  // namespace

std::vector<Point> rpLatticePath(const SafetyPolicy &policy, const RiskPotential &toGoal,
                                 double lambda, const Terrain &terrain, Point start, Point goal,
                                 std::uint64_t maxExpansions,
                                 const std::function<bool(Point, Point)> &step,
                                 const std::function<bool()> &outOfTime, std::uint64_t &expansions,
                                 bool &timedOut) {
    // Copied from rpFastSeedPath (src/RpBitFast.cpp), which
    // stays locked; only `step` and `outOfTime` are new.
    expansions = 0;
    timedOut = false;
    const auto &field = *policy.field();
    const int nx = field.nx(), ny = field.ny();
    const auto box = field.bounds();
    const double res = field.resolution(), cap = policy.riskCap();

    const auto open = [&](int i, int j) {
        return i >= 0 && j >= 0 && i < nx && j < ny && field.supported(i, j) &&
               field.risk(i, j) <= cap;
    };

    const auto centre = [&](int cell) {
        return Point{box.xmin + (cell % nx + .5) * res, box.ymin + (cell / nx + .5) * res};
    };

    const auto cellOf = [&](Point q) {
        return std::clamp(static_cast<int>(std::floor((q.y - box.ymin) / res)), 0, ny - 1) * nx +
               std::clamp(static_cast<int>(std::floor((q.x - box.xmin) / res)), 0, nx - 1);
    };

    const int source = cellOf(start), target = cellOf(goal);
    if (!open(source % nx, source / nx) || !open(target % nx, target / nx))
        return {};
    if (step && ((!same(start, centre(source)) && !step(start, centre(source))) ||
                 (!same(centre(target), goal) && !step(centre(target), goal))))
        return {};

    const std::size_t count = static_cast<std::size_t>(nx) * ny;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> cost(count, INF), bound(count, nan), height(count, nan);
    std::vector<int> parent(count, -1);

    // Lazily cached per cell: terrain height and lattice-scale
    // cost-to-go at the centre (+inf: unusable).
    const auto prepare = [&](int cell) {
        if (!std::isnan(bound[cell]))
            return std::isfinite(bound[cell]);

        const Point q = centre(cell);
        double z = 0.;
        const double value = toGoal.at(q);
        bound[cell] = std::isfinite(value) && terrain.height(q, z) ? value / KAPPA : INF;
        height[cell] = z;

        return std::isfinite(bound[cell]);
    };

    struct Node {
        double f, g;
        int cell;
    };

    // Smallest f, then deepest.
    const auto later = [](const Node &a, const Node &b) {
        return a.f > b.f || (a.f == b.f && a.g < b.g);
    };

    std::priority_queue<Node, std::vector<Node>, decltype(later)> queue(later);
    if (!prepare(source) || !prepare(target))
        return {};

    cost[source] = 0.;
    queue.push({bound[source], 0., source});

    static const int steps[8][2] = {{1, 0}, {-1, 0}, {0, 1},  {0, -1},
                                    {1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
    while (!queue.empty()) {
        const Node node = queue.top();
        queue.pop();
        if (node.g > cost[node.cell])
            continue;
        if (node.cell == target)
            break;
        if (++expansions > maxExpansions)
            return {};
        if (outOfTime && expansions % 1000 == 0 && outOfTime()) {
            timedOut = true;
            return {};
        }

        const int i = node.cell % nx, j = node.cell / nx;
        for (const auto &offset : steps) {
            const int ni = i + offset[0], nj = j + offset[1];
            if (!open(ni, nj))
                continue;

            // A diagonal passes through the shared corner, which touches both side cells.
            const bool diagonal = offset[0] != 0 && offset[1] != 0;
            if (diagonal && (!open(ni, j) || !open(i, nj)))
                continue;

            const int next = nj * nx + ni;
            if (!prepare(next))
                continue;

            const double length =
                std::hypot(diagonal ? std::sqrt(2.) * res : res, height[next] - height[node.cell]);
            const double value =
                node.g +
                length * (1. + lambda / 40. * .5 * (field.risk(i, j) + field.risk(ni, nj)));

            // The step check runs only where the step would
            // improve the cost: an unsafe step is simply absent.
            if (value < cost[next] && (!step || step(centre(node.cell), centre(next)))) {
                cost[next] = value;
                parent[next] = node.cell;
                queue.push({value + bound[next], value, next});
            }
        }
    }

    if (!std::isfinite(cost[target]))
        return {};

    std::vector<Point> path{goal};
    for (int cell = target; cell != -1; cell = parent[cell])
        if (!same(path.back(), centre(cell)))
            path.push_back(centre(cell));

    if (!same(path.back(), start))
        path.push_back(start);
    std::reverse(path.begin(), path.end());
    return path;
}

RpLatticeResult runRpLattice(const Terrain &map, std::shared_ptr<const SafetyField> field,
                             Point start, Point goal, const RpLatticeOptions &options) {
    const auto began = Clock::now();
    RpLatticeResult out;
    if (!std::isfinite(options.budget_s) || options.budget_s <= 0. ||
        !std::isfinite(options.lambda) || options.lambda < 0. ||
        !std::isfinite(options.refinement.round_cost_ratio) ||
        options.refinement.round_cost_ratio < 0. ||
        !std::isfinite(options.refinement.min_chord_m) || options.refinement.min_chord_m <= 0.)
        throw std::runtime_error("invalid lattice baseline options");

    const SafetyPolicy safety(map, std::move(field), 40., 35.);
    const auto finish = [&] {
        out.actual_wall_s = seconds(began);
        return out;
    };

    if (!safety.validState(start)) {
        out.status = "INVALID_START";
        out.termination = "INVALID_QUERY";
        return finish();
    }
    if (!safety.validState(goal)) {
        out.status = "INVALID_GOAL";
        out.termination = "INVALID_QUERY";
        return finish();
    }

    out.policy_s = seconds(began);
    const auto potentialStart = Clock::now();

    // Same construction as the goal potential of RpObjective
    // (src/RpBit.cpp); no start potential, box bound or BIT*.
    const RpEdgeIntegrator integrator(map, *safety.field());
    const RiskPotential toGoal(*safety.field(), safety.riskCap(), options.lambda, goal);
    out.potential_s = seconds(potentialStart);
    std::unique_ptr<RpFastSlopeEnvelope> envelope;
    std::function<bool(Point, Point)> step;

    if (options.safe_steps) {
        const auto envelopeStart = Clock::now();
        envelope = std::make_unique<RpFastSlopeEnvelope>(map);
        out.envelope_s = seconds(envelopeStart);

        // rpFastRejectionReason returns SafetyPolicy::rejectionReason's
        // verdict; only the exact slope computation may be skipped.
        step = [&](Point a, Point b) {
            ++out.step_checks;
            const bool ok = rpFastRejectionReason(safety, map, *envelope, a, b, out.slope).empty();
            if (!ok)
                ++out.step_rejections;

            return ok;
        };
    }

    out.expansion_limit =
        options.safe_steps ? static_cast<std::uint64_t>(safety.field()->nx()) * safety.field()->ny()
                           : RP_FAST_SEED_EXPANSIONS;
    const auto searchStart = Clock::now();
    bool timedOut = false;
    auto lattice = rpLatticePath(
        safety, toGoal, options.lambda, map, start, goal, out.expansion_limit, step,
        [&] { return seconds(began) >= options.budget_s; }, out.expansions, timedOut);
    out.search_s = seconds(searchStart);

    if (timedOut) {
        out.lattice_status = "time_budget";
        out.termination = "TIME_BUDGET";
        return finish();
    }

    out.lattice_status = "no_lattice_path";
    if (lattice.size() < 2)
        return finish();

    const auto refine = [&](std::vector<Point> path, const RpRefineOptions &settings) {
        const auto refineStart = Clock::now();
        auto refined = rpRefine(safety, integrator, options.lambda, std::move(path), settings);
        out.refine_s += seconds(refineStart);
        out.rp.refine_edge_evaluations += refined.edge_evaluations;
        out.rp.refine_validity_checks += refined.validity_checks;

        return refined;
    };

    const auto safe = [&](const std::vector<Point> &path) {
        if (path.size() == 1)
            return safety.validState(path[0]);

        for (std::size_t i = 1; i < path.size(); ++i)
            if (!safety.validMotion(path[i - 1], path[i]))
                return false;

        return !path.empty();
    };

    // Merge the lattice steps with rpRefine's own validated
    // shortcut pass, then refine as usual (the RP-BIT* seed block).
    RpRefineOptions merge = options.refinement;
    merge.relocate = false;
    merge.round_turns = false;
    const auto merged = refine(std::move(lattice), merge);
    out.lattice_status = "lattice_path_undefined";

    if (!merged.cost.valid)
        return finish();

    auto refined = refine(merged.path, options.refinement);
    out.refinements = 1;  // the merge and the refinement count as one, as in RP-BIT*
    out.lattice_status = "lattice_unsafe";
    if (!refined.cost.valid || !safe(refined.path))
        return finish();

    const double now = seconds(began);
    if (now > options.budget_s) {
        out.lattice_status = "time_budget";
        out.termination = "TIME_BUDGET";
        return finish();
    }

    out.lattice_status = "published";
    out.status = "EXACT_SOLUTION";
    out.elapsed_s = now;
    out.path = std::move(refined.path);
    out.cost = refined.cost;

    return finish();
}

}  // namespace terrain25d
