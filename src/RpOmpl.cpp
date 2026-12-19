#include "terrain25d/RpOmpl.hpp"

#include <ompl/base/ScopedState.h>
#include <chrono>
#include <cmath>
#include <limits>

namespace terrain25d {
namespace {

namespace og = ompl::geometric;
const double INF = std::numeric_limits<double>::infinity();
using Clock = std::chrono::steady_clock;

double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

bool same(Point a, Point b) {
    return a.x == b.x && a.y == b.y;
}

class CountingSampler final : public ob::InformedSampler {
public:
    CountingSampler(const ob::ProblemDefinitionPtr &p, unsigned attempts,
                    ob::InformedSamplerPtr inner, RpOmplDraws &draws)
        : ob::InformedSampler(p, attempts), inner_(std::move(inner)), draws_(draws) {}

    bool sampleUniform(ob::State *state, const ob::Cost &maxCost) override {
        return count(inner_->sampleUniform(state, maxCost));
    }

    bool sampleUniform(ob::State *state, const ob::Cost &minCost,
                       const ob::Cost &maxCost) override {
        return count(inner_->sampleUniform(state, minCost, maxCost));
    }

    bool hasInformedMeasure() const override { return inner_->hasInformedMeasure(); }

    double getInformedMeasure(const ob::Cost &cost) const override {
        return inner_->getInformedMeasure(cost);
    }

    double getInformedMeasure(const ob::Cost &min, const ob::Cost &max) const override {
        return inner_->getInformedMeasure(min, max);
    }

private:
    bool count(bool ok) {
        ++draws_.calls;
        ++(ok ? draws_.drawn : draws_.failed);
        draws_.pending = ok;
        return ok;
    }

    ob::InformedSamplerPtr inner_;
    RpOmplDraws &draws_;
};

class CountingObjective final : public ob::OptimizationObjective {
public:
    CountingObjective(const ob::SpaceInformationPtr &si, std::shared_ptr<RpObjective> inner,
                      RpOmplDraws &draws)
        : ob::OptimizationObjective(si), inner_(std::move(inner)), draws_(draws) {
        description_ = inner_->getDescription();

        // The sampler's rejection test and the pruning of AIT*
        // and RRT* use this bound, so it must be forwarded.
        setCostToGoHeuristic([target = inner_](const ob::State *state, const ob::Goal *goal) {
            return target->costToGo(state, goal);
        });
    }

    ob::Cost stateCost(const ob::State *state) const override { return inner_->stateCost(state); }

    ob::Cost motionCost(const ob::State *a, const ob::State *b) const override {
        return inner_->motionCost(a, b);
    }

    ob::Cost motionCostHeuristic(const ob::State *a, const ob::State *b) const override {
        return inner_->motionCostHeuristic(a, b);
    }

    ob::InformedSamplerPtr allocInformedStateSampler(const ob::ProblemDefinitionPtr &p,
                                                     unsigned int attempts) const override {
        return std::make_shared<CountingSampler>(
            p, attempts, inner_->allocInformedStateSampler(p, attempts), draws_);
    }

private:
    std::shared_ptr<RpObjective> inner_;
    RpOmplDraws &draws_;
};

void recordRejection(PolicyCounters &c, const std::string &reason) {
    if (reason.empty())
        return;

    if (reason == "missing_sem_support")
        ++c.safety_support_rejections;
    else if (reason == "sem_risk_above_cap")
        ++c.safety_risk_rejections;
    else if (reason == "swept_slope_above_cap")
        ++c.safety_slope_rejections;
    else
        ++c.safety_geometry_rejections;
}

// The verdicts of TerrainMotionValidator, with RP-BIT*'s
// slope shortcut (C2) when an envelope is given.
class SharedMotionValidator final : public ob::MotionValidator {
public:
    SharedMotionValidator(const ob::SpaceInformationPtr &si, const Terrain &map,
                          std::shared_ptr<const SafetyPolicy> safety,
                          const RpFastSlopeEnvelope *envelope, PolicyCounters &policy,
                          RpFastCounters &slope, std::function<bool(Point, Point)> filter)
        : ob::MotionValidator(si),
          map_(map),
          safety_(std::move(safety)),
          envelope_(envelope),
          policy_(policy),
          slope_(slope),
          filter_(std::move(filter)) {}

    bool checkMotion(const ob::State *a, const ob::State *b) const override {
        ++policy_.safety_motion_checks;
        const Point u = point(a), v = point(b);
        const auto reason = envelope_
                                ? rpFastRejectionReason(*safety_, map_, *envelope_, u, v, slope_)
                                : safety_->rejectionReason(u, v);
        recordRejection(policy_, reason);

        const bool ok = reason.empty() && (!filter_ || filter_(u, v));
        if (ok)
            ++valid_;
        else
            ++invalid_;

        return ok;
    }

    bool checkMotion(const ob::State *a, const ob::State *b,
                     std::pair<ob::State *, double> &last) const override {
        if (checkMotion(a, b))
            return true;

        const Point u = point(a), v = point(b);
        double lo = 0., hi = 1.;
        for (int k = 0; k < 55; ++k) {
            const double mid = (lo + hi) / 2.;
            const Point end{u.x + mid * (v.x - u.x), u.y + mid * (v.y - u.y)};
            if (safety_->validMotion(u, end) && (!filter_ || filter_(u, end)))
                lo = mid;
            else
                hi = mid;
        }

        last.second = lo;
        if (last.first)
            setPoint(last.first, {u.x + lo * (v.x - u.x), u.y + lo * (v.y - u.y)});
        return false;
    }

private:
    const Terrain &map_;
    std::shared_ptr<const SafetyPolicy> safety_;
    const RpFastSlopeEnvelope *envelope_;
    PolicyCounters &policy_;
    RpFastCounters &slope_;
    std::function<bool(Point, Point)> filter_;
};

// OMPL's planner with the settings fixed for the
// comparison. Exactly one of the typed pointers is set.
struct Baseline {
    ob::PlannerPtr planner;
    std::shared_ptr<og::BITstar> bit;  // also ABIT*
    std::shared_ptr<og::AITstar> ait;
    std::shared_ptr<og::RRTstar> rrt;
    std::string name;

    double cost() const {
        return (bit ? bit->bestCost() : ait ? ait->bestCost() : rrt->bestCost()).value();
    }

    unsigned iterations() const {
        if (bit)
            return bit->numIterations();
        if (rrt)
            return rrt->numIterations();

        const auto &properties = ait->getPlannerProgressProperties();
        const auto found = properties.find("iterations INTEGER");
        if (found == properties.end())
            throw std::runtime_error("AIT* iterations progress property missing");
        return static_cast<unsigned>(std::stoull(found->second()));
    }

    // Start-to-goal points of a solution callback: BIT* and ABIT* pass goal to start, AIT*
    // start to goal, and RRT* only the interior states, so the tree supplies its ends.
    std::vector<Point> path(const std::vector<const ob::State *> &states) const {
        if (rrt)
            return dynamic_cast<const RRTInspection &>(*rrt).snapshot(states);

        std::vector<Point> out;
        for (const auto *state : states)
            out.push_back(point(state));
        if (bit)
            std::reverse(out.begin(), out.end());

        return out;
    }
};

Baseline makeBaseline(const RpProblem &problem, const std::string &id, const RpBitOptions &common) {
    Baseline b;
    const auto &si = problem.si;
    if (id == "bitstar" || id == "abitstar") {
        if (id == "bitstar") {
            b.bit = std::make_shared<og::BITstar>(si, "BITstar_baseline");
            b.name = "ompl::geometric::BITstar";
        } else {
            b.bit = std::make_shared<og::ABITstar>(si, "ABITstar_baseline");
            b.name = "ompl::geometric::ABITstar";
        }

        b.planner = b.bit;
        b.bit->setSamplesPerBatch(RP_OMPL_UNIT);
        b.bit->setRewireFactor(common.rewire_factor);
        b.bit->setUseKNearest(true);
        b.bit->setJustInTimeSampling(false);
        b.bit->setPruning(true);
        b.bit->setDropSamplesOnPrune(false);
        b.bit->setConsiderApproximateSolutions(false);
    } else if (id == "aitstar") {
        b.ait = std::make_shared<og::AITstar>(si);
        b.planner = b.ait;
        b.name = "ompl::geometric::AITstar";

        b.ait->setBatchSize(RP_OMPL_UNIT);
        b.ait->setRewireFactor(1.);
        b.ait->setUseKNearest(true);
        b.ait->enablePruning(true);
        b.ait->trackApproximateSolutions(false);
        b.ait->setMaxNumberOfGoals(1u);
    } else if (id == "informed_rrtstar") {
        b.rrt = std::make_shared<ObservedRRTstar<og::InformedRRTstar>>(si);
        b.planner = b.rrt;
        b.name = "ompl::geometric::InformedRRTstar";

        // OMPL's automatic range; J has no closed-form informed measure.
        b.rrt->setRange(0.);
        b.rrt->setGoalBias(.05);
        b.rrt->setKNearest(true);
        b.rrt->setRewireFactor(common.rewire_factor);
        b.rrt->setDelayCC(true);
        b.rrt->setNumSamplingAttempts(common.sample_attempts);
        b.rrt->setAdmissibleCostToCome(true);
        b.rrt->setTreePruning(true);
        b.rrt->setInformedSampling(true);
        b.rrt->setPrunedMeasure(false);
        b.rrt->setSampleRejection(false);
        b.rrt->setNewStateRejection(false);
        b.rrt->setOrderedSampling(false);
    } else {
        throw std::runtime_error("unknown baseline planner: " + id);
    }

    b.planner->setProblemDefinition(problem.pdef);
    b.planner->setup();
    const bool effective =
        b.bit ? b.bit->getUseKNearest() && !b.bit->getJustInTimeSampling() && b.bit->getPruning() &&
                    b.bit->getSamplesPerBatch() == RP_OMPL_UNIT &&
                    b.bit->getRewireFactor() == common.rewire_factor
        : b.ait ? b.ait->getBatchSize() == RP_OMPL_UNIT && b.ait->getRewireFactor() == 1. &&
                      b.ait->getUseKNearest() && b.ait->isPruningEnabled() &&
                      !b.ait->areApproximateSolutionsTracked() && b.ait->getMaxNumberOfGoals() == 1u
                : b.rrt->getTreePruning() && b.rrt->getInformedSampling() &&
                      !b.rrt->getPrunedMeasure() && b.rrt->getAdmissibleCostToCome() &&
                      b.rrt->getKNearest() && b.rrt->getDelayCC() && !b.rrt->getOrderedSampling() &&
                      !b.rrt->getSampleRejection() && !b.rrt->getNewStateRejection() &&
                      b.rrt->getRange() > 0. && b.rrt->getRewireFactor() == common.rewire_factor;

    if (!effective)
        throw std::runtime_error("requested baseline policy is not effective: " + id);
    return b;
}

}  // namespace

ob::OptimizationObjectivePtr rpOmplObjective(const ob::SpaceInformationPtr &si,
                                             std::shared_ptr<RpObjective> inner,
                                             RpOmplDraws &draws) {
    return std::make_shared<CountingObjective>(si, std::move(inner), draws);
}

RpOmplRunResult runRpOmpl(const Terrain &map, std::shared_ptr<const SafetyField> field, Point start,
                          Point goal, const RpOmplOptions &options) {
    const auto began = Clock::now();
    RpOmplRunResult out;
    RpRunResult &result = out.run;
    if (!std::isfinite(options.budget_s) || options.budget_s <= 0. ||
        !std::isfinite(options.stop_relative_eps) || options.stop_relative_eps < 0. ||
        options.window_samples % RP_OMPL_UNIT != 0)
        throw std::runtime_error("invalid baseline run options");

    auto safety = std::make_shared<const SafetyPolicy>(map, std::move(field), 40., 35.);
    if (!safety->validState(start)) {
        result.status = "INVALID_START";
        result.termination = "INVALID_QUERY";
        return out;
    }
    if (!safety->validState(goal)) {
        result.status = "INVALID_GOAL";
        result.termination = "INVALID_QUERY";
        return out;
    }

    ompl::RNG::setSeed(static_cast<unsigned>(options.planner_seed));
    out.policy_s = seconds(began);

    RpBitOptions common;
    common.lambda = options.lambda;
    common.samples_per_batch = RP_OMPL_UNIT;
    common.batch_after_first_solution = 0;
    common.potential = false;

    // Declared before the planner, which refers to all of them.
    std::unique_ptr<RpFastSlopeEnvelope> envelope;
    auto problem = makeRpProblem(map, safety, start, goal, common, result.counters, result.rp);
    problem.planner.reset();  // only the space, the objective and the query are needed
    const auto &integrator = problem.objective->integrator();
    result.lower_bound = problem.objective->lowerBoundStartGoal();
    out.problem_s = seconds(began) - out.policy_s;
    const auto envelopeStart = Clock::now();
    if (options.fast_validity)
        envelope = std::make_unique<RpFastSlopeEnvelope>(map);
    out.envelope_s = seconds(envelopeStart);
    const auto plannerStart = Clock::now();

    const RpFastSlopeEnvelope *shortcut = envelope.get();
    problem.si->setStateValidityChecker([safety, &map, shortcut, &result,
                                         &out](const ob::State *state) {
        ++result.counters.safety_state_checks;
        const auto q = point(state);
        const auto reason = shortcut
                                ? rpFastRejectionReason(*safety, map, *shortcut, q, q, out.slope)
                                : safety->rejectionReason(q, q);

        // The batch planners check a sample right after drawing it.
        if (out.draws.pending) {
            out.draws.pending = false;
            if (reason.empty())
                ++out.draws.valid;
        }

        return reason.empty();
    });

    problem.si->setMotionValidator(std::make_shared<SharedMotionValidator>(
        problem.si, map, safety, shortcut, result.counters, out.slope, options.test_motion_filter));
    problem.si->setup();
    problem.pdef->setOptimizationObjective(
        rpOmplObjective(problem.si, problem.objective, out.draws));
    const Baseline baseline = makeBaseline(problem, options.planner, common);
    out.planner_class = baseline.name;
    baseline.planner->params().getParams(out.planner_params);
    out.planner_s = seconds(plannerStart);
    result.setup_s = seconds(began);

    std::vector<Point> pending;
    double pendingCost = INF, pendingElapsed = 0., published = INF, reference = INF;
    bool hasPending = false, converged = false, worked = false;
    std::uint64_t lastUnit = 0, searched = 0, stale = 0;
    double refinedRaw = INF;  // C3: lowest unrefined cost among the paths refined so far
    ob::ScopedState<> from(problem.space), to(problem.space);  // scratch states of the audit

    const auto safe = [&](const std::vector<Point> &path) {
        if (path.size() == 1)
            return safety->validState(path[0]);

        for (std::size_t i = 1; i < path.size(); ++i)
            if (!safety->validMotion(path[i - 1], path[i]))
                return false;

        return !path.empty();
    };

    // Publish the pending incumbent. Refinement follows RP-BIT*'s lazy rule
    // (C3): an incumbent whose raw cost has not dropped by eps since the last
    // refined one waits, unless the window could close at this boundary.
    const auto process = [&](bool refine, bool closing) {
        if (!hasPending)
            return;
        if (refine && options.refine && !closing && !result.publications.empty() &&
            !(pendingCost < refinedRaw * (1. - options.stop_relative_eps))) {
            ++out.slope.refine_deferred;
            return;
        }

        hasPending = false;
        std::vector<Point> path = pending;
        RpPathCost cost = rpPathCost(integrator, options.lambda, path);
        const char *origin = "ompl_intermediate_solution_callback";
        double stamp = pendingElapsed;

        if (refine && options.refine) {
            const auto refineStart = Clock::now();
            auto refined =
                rpRefine(*safety, integrator, options.lambda, pending, options.refinement);
            result.rp.refine_edge_evaluations += refined.edge_evaluations;
            result.rp.refine_validity_checks += refined.validity_checks;
            result.refine_s += seconds(refineStart);
            ++result.refinements;
            refinedRaw = std::min(refinedRaw, pendingCost);

            const double now = seconds(began);
            if (refined.cost.valid && now <= options.budget_s && safe(refined.path)) {
                path = std::move(refined.path);
                cost = refined.cost;
                origin = "rp_refinement";
                stamp = now;
            }
        }

        if (!cost.valid || !safe(path))
            throw std::logic_error("baseline incumbent failed the safety or objective contract");

        // OMPL may overrun the budget; nothing later counts.
        if (stamp > options.budget_s) {
            ++out.late_incumbents;
            return;
        }

        if (std::isfinite(published) &&
            !(cost.objective < published - 1e-6 * std::max(1., published)))
            return;

        RpPublication item;
        item.id = result.publications.size();
        item.origin = origin;
        item.elapsed_s = stamp;
        item.bitstar_cost = pendingCost;
        item.batch = static_cast<unsigned>(lastUnit);
        item.path = std::move(path);
        item.cost = cost;

        published = cost.objective;
        result.publications.push_back(std::move(item));
    };

    if (same(start, goal)) {
        pending = {start};
        pendingCost = 0.;
        pendingElapsed = seconds(began);
        hasPending = true;
        process(false, true);
        result.status = "EXACT_SOLUTION";
        result.termination = "ANALYTIC_IDENTITY_QUERY";
        result.actual_wall_s = seconds(began);
        return out;
    }

    problem.pdef->setIntermediateSolutionCallback([&](const ob::Planner *,
                                                      const std::vector<const ob::State *> &states,
                                                      const ob::Cost cost) {
        pending = baseline.path(states);
        if (pending.size() < 2 || !same(pending.front(), start) || !same(pending.back(), goal))
            throw std::runtime_error("baseline callback endpoint mismatch");

        pendingCost = cost.value();
        pendingElapsed = seconds(began);
        hasPending = true;
        ++result.raw_incumbents;

        // Runtime audit on every real incumbent, as in RP-BIT*: each bound stays below
        // the true cost it estimates, and the planner's own cost is the J of this path.
        const auto exceeds = [](double bound, double value) {
            return bound > value * (1. + 1e-9) + 1e-9;
        };

        std::vector<double> fromStart(pending.size(), 0.);
        for (std::size_t i = 1; i < pending.size(); ++i) {
            const auto edge = integrator.evaluate(pending[i - 1], pending[i]);
            const double value = edge.length + options.lambda * edge.exposure / 40.;
            fromStart[i] = fromStart[i - 1] + value;
            setPoint(from.get(), pending[i - 1]);
            setPoint(to.get(), pending[i]);
            if (exceeds(problem.objective->motionCostHeuristic(from.get(), to.get()).value(),
                        value))
                ++result.rp.heuristic_violations;
        }

        for (std::size_t i = 0; i < pending.size(); ++i) {
            const auto bound = problem.objective->bounds(pending[i]);
            if (exceeds(bound.g, fromStart[i]) || exceeds(bound.h, fromStart.back() - fromStart[i]))
                ++result.rp.heuristic_violations;
        }

        if (!(std::abs(pendingCost - fromStart.back()) <= 1e-6 * std::max(1., fromStart.back())))
            ++out.cost_mismatches;
        if (!options.refine)
            process(false, true);
    });

    // Units of RP_OMPL_UNIT samples. A batch planner has drawn its
    // newest batch but not searched it, so only the batches before it
    // count, as for RP-BIT*; an RRT* iteration counts once it is over.
    const auto currentUnit = [&]() -> std::uint64_t {
        if (baseline.bit)
            return baseline.bit->numBatches();
        return (baseline.ait ? out.draws.valid : baseline.rrt->numIterations()) / RP_OMPL_UNIT;
    };

    // A path still waiting for refinement counts too: once the planner's own cost is at the bound
    // there is no better sample to draw, so AIT* would wait for a unit boundary that never comes.
    const auto atLowerBound = [&] {
        return std::min(published, pendingCost) <= result.lower_bound * (1. + 1e-9) + 1e-9;
    };

    const auto status = baseline.planner->solve(ob::PlannerTerminationCondition([&]() {
        const std::uint64_t unit = currentUnit();
        if (unit != lastUnit) {
            lastUnit = unit;
            const std::uint64_t now = RP_OMPL_UNIT * (baseline.rrt || unit == 0 ? unit : unit - 1),
                                completed = now - searched;
            searched = now;
            const double refineBefore = result.refine_s;
            process(true, options.window_samples && stale + completed >= options.window_samples);

            if (options.window_samples && !result.publications.empty()) {
                if (published < reference * (1. - options.stop_relative_eps)) {
                    reference = published;
                    stale = 0;
                } else if ((stale += completed) >= options.window_samples) {
                    converged = true;
                }
            }

            RpOmplUnit entry;
            entry.unit = unit;
            entry.searched = searched;
            entry.stale = stale;
            entry.elapsed_s = seconds(began);
            entry.planner_cost = baseline.cost();
            entry.published = published;
            entry.refine_s = result.refine_s - refineBefore;

            out.units.push_back(entry);
        }

        if (options.test_max_units && unit >= options.test_max_units)
            worked = true;

        // AIT* and RRT* do not stop at the lower bound, where no better sample exists to draw.
        return converged || worked || atLowerBound() || seconds(began) >= options.budget_s;
    }));

    process(seconds(began) < options.budget_s, true);
    result.actual_wall_s = seconds(began);
    result.iterations = baseline.iterations();
    result.batches = static_cast<unsigned>(lastUnit);
    result.status = !result.publications.empty() ? "EXACT_SOLUTION" : "NO_SOLUTION";
    (void)status;
    result.termination = converged                                  ? "CONVERGED_NO_IMPROVEMENT"
                         : worked                                   ? "WORK_BUDGET"
                         : atLowerBound()                           ? "LOWER_BOUND_REACHED"
                         : result.actual_wall_s >= options.budget_s ? "TIME_BUDGET"
                                                                    : "UNKNOWN_NATIVE_PLANNER_STOP";

    return out;
}

}  // namespace terrain25d
