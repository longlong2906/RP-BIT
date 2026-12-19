// The OMPL layer shared by RP-BIT* and the OMPL baselines: goal, motion validator, the informed
// sampler without the risk potential, and the pinned RRT* pruning patch.
#include "terrain25d/RpBit.hpp"

#include <ompl/base/ScopedState.h>
#include <ompl/util/Console.h>
#include <algorithm>
#include <iostream>
#include <limits>

using namespace terrain25d;
namespace {

const double INF = std::numeric_limits<double>::infinity();

void check(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}

void near(double a, double b) {
    check(std::isfinite(a) && std::isfinite(b) &&
              std::abs(a - b) <= 1e-8 + 1e-8 * std::max(std::abs(a), std::abs(b)),
          "analytic value differs");
}

Terrain flat(int extent, std::vector<Rect> obstacles = {}) {
    return Terrain(extent + 1, extent + 1, 0, 0, 1, 1,
                   std::vector<double>((extent + 1) * (extent + 1)),
                   std::vector<int>(extent * extent), std::move(obstacles), .1, 0, 35);
}

std::shared_ptr<const SafetyField> field(int extent, std::vector<double> risk) {
    return std::make_shared<const SafetyField>(extent, extent, 0, 0, 1, extent, extent,
                                               std::vector<int>(risk.size(), 1), std::move(risk));
}

// Risk 41 on the closed strip [9,12] x [7,14] of a 20 m square; zero elsewhere, so J is the length.
std::shared_ptr<const SafetyField> stripField() {
    std::vector<double> risk(400, 0.);
    for (int j = 7; j < 14; ++j)
        for (int i = 9; i < 12; ++i)
            risk[j * 20 + i] = 41.;

    return field(20, risk);
}

struct Fixture {
    Fixture(const Terrain &map, std::shared_ptr<const SafetyField> risks, Point start, Point goal,
            unsigned attempts = 100) {
        RpBitOptions options;
        options.lambda = 33.;
        options.potential = false;
        options.sample_attempts = attempts;

        p = makeRpProblem(map,
                          std::make_shared<const SafetyPolicy>(map, std::move(risks), 40., 35.),
                          start, goal, options, policy, rp);
        sampler = p.objective->allocInformedStateSampler(p.pdef, attempts);
    }

    PolicyCounters policy;
    RpCounters rp;
    RpProblem p;
    ob::InformedSamplerPtr sampler;
};

void goalAndMotionValidator() {
    const auto map = flat(20);
    Fixture f(map, stripField(), {2, 10}, {18, 10});
    const auto &si = f.p.si;
    ob::ScopedState<> a(f.p.space), b(f.p.space), end(f.p.space);
    const auto *goal = f.p.pdef->getGoal().get();
    setPoint(a.get(), {18. - 1e-10, 10});
    check(!goal->isSatisfied(a.get()), "near goal incorrectly exact");

    setPoint(a.get(), {18, 10});
    check(goal->isSatisfied(a.get()), "singleton goal missed");
    setPoint(a.get(), {2, 10});
    setPoint(b.get(), {18, 10});
    near(f.p.objective->motionCost(a.get(), b.get()).value(), 16. + 33. * 41. * 3. / 40.);
    check(!si->checkMotion(a.get(), b.get()), "a finite cost made an unsafe edge valid");

    // Last valid prefix: up to the first risk cell at x = 9, i.e. 7/16 of the edge.
    std::pair<ob::State *, double> last{end.get(), .123};
    check(!si->getMotionValidator()->checkMotion(a.get(), b.get(), last),
          "last-valid overload accepted an unsafe edge");
    check(last.second > .43 && last.second <= .4375,
          "last-valid prefix did not stop at the first risk cell");
    check(si->isValid(last.first) && si->checkMotion(a.get(), last.first),
          "last-valid overload returned an unsafe prefix");

    // On success both outputs stay as the caller left them.
    setPoint(b.get(), {2, 2});
    setPoint(end.get(), {.7, .8});
    last.second = .123;
    check(si->getMotionValidator()->checkMotion(a.get(), b.get(), last), "safe edge rejected");
    check(last.second == .123 && point(end.get()).x == .7 && point(end.get()).y == .8,
          "successful check changed the caller's outputs");
    check(f.policy.safety_risk_rejections > 0 && f.policy.safety_motion_checks == 4,
          "safety counters are wrong");
}

void samplerWithoutPotential() {
    const Point start{2, 10}, goal{18, 10};
    const auto map = flat(20);
    Fixture f(map, stripField(), start, goal);
    auto &sampler = *f.sampler;
    const auto &c = f.policy;
    ob::ScopedState<> state(f.p.space);
    check(!sampler.hasInformedMeasure(), "sampler claims an exact informed measure");

    near(sampler.getInformedMeasure(ob::Cost(17), ob::Cost(25)), 400.);
    check(sampler.getInformedMeasure(ob::Cost(25), ob::Cost(17)) == 0.,
          "empty interval has a positive measure");

    const auto draw = [&](double lo, double hi, unsigned count) {
        unsigned accepted = 0;
        for (unsigned k = 0; k < count; ++k)
            if (sampler.sampleUniform(state.get(), ob::Cost(lo), ob::Cost(hi))) {
                const Point q = point(state.get());
                const double bound = distanceXY(start, q) + distanceXY(q, goal);
                check(bound >= lo && bound < hi, "sampler violated the J interval");

                ++accepted;
            }

        return accepted;
    };

    // The ellipse is smaller than the safe cells for a tight bound, larger for a loose one.
    check(
        draw(0., 18., 500) > 400 && c.ellipse_sample_proposals > 0 && c.atlas_sample_proposals == 0,
        "tight bound must draw from the ellipse");

    const auto ellipse = c.ellipse_sample_proposals;
    check(draw(17., 40., 500) > 400 && c.atlas_sample_proposals > 0 &&
              c.ellipse_sample_proposals == ellipse,
          "loose bound must draw from the safe cells");
    check(draw(0., INF, 200) == 200, "sampling without a solution failed");
    check(c.finite_bound_sample_proposals > 0 &&
              c.sample_proposals > c.finite_bound_sample_proposals &&
              c.finite_bound_sample_proposals ==
                  c.finite_bound_samples_returned + c.finite_bound_rejected_bounds +
                      c.finite_bound_rejected_nodata + c.finite_bound_rejected_heuristic,
          "finite-bound counters do not add up");

    for (const auto &interval :
         {std::make_pair(18., 18.), std::make_pair(19., 18.), std::make_pair(0., 16.),
          std::make_pair(0., 0.), std::make_pair(-1., 20.), std::make_pair(0., double(NAN)),
          std::make_pair(INF, INF)})
        check(!sampler.sampleUniform(state.get(), ob::Cost(interval.first),
                                     ob::Cost(interval.second)),
              "empty or invalid interval accepted");

    Fixture same(map, stripField(), start, start);
    check(same.sampler->sampleUniform(state.get(), ob::Cost(1.)), "start=goal sampler failed");
    Fixture blocked(map, field(20, std::vector<double>(400, 41.)), start, goal, 7);
    check(!blocked.sampler->sampleUniform(state.get(), ob::Cost(INF)) &&
              blocked.policy.sample_proposals == 0,
          "no safe cell, but a sample was drawn");

    // A safe cell that an obstacle covers only in part stays in the proposal set.
    const auto partial = flat(4, {{1, 1, 1.4, 1.4}});
    Fixture g(partial, field(4, std::vector<double>(16, 0.)), {.5, .5}, {3.5, 3.5});
    unsigned free = 0;
    for (unsigned k = 0; k < 2500; ++k)
        if (g.sampler->sampleUniform(state.get(), ob::Cost(INF))) {
            const auto q = point(state.get());
            free += q.x > 1.6 && q.x < 2 && q.y > 1.6 && q.y < 2;
        }

    check(free > 5, "the free part of a partly blocked cell is never sampled");
}

// Exposes the protected pruning methods of OMPL's RRT*.
class PruningProbe : public ompl::geometric::RRTstar {
public:
    using RRTstar::RRTstar;

    Motion *add(Point q, Motion *parent = nullptr) {
        auto *m = new Motion(si_);
        setPoint(m->state, q);
        m->parent = parent;
        m->incCost = parent ? opt_->motionCost(parent->state, m->state) : opt_->identityCost();
        m->cost = parent ? opt_->combineCosts(parent->cost, m->incCost) : opt_->identityCost();

        if (parent)
            parent->children.push_back(m);
        else
            startMotions_.push_back(m);

        nn_->add(m);
        return m;
    }

    double estimate(const Motion *m) const { return solutionHeuristic(m).value(); }

    double withoutPatch(const Motion *m) const {
        return opt_->motionCost(startMotions_.front()->state, m->state).value() +
               opt_->costToGo(m->state, pdef_->getGoal().get()).value();
    }

    void incumbent(Motion *m) {
        bestGoalMotion_ = m;
        m->inGoal = true;
        goalMotions_.push_back(m);
        bestCost_ = m->cost;
    }

    int prune() { return pruneTree(bestCost_); }

    bool contains(const Motion *m) const {
        std::vector<Motion *> motions;
        nn_->list(motions);
        return std::find(motions.begin(), motions.end(), m) != motions.end();
    }
};

void rrtstarPruningPatch() {
    // A risk 40 block lies on the straight edge start -> q; the way round it is free of risk.
    std::vector<double> risk(100, 0.);
    risk[4 * 10 + 5] = risk[5 * 10 + 5] = 40.;
    const auto map = flat(10);
    const Point start{1, 5}, goal{9, 8}, q{9, 5};
    Fixture f(map, field(10, risk), start, goal);

    PruningProbe probe(f.p.si);
    probe.setProblemDefinition(f.p.pdef);
    probe.setTreePruning(true);
    probe.setPrunedMeasure(false);
    probe.setAdmissibleCostToCome(true);
    probe.setup();

    auto *root = probe.add(start);
    auto *incumbent = probe.add(goal, probe.add({9, 3}, probe.add({1, 3}, root)));
    near(incumbent->cost.value(), 15.);  // 2 + 8 + 5, all without risk
    probe.incumbent(incumbent);
    auto *candidate = probe.add(q, root), *removable = probe.add({.2, .2}, root);
    near(candidate->cost.value(), 8. + 33.);

    // OMPL's own estimate uses the cost of the straight
    // edge and would drop q, which improves the path.
    near(probe.withoutPatch(candidate), 44.);
    near(probe.estimate(candidate), 11.);
    const auto calls = f.policy.motion_heuristic_calls;
    const int removed = probe.prune();
    check(f.policy.motion_heuristic_calls > calls, "pruning did not use the heuristic");
    check(probe.contains(candidate), "pruning removed a state that can improve the path");
    check(!probe.contains(removable) && removed > 0,
          "pruning kept a state that cannot improve the path");
}

}  // namespace

int main() {
    try {
        ompl::msg::setLogLevel(ompl::msg::LOG_ERROR);
        ompl::RNG::setSeed(73129);
        goalAndMotionValidator();
        samplerWithoutPotential();
        rrtstarPruningPatch();
        std::cout << "PASS singleton goal, last-valid motion check, "
                     "sampler without potential, RRT* pruning patch\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FAIL " << e.what() << '\n';
        return 1;
    }
}
