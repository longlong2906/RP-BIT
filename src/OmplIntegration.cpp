#include "terrain25d/OmplIntegration.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace terrain25d {
namespace {

void recordSafetyRejection(PolicyCounters &c, const std::string &reason) {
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

}  // namespace

Point point(const ob::State *state) {
    auto s = state->as<ob::RealVectorStateSpace::StateType>();
    return {s->values[0], s->values[1]};
}

void setPoint(ob::State *state, Point p) {
    auto s = state->as<ob::RealVectorStateSpace::StateType>();
    s->values[0] = p.x;
    s->values[1] = p.y;
}

bool SingletonGoal::isSatisfied(const ob::State *s) const {
    return isSatisfied(s, nullptr);
}

bool SingletonGoal::isSatisfied(const ob::State *s, double *distance) const {
    Point a = point(s), b = point(getState());
    if (distance)
        *distance = distanceXY(a, b);
    return a.x == b.x && a.y == b.y;
}

bool TerrainMotionValidator::checkMotion(const ob::State *a, const ob::State *b) const {
    ++counters_.safety_motion_checks;
    const auto reason = safety_->rejectionReason(point(a), point(b));
    recordSafetyRejection(counters_, reason);

    const bool ok = reason.empty();
    if (ok)
        ++valid_;
    else
        ++invalid_;

    return ok;
}

bool TerrainMotionValidator::checkMotion(const ob::State *a, const ob::State *b,
                                         std::pair<ob::State *, double> &last) const {
    // On success the API requires both output arguments to remain untouched.
    if (checkMotion(a, b))
        return true;

    Point u = point(a), v = point(b);
    double lo = 0, hi = 1;

    // Monotone predicate is validity of the ENTIRE prefix capsule, not just a point.
    for (int k = 0; k < 55; ++k) {
        double mid = (lo + hi) / 2;
        Point end{u.x + mid * (v.x - u.x), u.y + mid * (v.y - u.y)};
        if (safety_->validMotion(u, end))
            lo = mid;
        else
            hi = mid;
    }

    last.second = lo;
    if (last.first)
        setPoint(last.first, {u.x + lo * (v.x - u.x), u.y + lo * (v.y - u.y)});
    return false;
}

TerrainInformedSampler::TerrainInformedSampler(const ob::ProblemDefinitionPtr &p,
                                               unsigned int attempts, const Terrain &map,
                                               Point start, Point goal, PolicyCounters &counters,
                                               std::shared_ptr<const SafetyPolicy> safety)
    : ob::InformedSampler(p, attempts),
      map_(map),
      start_(start),
      goal_(goal),
      counters_(counters),
      safety_(std::move(safety)) {}

bool TerrainInformedSampler::sampleUniform(ob::State *state, const ob::Cost &max) {
    ++counters_.sampler_one_bound_calls;
    return sampleUniform(state, ob::Cost(0), max);
}

bool TerrainInformedSampler::sampleUniform(ob::State *state, const ob::Cost &minCost,
                                           const ob::Cost &maxCost) {
    ++counters_.sampler_interval_calls;
    double lo = minCost.value(), hi = maxCost.value();
    auto fail = [&](std::uint64_t &reason) {
        ++reason;
        ++counters_.exhausted_calls;
        return false;
    };

    if (std::isnan(lo) || std::isnan(hi) || lo < 0 || hi <= lo || hi <= 0 || !std::isfinite(lo))
        return fail(counters_.sampler_invalid_interval_calls);

    bool finite = std::isfinite(hi);
    if (finite)
        ++counters_.sampler_finite_bound_calls;
    const double focal = distanceXY(start_, goal_);
    if (finite && hi <= map_.lowerBound(start_, goal_, true))
        return fail(counters_.sampler_lower_bound_rejected_calls);

    const Rect bounds = map_.bounds();
    const double domainArea = (bounds.xmax - bounds.xmin) * (bounds.ymax - bounds.ymin);
    const double major = hi / 2;
    const double minor = finite ? .5 * std::sqrt(std::max(0., (hi - focal) * (hi + focal))) : 0.;
    const double ellipseArea =
        finite ? std::acos(-1.) * major * minor : std::numeric_limits<double>::infinity();
    const bool ellipse = finite && ellipseArea < domainArea;
    const double cosTheta = focal > 0 ? (goal_.x - start_.x) / focal : 1;
    const double sinTheta = focal > 0 ? (goal_.y - start_.y) / focal : 0;
    const Point center{(start_.x + goal_.x) / 2, (start_.y + goal_.y) / 2};

    // Atlas is only a proposal superset. Geometry and exact swept slope remain
    // the state validator's responsibility; do not discard partially valid cells.
    const double area = safety_->atlasArea();
    if (area <= 0)
        return fail(counters_.sampler_proposal_limit_calls);

    const bool useAtlas = area <= std::min(domainArea, ellipseArea);
    for (unsigned int attempt = 0; attempt < numIters_; ++attempt) {
        ++counters_.sample_proposals;
        if (finite)
            ++counters_.finite_bound_sample_proposals;

        Point q{};
        if (useAtlas) {
            ++counters_.atlas_sample_proposals;

            // Named draws avoid unspecified C++ argument evaluation order.
            const double areaUnit = rng_.uniform01(), xUnit = rng_.uniform01(),
                         yUnit = rng_.uniform01();
            q = safety_->sampleAtlas(areaUnit, xUnit, yUnit);
        } else if (ellipse) {
            ++counters_.ellipse_sample_proposals;
            double r = std::sqrt(rng_.uniform01()), angle = 2 * std::acos(-1.) * rng_.uniform01();
            double x = r * major * std::cos(angle), y = r * minor * std::sin(angle);
            q = {center.x + cosTheta * x - sinTheta * y, center.y + sinTheta * x + cosTheta * y};
        } else {
            q = {rng_.uniformReal(bounds.xmin, bounds.xmax),
                 rng_.uniformReal(bounds.ymin, bounds.ymax)};
        }

        if (q.x < bounds.xmin || q.x > bounds.xmax || q.y < bounds.ymin || q.y > bounds.ymax) {
            ++counters_.rejected_bounds;
            if (finite)
                ++counters_.finite_bound_rejected_bounds;
            continue;
        }

        double z = 0;
        if (!map_.height(q, z)) {
            ++counters_.rejected_nodata;
            if (finite)
                ++counters_.finite_bound_rejected_nodata;
            continue;
        }

        setPoint(state, q);

        // Exercise the separate objective cost-to-go hook here. BIT* itself calls
        // motionCostHeuristic to each explicit goal; see the pinned source audit.
        const double estimate =
            opt_->motionCostHeuristic(probDefn_->getStartState(0), state).value() +
            opt_->costToGo(state, probDefn_->getGoal().get()).value();

        if (estimate < lo || estimate >= hi) {
            ++counters_.rejected_heuristic;
            if (finite)
                ++counters_.finite_bound_rejected_heuristic;
            continue;
        }

        ++counters_.samples_returned;
        if (finite)
            ++counters_.finite_bound_samples_returned;

        // Footprint validity is checked once by ImplicitGraph::updateSamples.
        return true;
    }

    return fail(counters_.sampler_proposal_limit_calls);
}

double TerrainInformedSampler::getInformedMeasure(const ob::Cost &) const {
    ++counters_.measure_calls;
    return space_->getMeasure();
}

double TerrainInformedSampler::getInformedMeasure(const ob::Cost &min, const ob::Cost &max) const {
    ++counters_.measure_calls;

    // The interval upper bound is not the difference of equal fallback areas.
    return max.value() <= min.value() ? 0 : space_->getMeasure();
}

}  // namespace terrain25d
