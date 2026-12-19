#pragma once

#include "terrain25d/Terrain.hpp"
#include "terrain25d/Safety.hpp"

#include <ompl/base/MotionValidator.h>
#include <ompl/base/OptimizationObjective.h>
#include <ompl/base/goals/GoalState.h>
#include <ompl/base/samplers/InformedStateSampler.h>
#include <ompl/base/spaces/RealVectorStateSpace.h>
#include <ompl/geometric/planners/informedtrees/BITstar.h>
#include <ompl/geometric/planners/informedtrees/ABITstar.h>
#include <ompl/geometric/planners/informedtrees/AITstar.h>
#include <ompl/geometric/planners/rrt/RRTstar.h>
#include <ompl/geometric/planners/rrt/InformedRRTstar.h>
#include <ompl/util/RandomNumbers.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace terrain25d {

namespace ob = ompl::base;

struct PolicyCounters {
    std::uint64_t motion_cost_calls = 0;
    std::uint64_t motion_heuristic_calls = 0;
    std::uint64_t from_start_calls = 0;
    std::uint64_t to_goal_calls = 0;
    std::uint64_t cost_to_go_calls = 0;
    std::uint64_t sampler_allocations = 0;
    std::uint64_t sampler_one_bound_calls = 0;
    std::uint64_t sampler_interval_calls = 0;
    std::uint64_t sampler_finite_bound_calls = 0;
    std::uint64_t sample_proposals = 0;
    std::uint64_t samples_returned = 0;
    std::uint64_t rejected_bounds = 0;
    std::uint64_t rejected_nodata = 0;
    std::uint64_t rejected_heuristic = 0;
    std::uint64_t exhausted_calls = 0;
    std::uint64_t measure_calls = 0;
    std::uint64_t finite_bound_sample_proposals = 0;
    std::uint64_t finite_bound_samples_returned = 0;
    std::uint64_t finite_bound_rejected_bounds = 0;
    std::uint64_t finite_bound_rejected_nodata = 0;
    std::uint64_t finite_bound_rejected_heuristic = 0;
    std::uint64_t sampler_invalid_interval_calls = 0;
    std::uint64_t sampler_lower_bound_rejected_calls = 0;
    std::uint64_t sampler_proposal_limit_calls = 0;
    std::uint64_t safety_state_checks = 0;
    std::uint64_t safety_motion_checks = 0;
    std::uint64_t safety_geometry_rejections = 0;
    std::uint64_t safety_support_rejections = 0;
    std::uint64_t safety_risk_rejections = 0;
    std::uint64_t safety_slope_rejections = 0;
    std::uint64_t atlas_sample_proposals = 0;
    std::uint64_t ellipse_sample_proposals = 0;
};

// Additive SEM-risk exposure is distinct from unique-cell path PRI.
struct SemExposureConfig {
    double lambda = 1.;
    double risk_scale = 40.;
};

Point point(const ob::State *state);
void setPoint(ob::State *state, Point p);

class SingletonGoal final : public ob::GoalState {
public:
    explicit SingletonGoal(const ob::SpaceInformationPtr &si) : ob::GoalState(si) {}
    bool isSatisfied(const ob::State *state) const override;
    bool isSatisfied(const ob::State *state, double *distance) const override;
};

class TerrainMotionValidator final : public ob::MotionValidator {
public:
    TerrainMotionValidator(const ob::SpaceInformationPtr &si,
                           std::shared_ptr<const SafetyPolicy> safety, PolicyCounters &counters)
        : ob::MotionValidator(si), safety_(std::move(safety)), counters_(counters) {}
    bool checkMotion(const ob::State *a, const ob::State *b) const override;
    bool checkMotion(const ob::State *a, const ob::State *b,
                     std::pair<ob::State *, double> &last) const override;

private:
    std::shared_ptr<const SafetyPolicy> safety_;
    PolicyCounters &counters_;
};

class TerrainInformedSampler final : public ob::InformedSampler {
public:
    TerrainInformedSampler(const ob::ProblemDefinitionPtr &p, unsigned int attempts,
                           const Terrain &map, Point start, Point goal, PolicyCounters &counters,
                           std::shared_ptr<const SafetyPolicy> safety);
    bool sampleUniform(ob::State *state, const ob::Cost &max) override;
    bool sampleUniform(ob::State *state, const ob::Cost &min, const ob::Cost &max) override;
    bool hasInformedMeasure() const override { return false; }
    double getInformedMeasure(const ob::Cost &max) const override;
    double getInformedMeasure(const ob::Cost &min, const ob::Cost &max) const override;

private:
    const Terrain &map_;
    Point start_, goal_;
    PolicyCounters &counters_;
    ompl::RNG rng_;
    std::shared_ptr<const SafetyPolicy> safety_;
};

// Observation only: the algorithm remains the real OMPL Base implementation.
// RRTstar's callback omits both endpoints; recover the actual endpoint states
// from its current incumbent, rather than inventing a connection to nominal goal.
class RRTInspection {
public:
    virtual ~RRTInspection() = default;
    virtual std::vector<Point> snapshot(const std::vector<const ob::State *> &interior) const = 0;
};

template <class Base>
class ObservedRRTstar final : public Base, public RRTInspection {
public:
    explicit ObservedRRTstar(const ob::SpaceInformationPtr &si) : Base(si) {}
    std::vector<Point> snapshot(const std::vector<const ob::State *> &interior) const override {
        if (!this->bestGoalMotion_)
            throw std::runtime_error("RRT callback without incumbent");

        std::vector<Point> reverse;
        for (auto *m = this->bestGoalMotion_; m; m = m->parent)
            reverse.push_back(point(m->state));
        if (reverse.size() < 2 || interior.size() != reverse.size() - 2)
            throw std::runtime_error("RRT callback interior size mismatch");

        for (std::size_t i = 0; i < interior.size(); ++i) {
            auto q = point(interior[i]);
            if (q.x != reverse[i + 1].x || q.y != reverse[i + 1].y)
                throw std::runtime_error("RRT callback interior order mismatch");
        }

        return {reverse.rbegin(), reverse.rend()};
    }
};

}  // namespace terrain25d
