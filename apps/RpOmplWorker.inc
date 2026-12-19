// Worker of the OMPL baselines (BIT*, ABIT*, AIT*, Informed RRT* on RP-BIT*'s J). Included after
// RpRefineReplayWorker.inc and RpBitFastWorker.inc; every other worker is unchanged.
// Output follows the RP-BIT* SEM-exposure schema, so the independent validators apply.
#include "terrain25d/RpOmpl.hpp"

int runRpOmplWorker(const bj::object &request, const fs::path &output, bool cloudHandshake) {
    using replay_detail::member;
    const auto requireString = [&](const char *key, const char *expected) {
        if (!request.if_contains(key) || bj::value_to<std::string>(request.at(key)) != expected)
            throw std::runtime_error(std::string("rp_ompl requires ") + key + "=" + expected);
    };

    requireString("planner_id", "rp_ompl");
    requireString("objective_type", "surface_length_sem_exposure");
    for (const auto &entry : request)
        if (!member(std::string(entry.key()),
                    {"planner_id", "variant_id", "planner_seed", "objective_type", "sem_exposure",
                     "map_path", "start", "goal", "planning_budget_s", "collision_index",
                     "cloud_phase_handshake", "safe_length", "rp_ompl"}))
            throw std::runtime_error("rp_ompl: unexpected request field " +
                                     std::string(entry.key()));

    if (!bj::value_to<bool>(request.at("collision_index")))
        throw std::runtime_error("rp_ompl requires collision_index");

    const std::string variant = bj::value_to<std::string>(request.at("variant_id"));
    if (variant.empty())
        throw std::runtime_error("rp_ompl requires a variant_id");

    const auto exposure = parseSemExposure(request.at("sem_exposure").as_object());

    // Every switch is registered explicitly: no arm relies on a default.
    const auto &registered = request.at("rp_ompl").as_object();
    if (registered.size() != 3 || !registered.if_contains("planner") ||
        !registered.if_contains("refine") || !registered.if_contains("window_samples"))
        throw std::runtime_error("rp_ompl: exactly {planner, refine, window_samples} required");

    RpOmplOptions options;
    options.planner = bj::value_to<std::string>(registered.at("planner"));
    if (!member(options.planner, {"bitstar", "abitstar", "aitstar", "informed_rrtstar"}))
        throw std::runtime_error(
            "rp_ompl: planner must be bitstar, abitstar, aitstar or informed_rrtstar");

    options.refine = bj::value_to<bool>(registered.at("refine"));
    options.window_samples = bj::value_to<unsigned>(registered.at("window_samples"));
    if (options.window_samples % RP_OMPL_UNIT != 0)
        throw std::runtime_error("rp_ompl: window_samples must be a multiple of 100");

    options.lambda = exposure.lambda;
    options.budget_s = bj::value_to<double>(request.at("planning_budget_s"));
    options.planner_seed = bj::value_to<unsigned>(request.at("planner_seed"));

    // Same safety contract as RpBitFastWorker.inc.
    const auto &safety = request.at("safe_length").as_object();
    for (const auto &entry : safety) {
        const auto key = entry.key();
        if (key != "field_path" && key != "risk_cap" && key != "slope_cap_deg" &&
            key != "atlas_sampling" && key != "policy_id" && key != "field_sha256" &&
            key != "cloud_sha256" && key != "builder_source_sha256")
            throw std::runtime_error("unknown rp_ompl safety field");
    }

    if (bj::value_to<std::string>(safety.at("policy_id")) != "safe_length_v1" ||
        bj::value_to<double>(safety.at("risk_cap")) != 40. ||
        bj::value_to<double>(safety.at("slope_cap_deg")) != 35. ||
        !bj::value_to<bool>(safety.at("atlas_sampling")))
        throw std::runtime_error("rp_ompl safety contract mismatch");

    const auto pointFrom = [&](const char *key) {
        const auto &a = request.at(key).as_array();
        if (a.size() != 2)
            throw std::runtime_error("XY endpoints required");

        Point p{bj::value_to<double>(a[0]), bj::value_to<double>(a[1])};
        if (!std::isfinite(p.x) || !std::isfinite(p.y))
            throw std::runtime_error("nonfinite endpoint");
        return p;
    };

    const auto start = pointFrom("start"), goal = pointFrom("goal");

    const auto beforeLoad = Clock::now();
    auto map = Terrain::load(bj::value_to<std::string>(request.at("map_path")));
    map.enableCollisionIndex();
    auto field = std::make_shared<const SafetyField>(
        rpFastLoadField(bj::value_to<std::string>(safety.at("field_path"))));
    const double preprocessing = seconds(beforeLoad);

    const auto beganUtc = utcTimestamp();
    if (cloudHandshake)
        savePhase(output, "SOLVING");

    map.resetCounters();
    const auto ompl = runRpOmpl(map, field, start, goal, options);
    const auto &run = ompl.run;
    const auto solveCounters = counterJson(map.counters(), run.counters);

    if (cloudHandshake)
        savePhase(output, "SERIALIZING");
    const auto serializationStart = Clock::now();

    // Reported metrics come from the canonical (rational)
    // integral, never from the search-time integral.
    const auto canonical = [&](const std::vector<Point> &path) {
        double length = 0., xy = 0., integral = 0.;
        const std::size_t edges = path.size() > 1 ? path.size() - 1 : 1;
        for (std::size_t i = 0; i < edges; ++i) {
            const auto a = path[i], b = path.size() > 1 ? path[i + 1] : a;
            const double cost = map.surfaceCost(a, b);
            const auto value = semExposureCanonical(map, *field, a, b);
            if (!std::isfinite(cost) || !value)
                throw std::runtime_error("published path has undefined canonical exposure");

            length += cost;
            xy += distanceXY(a, b);
            integral += *value;
        }

        return bj::object{{"cost_terrain_m", number(length)},
                          {"best_cost_terrain_m", number(length)},
                          {"length_xy_m", number(xy)},
                          {"sem_exposure_risk_m", number(integral)},
                          {"sem_exposure_normalized_m", number(integral / 40.)},
                          {"objective_value", number(length + exposure.lambda * integral / 40.)}};
    };

    const bool rrt = options.planner == "informed_rrtstar";
    const RpRefineOptions &refinement = options.refinement;
    bj::object params;
    for (const auto &entry : ompl.planner_params)
        params[entry.first] = entry.second;

    bj::array units;
    for (const auto &u : ompl.units)
        units.push_back(bj::object{{"unit", u.unit},
                                   {"searched_samples", u.searched},
                                   {"stale_samples", u.stale},
                                   {"elapsed_s", u.elapsed_s},
                                   {"planner_cost", number(u.planner_cost)},
                                   {"published_J", number(u.published)},
                                   {"refine_s", u.refine_s}});

    bj::object result{
        {"schema_version", 2},
        {"backend_id", "rp_ompl_v1"},
        {"planner_id", variant},
        {"backend_planner_id", "rp_ompl"},
        {"variant_id", variant},
        {"ompl_version", OMPL_VERSION},
        {"compiler", __VERSION__},
        {"state_dimension", 2},
        {"objective_type", "surface_length_sem_exposure"},
        {"requested_policy", "ompl_baseline_on_J"},
        {"requested_sem_exposure", request.at("sem_exposure")},
        {"effective_sem_exposure",
         {{"lambda", exposure.lambda},
          {"risk_scale", exposure.risk_scale},
          {"integral", "piecewise_constant_SEM_risk_ds_surface"},
          {"density_version", "exact_canonical_raster_v1"},
          {"search_integral",
           "double_single_pass_merge_v1_audited_against_canonical_at_serialization"},
          {"boundary_policy", "max_incident_supported_cells_on_positive_length_intervals"},
          {"risk_interpretation", "additive_SEM_exposure_proxy_not_unique_cell_PRI"}}},
        {"requested_safe_length", safety},
        {"effective_safe_length",
         {{"policy_id", "safe_length_v1"},
          {"risk_cap", 40.},
          {"slope_cap_deg", 35.},
          {"atlas_sampling", true},
          {"thresholds_immutable_during_solve", true},
          {"domain", "full_safe_cap40_no_corridor"}}},
        {"requested_rp_ompl", registered},
        {"effective_rp_ompl",
         {{"planner", options.planner},
          {"refine", options.refine},
          {"window_samples", options.window_samples},
          {"stop_relative_eps", options.stop_relative_eps},
          {"unit_samples", RP_OMPL_UNIT},
          {"unit", rrt                            ? "100_iterations"
                   : options.planner == "aitstar" ? "batch_of_100_valid_samples"
                                                  : "batch_of_100_requested_samples"},
          {"stop_rule",
           "published_J_not_lower_by_eps_over_window_samples_of_searched_units_or_lower_bound"},
          {"refine_rule",
           options.refine
               ? "first_incumbent_or_raw_cost_lower_by_eps_than_last_refined_or_window_about_to_close"
               : "none"},
          {"slope_shortcut",
           "exact_swept_slope_skipped_only_where_gradient_envelope_is_below_the_cap"},
          {"refinement",
           {{"shortcut_window", 8},
            {"round_turns", refinement.round_turns},
            {"max_edge_m", refinement.max_edge_m},
            {"step_m", refinement.step_m},
            {"min_step_m", refinement.min_step_m},
            {"turn_limit_deg", 30.},
            {"min_chord_m", refinement.min_chord_m},
            {"round_cost_ratio", refinement.round_cost_ratio},
            {"max_sweeps", refinement.max_sweeps},
            {"max_edge_evaluations", refinement.max_edge_evaluations}}},
          {"publication", "within_budget_if_J_improves_by_1e-6"},
          {"sem_reference_used", false}}},
        {"effective_policy",
         {{"planner_class", ompl.planner_class},
          {"motion_objective", "surface_length_sem_exposure"},
          {"risk_potential", false},
          {"lower_bounds", "straight_line_distance_3d"},
          {"informed_cost_bound", "objective_value_J"},
          {"informed_sampling", "terrain_informed_sampler_3d_rejection_over_ellipse_or_safe_atlas"},
          {"safety_atlas_sampling", true},
          {"edge_validity", "check_motion_full_safety_policy"},
          {"nearest_neighbor_metric", "euclidean_xy"},
          {"simplification", false},
          {"declared_refinement", options.refine}}},
        {"planner_params", params},
        {"planner_status", run.status},
        {"execution_status", "COMPLETED"},
        {"termination_reason", run.termination},
        {"time_budget_s", options.budget_s},
        {"actual_solve_wall_s", run.actual_wall_s},
        {"overshoot_s", std::max(0., run.actual_wall_s - options.budget_s)},
        {"solve_started_utc", beganUtc},
        {"preprocessing_s", preprocessing},
        {"load_preprocess_s", preprocessing},
        {"setup_s", run.setup_s},
        {"timing_origin", "before_safety_policy_and_planner_creation"},
        {"iterations", run.iterations},
        {"batches", run.batches},
        {"searched_samples",
         ompl.units.empty() ? bj::value(0) : bj::value(ompl.units.back().searched)},
        {"raw_incumbent_count", run.raw_incumbents},
        {"improvement_count", run.publications.size()},
        {"late_incumbent_count", ompl.late_incumbents},
        {"refinement_count", run.refinements},
        {"refine_s", run.refine_s},
        {"lower_bound_J", number(run.lower_bound)},
        {"counters", solveCounters},
        {"rp_counters",
         {{"fast_integral_calls", run.rp.fast_integral_calls},
          {"potential_evaluations", run.rp.potential_evaluations},
          {"heuristic_violations", run.rp.heuristic_violations},
          {"cost_mismatches", ompl.cost_mismatches},
          {"refine_edge_evaluations", run.rp.refine_edge_evaluations},
          {"refine_validity_checks", run.rp.refine_validity_checks}}},
        {"ompl_timing",
         {{"policy_s", ompl.policy_s},
          {"problem_s", ompl.problem_s},
          {"envelope_s", ompl.envelope_s},
          {"planner_s", ompl.planner_s},
          {"refine_s", run.refine_s},
          {"setup_s", run.setup_s}}},
        {"ompl_counters",
         {{"sampler_calls", ompl.draws.calls},
          {"samples_drawn", ompl.draws.drawn},
          {"sampler_failures", ompl.draws.failed},
          {"valid_samples", rrt ? bj::value(nullptr) : bj::value(ompl.draws.valid)},
          {"motion_checks", run.counters.safety_motion_checks},
          {"state_checks", run.counters.safety_state_checks},
          {"slope_certified", ompl.slope.slope_certified},
          {"slope_exact", ompl.slope.slope_exact},
          {"refine_deferred", ompl.slope.refine_deferred}}},
        {"unit_log", units},
        {"path_available", !run.publications.empty()},
        {"first_solution_time_s", nullptr},
        {"first_safe_solution_time_s", nullptr}};

    for (const char *key : {"objective_value", "cost_terrain_m", "best_cost_terrain_m",
                            "length_xy_m", "sem_exposure_risk_m", "sem_exposure_normalized_m"})
        result[key] = nullptr;

    std::ofstream progress(output / "progress.jsonl");
    double previous = std::numeric_limits<double>::infinity(), worst = 0.;
    for (const auto &publication : run.publications) {
        const std::string id = "snapshot_" + std::to_string(publication.id);
        savePath(output / "snapshots" / id, publication.path, map);
        auto metrics = canonical(publication.path);
        const double value = bj::value_to<double>(metrics.at("objective_value")),
                     search = publication.cost.objective;
        const double error = std::abs(value - search) / std::max(1., std::abs(value));
        worst = std::max(worst, error);

        if (error > 1e-8)
            throw std::runtime_error("search-time integral differs from the canonical exposure");
        if (value > previous + 1e-9)
            throw std::runtime_error("published objective increased");

        previous = value;
        bj::object event{{"event_type", "improvement"},
                         {"snapshot_id", id},
                         {"elapsed_s", publication.elapsed_s},
                         {"feasible", true},
                         {"event_origin", publication.origin},
                         {"planner_cost", number(publication.bitstar_cost)},
                         {"unit", publication.batch},
                         {"search_objective_value", number(search)},
                         {"sharp_turn_count", publication.cost.sharp_turns},
                         {"vertex_count", publication.path.size()}};
        addMetrics(event, metrics);
        progress << bj::serialize(event) << '\n';

        if (&publication == &run.publications.back()) {
            savePath(output, publication.path, map);
            addMetrics(result, metrics);
            result["final_sharp_turn_count"] = publication.cost.sharp_turns;
        }
    }

    if (!progress)
        throw std::runtime_error("cannot write rp_ompl progress");

    if (!run.publications.empty()) {
        result["first_solution_time_s"] = run.publications.front().elapsed_s;
        result["first_safe_solution_time_s"] = run.publications.front().elapsed_s;
    }

    result["fast_integral_max_rel_error"] = worst;
    result["serialize_s"] = seconds(serializationStart);
    saveJson(output / "worker.json", result);
    if (cloudHandshake)
        savePhase(output, "FINISHED");

    return 0;
}
