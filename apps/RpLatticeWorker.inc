// Lattice + rpRefine baseline worker (no BIT*). Included after
// RpRefineReplayWorker.inc and RpBitFastWorker.inc; every other worker is unchanged.
// Output follows the RP-BIT* SEM-exposure schema, so the independent validators apply.
#include "terrain25d/RpLattice.hpp"

int runRpLatticeWorker(const bj::object &request, const fs::path &output, bool cloudHandshake) {
    using replay_detail::member;
    const auto requireString = [&](const char *key, const char *expected) {
        if (!request.if_contains(key) || bj::value_to<std::string>(request.at(key)) != expected)
            throw std::runtime_error(std::string("rp_lattice requires ") + key + "=" + expected);
    };

    requireString("planner_id", "rp_lattice");
    requireString("objective_type", "surface_length_sem_exposure");
    for (const auto &entry : request)
        if (!member(std::string(entry.key()),
                    {"planner_id", "variant_id", "planner_seed", "objective_type", "sem_exposure",
                     "map_path", "start", "goal", "planning_budget_s", "collision_index",
                     "cloud_phase_handshake", "safe_length", "rp_lattice"}))
            throw std::runtime_error("rp_lattice: unexpected request field " +
                                     std::string(entry.key()));

    if (!bj::value_to<bool>(request.at("collision_index")))
        throw std::runtime_error("rp_lattice requires collision_index");

    const std::string variant = bj::value_to<std::string>(request.at("variant_id"));
    if (variant.empty())
        throw std::runtime_error("rp_lattice requires a variant_id");

    // The seed is recorded by the runner; the search uses no random numbers.
    (void)bj::value_to<unsigned>(request.at("planner_seed"));

    const auto exposure = parseSemExposure(request.at("sem_exposure").as_object());
    const auto &registered = request.at("rp_lattice").as_object();
    if (registered.size() != 1 || !registered.if_contains("variant"))
        throw std::runtime_error("rp_lattice: exactly {variant} required");

    const std::string kind = bj::value_to<std::string>(registered.at("variant"));
    if (kind != "c4" && kind != "safe")
        throw std::runtime_error("rp_lattice: variant must be c4 or safe");

    RpLatticeOptions options;
    options.lambda = exposure.lambda;
    options.safe_steps = kind == "safe";
    options.budget_s = bj::value_to<double>(request.at("planning_budget_s"));

    // Same safety contract as RpBitFastWorker.inc.
    const auto &safety = request.at("safe_length").as_object();
    for (const auto &entry : safety) {
        const auto key = entry.key();
        if (key != "field_path" && key != "risk_cap" && key != "slope_cap_deg" &&
            key != "atlas_sampling" && key != "policy_id" && key != "field_sha256" &&
            key != "cloud_sha256" && key != "builder_source_sha256")
            throw std::runtime_error("unknown rp_lattice safety field");
    }

    if (bj::value_to<std::string>(safety.at("policy_id")) != "safe_length_v1" ||
        bj::value_to<double>(safety.at("risk_cap")) != 40. ||
        bj::value_to<double>(safety.at("slope_cap_deg")) != 35. ||
        !bj::value_to<bool>(safety.at("atlas_sampling")))
        throw std::runtime_error("rp_lattice safety contract mismatch");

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
    const auto run = runRpLattice(map, field, start, goal, options);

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

    const RpRefineOptions &refinement = options.refinement;
    bj::object result{
        {"schema_version", 2},
        {"backend_id", "rp_lattice_v1"},
        {"planner_id", variant},
        {"backend_planner_id", "rp_lattice"},
        {"variant_id", variant},
        {"ompl_version", OMPL_VERSION},
        {"compiler", __VERSION__},
        {"state_dimension", 2},
        {"objective_type", "surface_length_sem_exposure"},
        {"requested_policy", "lattice_plus_rp_refine"},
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
        {"requested_rp_lattice", registered},
        {"effective_rp_lattice",
         {{"variant", kind},
          {"search", "astar_over_open_sem_cell_centres_guided_by_goal_potential_over_kappa"},
          {"step_check", options.safe_steps
                             ? "full_safety_policy_on_every_improving_step_and_endpoint_connector"
                             : "none"},
          {"slope_shortcut",
           options.safe_steps
               ? "exact_swept_slope_skipped_only_where_gradient_envelope_is_below_the_cap"
               : "none"},
          {"expansion_limit", run.expansion_limit},
          {"merge", "rp_refine_shortcut_only"},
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
          {"publication",
           "single_refined_path_if_every_edge_passes_the_safety_policy_within_budget"},
          {"sem_reference_used", false}}},
        {"effective_policy",
         {{"planner_class", options.safe_steps ? "rp_lattice_safe" : "rp_lattice_c4"},
          {"motion_objective", "surface_length_sem_exposure"},
          {"bitstar", false},
          {"random_numbers", false}}},
        {"planner_status", run.status},
        {"execution_status", "COMPLETED"},
        {"termination_reason", run.termination},
        {"time_budget_s", options.budget_s},
        {"actual_solve_wall_s", run.actual_wall_s},
        {"overshoot_s", std::max(0., run.actual_wall_s - options.budget_s)},
        {"solve_started_utc", beganUtc},
        {"preprocessing_s", preprocessing},
        {"load_preprocess_s", preprocessing},
        {"setup_s", run.policy_s + run.potential_s + run.envelope_s},
        {"timing_origin", "before_safety_policy_and_goal_potential_creation"},
        {"improvement_count", run.path.empty() ? 0 : 1},
        {"refinement_count", run.refinements},
        {"refine_s", run.refine_s},
        {"lattice_status", run.lattice_status},
        {"lattice_expansions", run.expansions},
        {"lattice_expansion_limit", run.expansion_limit},
        {"lattice_step_checks", run.step_checks},
        {"lattice_step_rejections", run.step_rejections},
        {"lattice_timing",
         {{"policy_s", run.policy_s},
          {"potential_s", run.potential_s},
          {"envelope_s", run.envelope_s},
          {"search_s", run.search_s},
          {"refine_s", run.refine_s}}},
        {"lattice_counters",
         {{"slope_certified", run.slope.slope_certified}, {"slope_exact", run.slope.slope_exact}}},
        {"rp_counters",
         {{"refine_edge_evaluations", run.rp.refine_edge_evaluations},
          {"refine_validity_checks", run.rp.refine_validity_checks}}},
        {"path_available", !run.path.empty()},
        {"first_solution_time_s", nullptr},
        {"first_safe_solution_time_s", nullptr}};

    for (const char *key : {"objective_value", "cost_terrain_m", "best_cost_terrain_m",
                            "length_xy_m", "sem_exposure_risk_m", "sem_exposure_normalized_m"})
        result[key] = nullptr;

    std::ofstream progress(output / "progress.jsonl");
    double worst = 0.;
    if (!run.path.empty()) {
        const std::string id = "snapshot_0";
        savePath(output / "snapshots" / id, run.path, map);
        auto metrics = canonical(run.path);
        const double value = bj::value_to<double>(metrics.at("objective_value")),
                     search = run.cost.objective;

        worst = std::abs(value - search) / std::max(1., std::abs(value));
        if (worst > 1e-8)
            throw std::runtime_error("search-time integral differs from the canonical exposure");

        bj::object event{{"event_type", "improvement"},
                         {"snapshot_id", id},
                         {"elapsed_s", run.elapsed_s},
                         {"feasible", true},
                         {"event_origin", "rp_lattice_refined"},
                         {"search_objective_value", number(search)},
                         {"sharp_turn_count", run.cost.sharp_turns},
                         {"vertex_count", run.path.size()}};
        addMetrics(event, metrics);
        progress << bj::serialize(event) << '\n';
        savePath(output, run.path, map);
        addMetrics(result, metrics);
        result["final_sharp_turn_count"] = run.cost.sharp_turns;
        result["first_solution_time_s"] = run.elapsed_s;
        result["first_safe_solution_time_s"] = run.elapsed_s;
    }

    if (!progress)
        throw std::runtime_error("cannot write rp_lattice progress");

    result["fast_integral_max_rel_error"] = worst;
    result["serialize_s"] = seconds(serializationStart);
    saveJson(output / "worker.json", result);
    if (cloudHandshake)
        savePhase(output, "FINISHED");

    return 0;
}
