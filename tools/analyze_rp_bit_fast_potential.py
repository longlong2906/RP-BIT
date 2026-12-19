"""Verdict of the phase that turns the risk potential off on RP-BIT* and on RP-BIT* base.

Registered reading: four paired contrasts, A (with) minus B (without), over the slots of the
phase, with the map -> seed bootstrap of tools/analyze_rp_bit.py (replicates and seed of the config,
one-sided 95% bounds):
  K_acc  = rpbit_fast_l33_w4000_noseed - rpbit_fast_l33_w4000_nopot
           the potential with C1-C3 on (no seed in either arm);
  K_full = rpbit_fast_l33_w4000 - rpbit_fast_l33_w4000_nopot
           the full method against it without the potential,
           hence without the seed (the two are confounded);
  K_base = rpbit_base_l33_m20 - rpbit_base_l33_m20_nopotential
           the potential on the base configuration;
  R_base = rpbit_base_l33_m20 - rpbit_base_l33_m20_norefine
           RP-Refine on the base configuration.

  dPSR = PSR(A) - PSR(B) over every slot;
  d30, d33 = (sum J(A) - sum J(B)) / sum J(B) with J30 and with J33, and dT = mean solve time of A
             minus that of B, all three over the slots where both final paths are safe.
  K: H (the potential helps): lower95(dPSR) >= -1 pp, upper95(d30) <= +0.1%, upper95(d33) <= +0.1%,
     upper95(dT) < 0;
     N (not needed):         upper95(dPSR) <= +1 pp, lower95(d30) >= -0.1%, lower95(d33) >= -0.1%,
                             lower95(dT) > 0;
     U otherwise, also without a pair of safe runs.  H is read before N.
  R_base: RP-Refine lowers J when upper95(d30) < 0 and upper95(d33) < 0;
  its time and sharp turns are descriptive.
Wording limits, registered: the stop window counts requested samples, so every time ratio is given
with the real samples of each arm (what the sampler returned). "Reaches the same quality sooner",
and any N, are stated only where the equal-time check agrees: at every T of EQUAL_TIME_S, on the
slots where both arms have a safe path by T, the pooled d30(T) and d33(T) are not worse than 0.1%
for the arm in question, and that arm has a safe path by T in at least as many slots as the other.
The bounds are not adjusted for multiple comparisons. A run at the cap keeps its time: time
differences and ratios of arms with such runs are lower bounds.
Criterion 1 (without it, no claim): every planned trial has a verdict, no correctness error, every
process completed, the three RP-BIT* arms strictly validated. The gates are judged by the
controller. Everything else is descriptive.
Reads the verdicts of one phase and the report.json that tools/analyze_rp_bit.py wrote for it;
never runs a planner.

  python -B tools/analyze_rp_bit_fast_potential.py --input PHASE_DIR --report REPORT_DIR --output OUT_DIR
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from analyze_rp_bit import bootstrap, load
from analyze_rp_bit_fast import before_solve, solve, spread, whole
from analyze_rp_bit_lattice import J30_MARGIN, PSR_MARGIN, bounds
from analyze_rp_bit_ompl import contrast, final_j33, hardware
from rp_bit_protocol import FAST, NATIVE
from trial_execution import atomic_json as dump, read

ARMS = dict(
    full="rpbit_fast_l33_w4000",
    noseed="rpbit_fast_l33_w4000_noseed",
    nopot="rpbit_fast_l33_w4000_nopot",
    base="rpbit_base_l33_m20",
    base_nopot="rpbit_base_l33_m20_nopotential",
    base_norefine="rpbit_base_l33_m20_norefine",
)

CONTRASTS = (
    ("K_acc", "noseed", "nopot"),
    ("K_full", "full", "nopot"),
    ("K_base", "base", "base_nopot"),
    ("R_base", "base", "base_norefine"),
)
JUDGED = ("K_acc", "K_full", "K_base")
STRICT = ("full", "noseed", "nopot")
EQUAL_TIME_S = (0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
LABELS = dict(
    H="potential có ích: dừng sớm hơn, chất lượng không kém",
    N="không cần potential: không có nó dừng sớm hơn, " "chất lượng không kém",
    U="đánh đổi hoặc chưa rõ",
)


def roles(methods, primary):
    """Exactly the registered design: three RP-BIT* arms that
    differ only in the seed and the potential, three base arms."""

    spec = {role: methods.get(name, {}) for role, name in ARMS.items()}
    rest = lambda role: {k: v for k, v in spec[role].items() if k not in ("seed", "potential")}
    pick = lambda roles_, key, default=None: [spec[r].get(key, default) for r in roles_]
    base = ("base", "base_nopot", "base_norefine")
    if (
        primary != ARMS["full"]
        or set(methods) != {NATIVE, *ARMS.values()}
        or any(spec[r].get("kind") != FAST for r in STRICT)
        or any(spec[r].get("kind") != "rp_bit" for r in base)
        or not rest("full") == rest("noseed") == rest("nopot")
        or pick(STRICT, "seed") != [True, False, False]
        or pick(STRICT, "potential", True) != [True, True, False]
        or pick(base, "potential", True) != [True, False, True]
        or pick(base, "refine") != [True, True, False]
        or len(set(pick(base, "stop_batches"))) != 1
    ):
        raise ValueError(
            "the phase needs exactly SEM-RRT*, the RP-BIT* primary, its no-seed arm and its no-seed no-potential "
            "arm, and the base arm with and without the potential and without RP-Refine"
        )
    return dict(ARMS)


def j33_bounds(rows, a, b, slots, analysis):
    """Bootstrap bounds of d33, on the pairs and with the
    resamples of the d30 bounds (same seed, same pair order)."""
    both = [s for s in slots if rows[a, *s]["success"] and rows[b, *s]["success"]]
    side = lambda verdict: dict(j=final_j33(verdict))
    sums, _ = bootstrap(
        [dict(map_id=s[0], sides=(side(rows[a, *s]), side(rows[b, *s]))) for s in both],
        ["j"],
        analysis["bootstrap_replicates"],
        analysis["bootstrap_seed"],
    )

    return bounds((sums[0, :, 0] - sums[1, :, 0]) / sums[1, :, 0])


def checkpoint_j(verdict, key):
    """J30 and J33 of the path a run had published by a checkpoint, or None without a safe one."""
    point = (verdict.get("checkpoints") or {}).get(key)
    if not (point and point.get("safe")):
        return None
    return point["j_sem"], point["cost_terrain_m"] + 33.0 * point["exposure"] / 40.0


def equal_time(rows, a, b, slots):
    """Pooled d30(T), d33(T) of A against B at each T, and whether
    the table agrees with A or with B (see the module doc)."""

    table = []
    for t in EQUAL_TIME_S:
        key = format(t, "g")
        at = {(name, s): checkpoint_j(rows[name, *s], key) for name in (a, b) for s in slots}
        both = [s for s in slots if at[a, s] and at[b, s]]
        row = dict(
            t_s=t,
            paths_a=sum(bool(at[a, s]) for s in slots),
            paths_b=sum(bool(at[b, s]) for s in slots),
            pairs=len(both),
        )

        for index, label in ((0, "d30"), (1, "d33")):
            if both:
                total = math.fsum(at[b, s][index] for s in both)
                row[label] = math.fsum(at[a, s][index] for s in both) / total - 1.0

        table.append(row)

    agrees = lambda sign, mine, theirs: all(
        r[mine] >= r[theirs]
        and (not r["pairs"] or (sign * r["d30"] <= J30_MARGIN and sign * r["d33"] <= J30_MARGIN))
        for r in table
    )

    return dict(
        table=table,
        agrees_with_a=agrees(1, "paths_a", "paths_b"),
        agrees_with_b=agrees(-1, "paths_b", "paths_a"),
    )


def outcome(row):
    """H / N / U: the W / L reading of S6 on dPSR, d30 and dT, with the same bound on d33."""
    if "j33_relative_bounds" not in row:
        return "U"

    first, j = row["s6_outcome"], row["j33_relative_bounds"]
    if first == "W" and j["upper95_one_sided"] <= J30_MARGIN:
        return "H"
    if first == "L" and j["lower95_one_sided"] >= -J30_MARGIN:
        return "N"
    return "U"


def judged(rows, a, b, slots, analysis):
    """One contrast: S6's numbers (A in the place of RP-BIT*, B
    of the baseline), the d33 bounds and the equal-time check."""
    row = contrast(rows, a, b, slots, analysis)
    row["s6_outcome"] = row.pop("outcome")
    if "j30_relative" in row:
        row["j33_relative_bounds"] = j33_bounds(rows, a, b, slots, analysis)
    row["equal_time"] = equal_time(rows, a, b, slots)

    return row


def wording(name, row):
    """What the paper may say about one contrast under the registered wording limits."""
    if name == "R_base":
        return "refine_lowers_j" if row.get("refine_lowers_j") else "refine_does_not_lower_j"
    if row["outcome"] == "H":
        return (
            "stops_sooner_and_same_quality_sooner"
            if row["equal_time"]["agrees_with_a"]
            else "stops_sooner_only"
        )
    if row["outcome"] == "N":
        return (
            "n_stated"
            if row["equal_time"]["agrees_with_b"]
            else "n_not_stated_equal_time_disagrees"
        )
    return "none"


def claim(decision):
    """The registered table of allowed sentences, read from the judged contrasts."""
    stated = {name: decision[name]["outcome"] for name in JUDGED}
    if any(row["wording"] == "n_stated" for name, row in decision.items() if name in JUDGED):
        main = "potential_not_needed_in_a_configuration"
    elif stated["K_acc"] == stated["K_full"] == "H":
        main = "potential_shortens_stop_time"
    elif "H" in (stated["K_acc"], stated["K_full"]):
        main = "individual_h_only"
    else:
        main = "no_potential_claim"

    return dict(main=main, base_replicated=stated["K_base"] == "H")


def effort(trials, rows, name, slots):
    """Per run: samples the sampler returned (the window counts
    requested ones), edges costed, motion checks, problem setup."""

    out = {}
    for s in slots:
        path = trials / rows[name, *s]["trial_id"] / "worker.json"
        if not path.is_file():
            continue

        worker = read(path)
        rp, counters = worker.get("rp_counters") or {}, worker.get("counters") or {}
        on = (worker.get("effective_rp_bit_fast") or worker.get("effective_rp_bit") or {}).get(
            "potential", True
        )
        real = (
            rp.get("sampler_cell_draws", 0) - rp.get("sampler_rejected", 0)
            if on
            else counters.get("samples_returned_before_validity")
        )

        for key, value in (
            ("real_samples", real),
            ("edges_costed", rp.get("fast_integral_calls")),
            ("motion_checks", counters.get("safety_motion_checks")),
            ("problem_s", (worker.get("fast_timing") or {}).get("problem_s")),
            ("batches", worker.get("batches")),
        ):
            if value is not None:
                out.setdefault(key, []).append(value)

    return {key: spread(values) for key, values in out.items()}


def build(phase, report):
    items, methods, analysis, sources = load([phase])
    key = lambda source: (
        source["config_sha256"],
        source["planned"],
        source["validated"],
        source["verdicts"],
    )

    if [key(s) for s in sources] != [key(s) for s in report["sources"]]:
        raise ValueError("report.json was not written for these verdicts")

    manifest = read(phase / "manifest.json")
    settings = manifest["config"]["phases"][manifest["phase"]]
    primary, budget = settings["primary_method"], settings["planning_budget_s"]
    arm = roles(methods, primary)
    slots, trials = sorted({name[1:] for name in items}), phase / "trials"
    family = {item["map_id"]: item["family"] for item in items.values()}
    verdicts = {
        name: [item["verdict"] for k, item in items.items() if k[0] == name] for name in methods
    }

    failed = sorted(
        item["trial_id"]
        for item in items.values()
        if item["verdict"] is not None
        and (
            item["verdict"].get("execution_status") != "COMPLETED"
            or item["verdict"].get("unavailable_reason")
        )
    )

    one = dict(
        complete=report["complete"],
        correctness_failures=report["correctness_failures"],
        execution_failures=failed,
        strictly_validated={
            arm[r]: all(
                v is not None and v.get("full_validation") is True for v in verdicts[arm[r]]
            )
            for r in STRICT
        },
    )

    one["pass"] = bool(
        one["complete"]
        and one["correctness_failures"] == 0
        and not failed
        and all(one["strictly_validated"].values())
    )

    out = dict(
        phase=str(phase),
        phase_name=manifest["phase"],
        primary=primary,
        arms=arm,
        equal_time_s=list(EQUAL_TIME_S),
        margins=dict(psr=PSR_MARGIN, j=J30_MARGIN),
        criteria={"1_integrity": one},
        methods={},
    )

    for name in methods:
        done = [v for v in verdicts[name] if v is not None]
        safe = [v for v in done if v["success"]]

        stops = {}
        for verdict in done:
            stops[verdict.get("termination_reason")] = (
                stops.get(verdict.get("termination_reason"), 0) + 1
            )

        out["methods"][name] = dict(
            kind=methods[name]["kind"],
            success=len(safe),
            slots=len(slots),
            success_by_family={
                f: sum(
                    bool(item["verdict"] and item["verdict"]["success"])
                    for k, item in items.items()
                    if k[0] == name and item["family"] == f
                )
                for f in dict.fromkeys(family.values())
            },
            terminations=stops,
            at_cap=sum(
                isinstance(v["solve_time_s"], (int, float)) and v["solve_time_s"] >= budget
                for v in done
            ),
            time=spread([solve(v) for v in safe]),
            before_solve=spread([before_solve(v) for v in safe]),
            time_with_before_solve=spread([whole(v) for v in safe]),
            j33=spread([final_j33(v) for v in safe]),
            sharp_turns=spread([v["final_sharp_turn_count"] for v in safe]),
        )

    out["hardware"] = hardware(phase, items)
    if any(v is None for values in verdicts.values() for v in values):
        return dict(out, decision=None, claim=None, reason="missing verdicts")

    rows = {k: dict(item["verdict"], trial_id=item["trial_id"]) for k, item in items.items()}
    if trials.is_dir():
        for name in arm.values():
            out["methods"][name]["effort"] = effort(trials, rows, name, slots)

    out["decision"] = {}
    for name, a, b in CONTRASTS:
        row = judged(rows, arm[a], arm[b], slots, analysis)
        if name == "R_base":
            row["refine_lowers_j"] = bool(
                "j30_relative" in row
                and row["j30_relative_bounds"]["upper95_one_sided"] < 0
                and row["j33_relative_bounds"]["upper95_one_sided"] < 0
            )
        else:
            row["outcome"] = outcome(row)

        row.update(a=arm[a], b=arm[b])
        row["wording"] = wording(name, row)
        out["decision"][name] = row

    out["claim"] = (
        claim(out["decision"])
        if one["pass"]
        else dict(main="no_claim_integrity_failed", base_replicated=False)
    )

    # Descriptive: does the potential save more time with or
    # without C1-C4 (ratio of the geometric-mean time ratios)?
    ratio = lambda name: out["decision"][name].get("baseline_over_rp", {}).get("geometric_mean")
    if ratio("K_acc") and ratio("K_base"):
        out["interaction"] = dict(
            acc=ratio("K_acc"), base=ratio("K_base"), base_over_acc=ratio("K_base") / ratio("K_acc")
        )

    described = contrast(rows, arm["full"], NATIVE, slots, analysis)
    del described["outcome"]  # not judged here
    out["described"] = {NATIVE: described}
    return out


def markdown(out):
    pct = lambda x: f"{100 * x:+.3f}%"
    pp = lambda x: f"{100 * x:+.2f}"
    span = lambda b, show: f"[{show(b['lower95_one_sided'])}, {show(b['upper95_one_sided'])}]"
    one = out["criteria"]["1_integrity"]

    lines = [
        f"# Tắt risk potential trên RP-BIT* và trên cấu hình nền — `{out['phase_name']}`",
        "",
        "Mỗi so sánh là A (có) trừ B (không). Cận một phía 95%, bootstrap bản đồ → seed, không hiệu chỉnh cho nhiều so sánh.",
        "",
        "- **H:** cận dưới ΔPSR ≥ −1 điểm %, cận trên d₃₀ và d₃₃ ≤ +0,1%, cận trên ΔT < 0.",
        "- **N:** cận trên ΔPSR ≤ +1 điểm %, cận dưới d₃₀ và d₃₃ ≥ −0,1%, cận dưới ΔT > 0.",
        "- **U:** còn lại. Xét H trước N. R_base: RP-Refine hạ J khi cận trên d₃₀ và d₃₃ < 0.",
        "",
        "Thời gian là thời gian solve đo được; lượt chạm trần giữ thời gian đó, nên hiệu và tỉ số của nhánh có lượt chạm "
        'trần là cận dưới. Cửa sổ dừng đếm số mẫu được yêu cầu; cột "mẫu thật" là số mẫu bộ lấy mẫu trả về.',
        "",
        f"**Tiêu chí 1 (toàn vẹn):** đủ verdict {one['complete']}, lỗi correctness {one['correctness_failures']}, "
        f"lượt không hoàn tất {len(one['execution_failures'])}, validate nghiêm ngặt {one['strictly_validated']} → "
        f"{'đạt' if one['pass'] else '**không đạt**'}.",
        "",
    ]

    if out.get("decision") is None:
        return "\n".join(lines + [f"Chưa chấm luật: {out['reason']}."]) + "\n"

    samples = lambda name: (
        (out["methods"][name].get("effort") or {}).get("real_samples") or {}
    ).get("mean")
    show = lambda x: "—" if x is None else f"{x:.4g}"
    lines += [
        "## Chấm theo luật đã đăng ký",
        "",
        "| So sánh | A / B | PSR A / B | ΔPSR (điểm %) | Cặp | d₃₀ | d₃₃ | Time A / B (s) | ΔT (s) | "
        "B / A: TB, trung vị, TB nhân | Mẫu thật A / B | Kết cục | Câu được phép |",
        "|---|---|---|---|---:|---|---|---|---|---|---|---|---|",
    ]

    for name, r in out["decision"].items():
        cells = [
            name,
            f"`{r['a']}` / `{r['b']}`",
            f"{r['rp_safe']}/{r['slots']} / {r['baseline_safe']}/{r['slots']}",
            f"{pp(r['psr_difference'])} {span(r['psr_difference_bounds'], pp)}",
            str(r["safe_pairs"]),
        ]

        if "j30_relative" in r:
            q = r["baseline_over_rp"]
            cells += [
                f"{pct(r['j30_relative'])} {span(r['j30_relative_bounds'], pct)}",
                f"{pct(r['j33_relative'])} {span(r['j33_relative_bounds'], pct)}",
                f"{r['rp_mean_s']:.3f} / {r['baseline_mean_s']:.3f}",
                f"{r['rp_minus_baseline_s']:+.3f} {span(r['rp_minus_baseline_bounds'], lambda x: f'{x:+.3f}')}",
                f"{q['ratio_of_means']:.2f}, {q['ratio_of_medians']:.2f}, {q['geometric_mean']:.2f}",
                f"{show(samples(r['a']))} / {show(samples(r['b']))}",
            ]
        else:
            cells += ["—"] * 6

        cells += [f"**{r.get('outcome', '—')}**", f"`{r['wording']}`"]
        lines.append("| " + " | ".join(cells) + " |")

    lines += [
        "",
        f"**Claim:** `{out['claim']['main']}`; cấu hình nền lặp lại kết cục H của bộ 16/11: "
        f"{'có' if out['claim']['base_replicated'] else 'không'}. "
        + "; ".join(f"{k}: {v}" for k, v in LABELS.items())
        + ".",
        "",
        "K_full gộp tác dụng của potential với tác dụng của nghiệm mồi (nhánh không potential cũng không có nghiệm mồi). "
        "K_base lặp lại kết cục của bộ 16/11, không lặp lại con số 2,9 lần của bộ đó.",
        "",
    ]

    if out.get("interaction"):
        i = out["interaction"]
        lines += [
            f"**Chỉ mô tả, tương tác:** tỉ số TB nhân B / A là {i['acc']:.2f} với C1–C3 và {i['base']:.2f} trên cấu hình "
            f"nền (nền / C1–C3 = {i['base_over_acc']:.2f}).",
            "",
        ]

    lines += [
        "## J ở cùng mốc thời gian (chỉ mô tả, dùng cho giới hạn câu chữ)",
        "",
        "d(T) = ΣJ(A lúc T) / ΣJ(B lúc T) − 1 trên các slot mà cả hai đã có đường an toàn lúc T; ngoặc: số slot có đường A / B.",
        "",
    ]

    for name, r in out["decision"].items():
        e = r["equal_time"]
        lines += [
            f"**{name}** (`{r['a']}` − `{r['b']}`): khớp với A {e['agrees_with_a']}, khớp với B {e['agrees_with_b']}.",
            "",
            "| T (s) | d₃₀ | d₃₃ | Cặp | Có đường A / B |",
            "|---:|---:|---:|---:|---|",
        ]

        for row in e["table"]:
            lines.append(
                f"| {row['t_s']:g} | "
                + (f"{pct(row['d30'])} | {pct(row['d33'])}" if row["pairs"] else "— | —")
                + f" | {row['pairs']} | {row['paths_a']} / {row['paths_b']} |"
            )

        lines.append("")

    lines += [
        "## Từng nhánh",
        "",
        "| Nhánh | PSR | Time TB / trung vị (s) | Trước solve TB (s) | J₃₃ TB | Góc gấp TB | Chạm trần | Mẫu thật TB | "
        "Cạnh tính chi phí TB | Dựng bài toán TB (s) | Lý do dừng |",
        "|---|---|---|---|---|---|---:|---|---|---|---|",
    ]

    for name, m in out["methods"].items():
        stops = ", ".join(f"{k} {v}" for k, v in m["terminations"].items())
        e = m.get("effort") or {}
        mean = lambda k: show((e.get(k) or {}).get("mean"))

        lines.append(
            f"| `{name}` | {m['success']}/{m['slots']} | "
            + (
                f"{m['time']['mean']:.3f} / {m['time']['median']:.3f} | {m['before_solve']['mean']:.3f} | "
                f"{m['j33']['mean']:.3f} | {m['sharp_turns']['mean']:.3f} | "
                if m["time"]
                else "— | — | — | — | "
            )
            + f"{m['at_cap']} | {mean('real_samples')} | {mean('edges_costed')} | {mean('problem_s')} | {stops} |"
        )

    d = out["described"][NATIVE]
    if "j30_relative" in d:
        q = d["baseline_over_rp"]
        lines += [
            "",
            f"**Chỉ mô tả, so với SEM-RRT\\*:** `{out['primary']}` − SEM-RRT*: ΔPSR {pp(d['psr_difference'])} điểm %, "
            f"d₃₀ {pct(d['j30_relative'])}, SEM / RP-BIT* (TB, trung vị, TB nhân) {q['ratio_of_means']:.2f}, "
            f"{q['ratio_of_medians']:.2f}, {q['geometric_mean']:.2f} trên {d['safe_pairs']} cặp.",
        ]

    names = list(out["methods"])
    lines += [
        "",
        "## Lượt an toàn theo họ bản đồ",
        "",
        "| Nhánh | " + " | ".join(out["methods"][names[0]]["success_by_family"]) + " |",
        "|---|" + "---:|" * len(out["methods"][names[0]]["success_by_family"]),
    ]
    lines += [
        f"| `{n}` | " + " | ".join(map(str, out["methods"][n]["success_by_family"].values())) + " |"
        for n in names
    ]

    if out["hardware"]:
        h = out["hardware"]
        lines += ["", "## CPU theo phiên", ""] + [
            f"- {s['utc']}: {s['cpu_model']}, {s['trials']} lượt" for s in h["sessions"]
        ]
        lines += [
            f"- Block bị tách qua nhiều phiên: {len(h['split_blocks'])}/{h['blocks']}"
            + (f" ({', '.join(h['split_blocks'])})" if h["split_blocks"] else "")
            + "."
        ]

    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--report",
        type=Path,
        required=True,
        help="directory (or report.json) of tools/analyze_rp_bit.py",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    report_path = args.report / "report.json" if args.report.is_dir() else args.report
    out = build(args.input, read(report_path))
    args.output.mkdir(parents=True, exist_ok=True)
    dump(args.output / "fast_potential.json", out)
    (args.output / "FAST_POTENTIAL.md").write_text(markdown(out), encoding="utf-8")
    print(
        f"integrity={out['criteria']['1_integrity']['pass']} claim={out['claim']['main']} "
        f"base_replicated={out['claim']['base_replicated']} -> {args.output}"
    )


if __name__ == "__main__":
    main()
