"""Verdict of a phase that runs RP-BIT* (the primary arm) beside the OMPL baselines on the
same J, raw and with rpRefine, SEM-RRT* with rpRefine, SEM-RRT* and the safe lattice arm.

Registered reading: RP-BIT* against each judged baseline L (the OMPL arms and SEM-RRT* +
rpRefine), paired over the slots of the phase, with the map -> seed bootstrap of
tools/analyze_rp_bit.py (replicates and seed of the config, one-sided 95% bounds):
  dPSR = PSR(RP-BIT*) - PSR(L) over every slot;
  d    = (sum J30(RP-BIT*) - sum J30(L)) / sum J30(L) and
  dT   = mean solve time of RP-BIT* minus that of L,
         both over the slots where both final paths are safe.
  W (RP-BIT* stops sooner, quality not worse): lower95(dPSR) >= -1 pp, upper95(d) <= +0.1%,
      upper95(dT) < 0;
  L (the baseline stops sooner, quality not worse): upper95(dPSR) <= +1 pp, lower95(d) >= -0.1%,
      lower95(dT) > 0;
  U otherwise, also without a pair of safe runs.  W is read before L.
Claims: all W -> "faster than every judged sampling-based baseline, quality not worse" (an
intersection-union test, so no correction); any L -> no general speed claim; otherwise only the
individual W results, each marked as unadjusted.
Times are what the runs measured: a run at the cap keeps its time and is not called converged.
Criterion 1 (without it, no claim): every planned trial has a verdict, no correctness error, every
process completed (no crash, watchdog stop or missing replay source), RP-BIT*, SEM-RRT* + rpRefine
and the lattice arm strictly validated.
The gates are judged by the controller. Everything else in the output is descriptive.
Reads the verdicts of one phase and the report.json that tools/analyze_rp_bit.py wrote for it;
never runs a planner.

  python -B tools/analyze_rp_bit_ompl.py --input PHASE_DIR --report REPORT_DIR --output OUT_DIR
"""

from __future__ import annotations

import argparse
from datetime import datetime
import math
from pathlib import Path
from statistics import fmean, median

from analyze_rp_bit import load
from analyze_rp_bit_fast import before_solve, j30_against, solve, spread, whole
from analyze_rp_bit_lattice import J30_MARGIN, PSR_MARGIN, against
from rp_bit_protocol import FAST, DERIVED, LATTICE, NATIVE, OMPL, OMPL_PLANNERS
from trial_execution import atomic_json as dump, read

LABELS = dict(
    W="RP-BIT* dừng sớm hơn, chất lượng không kém",
    L="baseline dừng sớm hơn, chất lượng không kém",
    U="đánh đổi hoặc chưa rõ",
)


def roles(methods, primary):
    """The arms by role; exactly the registered design is accepted."""
    raw = {
        spec["planner"]: name
        for name, spec in methods.items()
        if spec["kind"] == OMPL and not spec["refine"]
    }
    refined = {
        spec["planner"]: name
        for name, spec in methods.items()
        if spec["kind"] == OMPL and spec["refine"]
    }
    derived = [name for name, spec in methods.items() if spec["kind"] == DERIVED]
    lattice = [
        name
        for name, spec in methods.items()
        if spec["kind"] == LATTICE and spec["variant"] == "safe"
    ]

    known = {NATIVE, primary, *raw.values(), *refined.values(), *derived, *lattice}
    if (
        methods.get(primary, {}).get("kind") != FAST
        or set(raw) != set(OMPL_PLANNERS)
        or set(refined) != set(OMPL_PLANNERS)
        or len(derived) != 1
        or len(lattice) != 1
        or NATIVE not in methods
        or set(methods) != known
        or len(methods) != 4 + 2 * len(OMPL_PLANNERS)
    ):
        raise ValueError(
            "the phase needs exactly SEM-RRT*, an rp_bit_fast primary arm, the safe lattice arm, SEM-RRT* + rpRefine "
            "and every OMPL planner raw and refined"
        )

    judged = [*raw.values(), *refined.values(), derived[0]]
    return dict(
        raw=raw,
        refined=refined,
        derived=derived[0],
        lattice=lattice[0],
        judged=judged,
        strict=[primary, derived[0], lattice[0]],
    )


def outcome(row):
    """W / L / U from the contrast of analyze_rp_bit_lattice.against
    (its time difference is baseline - RP-BIT*)."""
    if "time" not in row:
        return "U"

    psr = row["psr_difference_bootstrap"]
    j = row["j30_relative_bootstrap"]
    t = row["time"]["lattice_minus_primary_bootstrap"]
    if (
        psr["lower95_one_sided"] >= -PSR_MARGIN
        and j["upper95_one_sided"] <= J30_MARGIN
        and t["lower95_one_sided"] > 0
    ):
        return "W"
    if (
        psr["upper95_one_sided"] <= PSR_MARGIN
        and j["lower95_one_sided"] >= -J30_MARGIN
        and t["upper95_one_sided"] < 0
    ):
        return "L"
    return "U"


def claim(outcomes):
    if not outcomes or any(value == "L" for value in outcomes.values()):
        return "no_general_speed_claim"

    return (
        "joint_claim" if all(value == "W" for value in outcomes.values()) else "individual_w_only"
    )


def contrast(rows, primary, arm, slots, analysis):
    """The registered numbers of RP-BIT* against one arm,
    under this tool's names, plus descriptive time ratios."""
    row = against(
        rows, primary, arm, slots, analysis["bootstrap_replicates"], analysis["bootstrap_seed"]
    )

    out = dict(
        slots=row["slots"],
        rp_safe=row["primary_safe"],
        baseline_safe=row["lattice_safe"],
        psr_difference=row["psr_difference"],
        psr_difference_bounds=row["psr_difference_bootstrap"],
        safe_pairs=row["safe_pairs"],
    )

    if "time" not in row:
        return dict(out, outcome=outcome(row))

    t = row["time"]["lattice_minus_primary_bootstrap"]
    both = [s for s in slots if rows[primary, *s]["success"] and rows[arm, *s]["success"]]
    ratios = [solve(rows[arm, *s]) / solve(rows[primary, *s]) for s in both]
    j33 = lambda name: math.fsum(final_j33(rows[name, *s]) for s in both)

    return dict(
        out,
        outcome=outcome(row),
        j30_relative=row["j30_relative"],
        j30_relative_bounds=row["j30_relative_bootstrap"],
        j30_slots=row["j30_slots"],
        j33_relative=j33(primary) / j33(arm) - 1.0,
        rp_mean_s=row["time"]["primary_mean_s"],
        baseline_mean_s=row["time"]["lattice_mean_s"],
        rp_minus_baseline_s=row["time"]["primary_mean_s"] - row["time"]["lattice_mean_s"],
        rp_minus_baseline_bounds=dict(
            lower95_one_sided=-t["upper95_one_sided"], upper95_one_sided=-t["lower95_one_sided"]
        ),
        rp_faster_pairs=len(both) - row["time"]["lattice_faster_pairs"],
        baseline_over_rp=dict(
            ratio_of_means=row["time"]["lattice_mean_s"] / row["time"]["primary_mean_s"],
            ratio_of_medians=median(solve(rows[arm, *s]) for s in both)
            / median(solve(rows[primary, *s]) for s in both),
            geometric_mean=math.exp(fmean(map(math.log, ratios))),
        ),
    )


def final_j33(verdict):
    """J at the planners' own lambda of 33, from the
    canonical length and exposure of the final path."""
    return verdict["final_cost_terrain_m"] + 33.0 * verdict["final_exposure"] / 40.0


def effort(trials, rows, name, slots):
    """What an OMPL arm did, from the worker record of each of its runs."""
    out = {}
    for s in slots:
        path = trials / rows[name, *s]["trial_id"] / "worker.json"
        if not path.is_file():
            continue

        worker = read(path)
        counters, timing = worker.get("ompl_counters") or {}, worker.get("ompl_timing") or {}
        for key, value in (
            ("searched_samples", worker.get("searched_samples")),
            ("samples_drawn", counters.get("samples_drawn")),
            ("sampler_failures", counters.get("sampler_failures")),
            ("motion_checks", counters.get("motion_checks")),
            ("refinements", worker.get("refinement_count")),
            ("refine_deferred", counters.get("refine_deferred")),
            ("refine_s", worker.get("refine_s")),
            ("late_incumbents", worker.get("late_incumbent_count")),
            ("overshoot_s", worker.get("overshoot_s")),
            ("problem_s", timing.get("problem_s")),
            ("setup_s", timing.get("setup_s")),
        ):
            if value is not None:
                out.setdefault(key, []).append(value)

    return {key: spread(values) for key, values in out.items()}


def hardware(phase, items):
    """CPU of each Kaggle session (campaign/setup/hardware_*.json)
    and the blocks whose trials span two of them."""
    records = sorted(
        (read(path) for path in (phase.resolve().parents[1] / "setup").glob("hardware_*.json")),
        key=lambda record: record["utc"],
    )

    if not records or not (phase / "trials").is_dir():
        return None

    parse = lambda text: datetime.fromisoformat(text.replace("Z", "+00:00"))
    starts, counts, blocks = [parse(record["utc"]) for record in records], [0] * len(records), {}
    for item in items.values():
        path = phase / "trials" / item["trial_id"] / "execution.json"
        started = read(path).get("started_utc") if path.is_file() else None
        if started is None:
            continue

        session = max((k for k, start in enumerate(starts) if start <= parse(started)), default=0)
        counts[session] += 1
        blocks.setdefault((item["map_id"], item["planner_seed"]), set()).add(session)

    return dict(
        sessions=[
            dict(utc=record["utc"], cpu_model=record.get("cpu_model"), trials=count)
            for record, count in zip(records, counts)
        ],
        blocks=len(blocks),
        split_blocks=[f"{m}__s{s}" for (m, s), seen in sorted(blocks.items()) if len(seen) > 1],
    )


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
    role = roles(methods, primary)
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
            name: all(v is not None and v.get("full_validation") is True for v in verdicts[name])
            for name in role["strict"]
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
        roles=role,
        margins=dict(psr=PSR_MARGIN, j30=J30_MARGIN),
        criteria={"1_integrity": one},
        methods={},
    )

    for name in methods:
        done = [v for v in verdicts[name] if v is not None]
        safe = [v for v in done if v["success"]]

        stops = {}
        for verdict in done:
            reason = verdict.get("termination_reason")
            stops[reason] = stops.get(reason, 0) + 1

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
        )

        if name == role["derived"]:
            # A refinement that ends after the cap is never
            # published, so the arm may end behind its own source.
            out["methods"][name]["runs_with_a_late_step"] = sum(
                (v.get("replay") or {}).get("late", 0) > 0 for v in done
            )

    out["hardware"] = hardware(phase, items)
    if any(v is None for values in verdicts.values() for v in values):
        return dict(out, decision=None, claim=None, reason="missing verdicts")

    rows = {k: dict(item["verdict"], trial_id=item["trial_id"]) for k, item in items.items()}
    if trials.is_dir():
        for name in (*role["raw"].values(), *role["refined"].values()):
            out["methods"][name]["effort"] = effort(trials, rows, name, slots)

    out["decision"] = {
        name: contrast(rows, primary, name, slots, analysis) for name in role["judged"]
    }
    out["claim"] = (
        claim({name: row["outcome"] for name, row in out["decision"].items()})
        if one["pass"]
        else "no_claim_integrity_failed"
    )
    described = {
        name: contrast(rows, primary, name, slots, analysis) for name in (NATIVE, role["lattice"])
    }
    for row in described.values():
        del row["outcome"]  # not judged here
    out["described"] = described
    pairs = [(role["raw"][p], role["refined"][p]) for p in OMPL_PLANNERS] + [
        (NATIVE, role["derived"])
    ]

    out["refine_effect"] = [
        dict(
            raw=a,
            refined=b,
            **j30_against(rows, b, a, slots),
            raw_safe=out["methods"][a]["success"],
            refined_safe=out["methods"][b]["success"],
            raw_mean_s=(out["methods"][a]["time"] or {}).get("mean"),
            refined_mean_s=(out["methods"][b]["time"] or {}).get("mean"),
        )
        for a, b in pairs
    ]

    return out


def markdown(out):
    pct = lambda x: f"{100 * x:+.3f}%"
    pp = lambda x: f"{100 * x:+.2f}"
    span = lambda b, show: f"[{show(b['lower95_one_sided'])}, {show(b['upper95_one_sided'])}]"
    one = out["criteria"]["1_integrity"]

    lines = [
        f"# RP-BIT* so với planner OMPL và SEM-RRT* + rpRefine — `{out['phase_name']}`",
        "",
        f"RP-BIT* là nhánh `{out['primary']}`. Mọi hiệu là RP-BIT* trừ baseline. Cận một phía 95%, bootstrap bản đồ → seed.",
        "",
        "- **W:** cận dưới ΔPSR ≥ −1 điểm %, cận trên d ≤ +0,1% và cận trên ΔT < 0.",
        "- **L:** cận trên ΔPSR ≤ +1 điểm %, cận dưới d ≥ −0,1% và cận dưới ΔT > 0.",
        "- **U:** còn lại. Xét W trước L.",
        "",
        "Thời gian là thời gian giải đo được. Lượt chạm trần giữ nguyên thời gian đó và không được gọi là hội tụ.",
        "",
        f"**Tiêu chí 1 (toàn vẹn):** đủ verdict {one['complete']}, lỗi correctness {one['correctness_failures']}, "
        f"lượt không hoàn tất {len(one['execution_failures'])}, validate nghiêm ngặt {one['strictly_validated']} → "
        f"{'đạt' if one['pass'] else '**không đạt**'}.",
        "",
    ]

    if out.get("decision") is None:
        return "\n".join(lines + [f"Chưa chấm luật: {out['reason']}."]) + "\n"

    def table(rows, judged):
        head = (
            "| Baseline | PSR RP / baseline | ΔPSR (điểm %) | Cặp | d (J₃₀) | J₃₃ | Time RP / baseline (s) | ΔT (s) | "
            "Baseline / RP: TB, trung vị, TB nhân | RP nhanh hơn |"
            + (" Kết cục |" if judged else "")
        )

        body = [head, "|---|---|---|---:|---|---|---|---|---|---|" + ("---|" if judged else "")]
        for name, r in rows.items():
            cells = [
                f"`{name}`",
                f"{r['rp_safe']}/{r['slots']} / {r['baseline_safe']}/{r['slots']}",
                f"{pp(r['psr_difference'])} {span(r['psr_difference_bounds'], pp)}",
                str(r["safe_pairs"]),
            ]

            if "j30_relative" in r:
                q = r["baseline_over_rp"]
                cells += [
                    f"{pct(r['j30_relative'])} {span(r['j30_relative_bounds'], pct)}",
                    pct(r["j33_relative"]),
                    f"{r['rp_mean_s']:.3f} / {r['baseline_mean_s']:.3f}",
                    f"{r['rp_minus_baseline_s']:+.3f} {span(r['rp_minus_baseline_bounds'], lambda x: f'{x:+.3f}')}",
                    f"{q['ratio_of_means']:.2f}, {q['ratio_of_medians']:.2f}, {q['geometric_mean']:.2f}",
                    f"{r['rp_faster_pairs']}/{r['safe_pairs']}",
                ]
            else:
                cells += ["—"] * 6

            body.append(
                "| " + " | ".join(cells + ([f"**{r['outcome']}**"] if judged else [])) + " |"
            )

        return body

    lines += [
        "## Chấm theo luật đã đăng ký",
        "",
        *table(out["decision"], True),
        "",
        f"**Claim được phép:** `{out['claim']}`. "
        + "; ".join(f"{k}: {v}" for k, v in LABELS.items())
        + ".",
        "",
        "Claim chung cần cả chín so sánh đạt W. Khi nêu riêng từng kết quả W, phải ghi rằng cận chưa hiệu chỉnh cho "
        "nhiều so sánh.",
        "",
        "## Chỉ mô tả: SEM-RRT* và lưới",
        "",
        *table(out["described"], False),
        "",
        "## Ảnh hưởng của rpRefine (có refine so với gốc)",
        "",
        "| Gốc | Có refine | Cặp | J₃₀ gộp | Tốt hơn / kém hơn quá 0,1% | Time gốc / refine (s) | PSR gốc / refine |",
        "|---|---|---:|---|---|---|---|",
    ]

    show = lambda x: "—" if x is None else f"{x:.3f}"
    for r in out["refine_effect"]:
        lines.append(
            f"| `{r['raw']}` | `{r['refined']}` | {r['pairs']} | "
            + (
                f"{pct(r['relative_pooled'])} | {r['better_by_more_than_0p1pct']} / {r['worse_by_more_than_0p1pct']} | "
                if r["pairs"]
                else "— | — | "
            )
            + f"{show(r['raw_mean_s'])} / {show(r['refined_mean_s'])} | {r['raw_safe']} / {r['refined_safe']} |"
        )

    lines += [
        "",
        "## Từng nhánh",
        "",
        "| Nhánh | PSR | Time TB / trung vị (s) | Trước solve TB (s) | J₃₃ TB | Chạm trần | Lý do dừng |",
        "|---|---|---|---|---|---:|---|",
    ]

    for name, m in out["methods"].items():
        stops = ", ".join(f"{k} {v}" for k, v in m["terminations"].items())
        lines.append(
            f"| `{name}` | {m['success']}/{m['slots']} | "
            + (
                f"{m['time']['mean']:.3f} / {m['time']['median']:.3f} | {m['before_solve']['mean']:.3f} | {m['j33']['mean']:.3f} | "
                if m["time"]
                else "— | — | — | "
            )
            + f"{m['at_cap']} | {stops} |"
        )

    derived = out["roles"]["derived"]
    lines += [
        "",
        f"Trước solve của `{derived}` gồm cả phần nạp dữ liệu của SEM-RRT* và của replay (nạp hai lần), nên không so trực tiếp "
        f"được. Số lượt có ít nhất một bước replay sau trần: {out['methods'][derived]['runs_with_a_late_step']}.",
        "",
        "## Lượt an toàn theo họ bản đồ",
        "",
    ]

    names = list(out["methods"])
    lines += [
        "| Nhánh | " + " | ".join(out["methods"][names[0]]["success_by_family"]) + " |",
        "|---|" + "---:|" * len(out["methods"][names[0]]["success_by_family"]),
    ]
    lines += [
        f"| `{n}` | " + " | ".join(map(str, out["methods"][n]["success_by_family"].values())) + " |"
        for n in names
    ]

    if any("effort" in m for m in out["methods"].values()):
        keys = (
            "searched_samples",
            "motion_checks",
            "refinements",
            "refine_s",
            "sampler_failures",
            "late_incumbents",
            "problem_s",
        )

        lines += [
            "",
            "## Khối lượng tìm kiếm của nhánh OMPL (trung bình mỗi lượt)",
            "",
            "| Nhánh | " + " | ".join(keys) + " |",
            "|---|" + "---:|" * len(keys),
        ]

        for name, m in out["methods"].items():
            if m.get("effort"):
                lines.append(
                    f"| `{name}` | "
                    + " | ".join(
                        f"{m['effort'][k]['mean']:.4g}" if k in m["effort"] else "—" for k in keys
                    )
                    + " |"
                )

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
    dump(args.output / "ompl_verdict.json", out)
    (args.output / "OMPL_VERDICT.md").write_text(markdown(out), encoding="utf-8")
    print(
        f"integrity={out['criteria']['1_integrity']['pass']} claim={out['claim']} -> {args.output}"
    )


if __name__ == "__main__":
    main()
