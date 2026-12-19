"""Verdict of a phase that runs SEM-RRT*, RP-BIT* (the
primary arm) and the lattice + rpRefine baseline arms.

Registered reading: for each lattice arm L, paired over the slots of the phase, with the
map -> seed bootstrap of tools/analyze_rp_bit.py (replicates and seed of the config,
one-sided 95% bounds):
  dPSR = PSR(RP-BIT*) - PSR(L) over every slot;
  d    = (sum J30(RP-BIT*) - sum J30(L)) / sum J30(L)
         over the slots where both final paths are safe;
  A  (BIT* adds something): lower95(dPSR) > 0, or upper95(d) < -0.1%;
  B  (L is not worse):      upper95(dPSR) <= 1 percentage point, and lower95(d) >= -0.1%;
  C  otherwise.  A is read before B.
The paper framing follows the safe arm: A -> keep;
B and L faster (upper95 of mean T(L) - T(RP-BIT*) < 0) -> reframe;
B and not faster -> keep with the claim "same quality as a safety-checked lattice planner, faster";
C -> keep, inconclusive.
Criterion 1: every planned trial has a verdict, no correctness error,
RP-BIT* and every lattice arm strictly validated.
Also reported, not judged: the c4 arm against RP-BIT*'s own seed (same status, same path bytes), the
ten checks of plan 5.3 of every arm against SEM-RRT*,
solve time with and without the time before the solve clock.
Reads the verdicts of one phase and the report.json that tools/analyze_rp_bit.py wrote for it;
never runs a planner.

  python -B tools/analyze_rp_bit_lattice.py --input PHASE_DIR --report REPORT_DIR --output OUT_DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from analyze_rp_bit import bootstrap, load
from analyze_rp_bit_fast import CHECKS, before_solve, solve, speed, spread, whole, worker_detail
from rp_bit_protocol import FAST, LATTICE, NATIVE
from trial_execution import atomic_json as dump, read

J30_MARGIN, PSR_MARGIN = 1e-3, 0.01
SEED_STATUS = {
    "published": "published",
    "no_lattice_path": "no_lattice_path",
    "lattice_path_undefined": "lattice_path_undefined",
    "lattice_unsafe": "seed_unsafe",
}


def bounds(values):
    return dict(
        lower95_one_sided=float(np.quantile(values, 0.05)),
        upper95_one_sided=float(np.quantile(values, 0.95)),
    )


def against(rows, primary, arm, slots, replicates, seed):
    """The registered contrasts of RP-BIT* against one lattice arm."""
    out = dict(
        slots=len(slots),
        primary_safe=sum(rows[primary, *s]["success"] for s in slots),
        lattice_safe=sum(rows[arm, *s]["success"] for s in slots),
    )
    out["psr_difference"] = (out["primary_safe"] - out["lattice_safe"]) / len(slots)
    flag = lambda verdict: dict(ok=float(bool(verdict["success"])))
    sums, counts = bootstrap(
        [dict(map_id=s[0], sides=(flag(rows[primary, *s]), flag(rows[arm, *s]))) for s in slots],
        ["ok"],
        replicates,
        seed,
    )
    out["psr_difference_bootstrap"] = bounds((sums[0, :, 0] - sums[1, :, 0]) / counts)
    both = [s for s in slots if rows[primary, *s]["success"] and rows[arm, *s]["success"]]
    out["safe_pairs"] = len(both)

    if both:
        side = lambda verdict: dict(j=verdict["final_j_sem"], t=solve(verdict))
        sums, counts = bootstrap(
            [dict(map_id=s[0], sides=(side(rows[primary, *s]), side(rows[arm, *s]))) for s in both],
            ["j", "t"],
            replicates,
            seed,
        )
        mine, theirs = [rows[primary, *s] for s in both], [rows[arm, *s] for s in both]
        total = sum(v["final_j_sem"] for v in theirs)
        out["j30_relative"] = (sum(v["final_j_sem"] for v in mine) - total) / total
        out["j30_relative_bootstrap"] = bounds((sums[0, :, 0] - sums[1, :, 0]) / sums[1, :, 0])
        relative = [a["final_j_sem"] / b["final_j_sem"] - 1.0 for a, b in zip(mine, theirs)]
        out["j30_slots"] = dict(
            rp_lower_by_more_than_0p1pct=sum(x < -J30_MARGIN for x in relative),
            rp_higher_by_more_than_0p1pct=sum(x > J30_MARGIN for x in relative),
            best_for_rp=min(relative),
            worst_for_rp=max(relative),
        )
        out["time"] = dict(
            primary_mean_s=fmean(solve(v) for v in mine),
            lattice_mean_s=fmean(solve(v) for v in theirs),
            lattice_faster_pairs=sum(solve(b) < solve(a) for a, b in zip(mine, theirs)),
        )
        out["time"]["lattice_minus_primary_bootstrap"] = bounds(
            (sums[1, :, 1] - sums[0, :, 1]) / counts
        )

        psr, j = out["psr_difference_bootstrap"], out["j30_relative_bootstrap"]
        if psr["lower95_one_sided"] > 0 or j["upper95_one_sided"] < -J30_MARGIN:
            out["outcome"] = "A"
        elif psr["upper95_one_sided"] <= PSR_MARGIN and j["lower95_one_sided"] >= -J30_MARGIN:
            out["outcome"] = "B"
        else:
            out["outcome"] = "C"

        out["lattice_faster"] = (
            out["time"]["lattice_minus_primary_bootstrap"]["upper95_one_sided"] < 0
        )
    else:
        psr = out["psr_difference_bootstrap"]
        out["outcome"] = "A" if psr["lower95_one_sided"] > 0 else "C"
        out["lattice_faster"] = False

    return out


def framing(row):
    if row["outcome"] == "A":
        return "keep"
    if row["outcome"] == "B":
        return "reframe" if row["lattice_faster"] else "keep_with_same_quality_faster_claim"
    return "keep_inconclusive"


def lattice_detail(trials, rows, arm, slots, family):
    """Status by family, search size and time split of every run of a lattice arm."""
    status, by_family, timing, expansions, checks = {}, {}, {}, [], []
    for s in slots:
        worker = read(trials / rows[arm, *s]["trial_id"] / "worker.json")
        value = worker["lattice_status"]
        status[value] = status.get(value, 0) + 1
        by_family.setdefault(family[s[0]], {}).setdefault(value, 0)
        by_family[family[s[0]]][value] += 1
        expansions.append(worker["lattice_expansions"])
        checks.append(worker["lattice_step_checks"])
        for key, seconds in worker["lattice_timing"].items():
            timing.setdefault(key, []).append(seconds)

    return dict(
        status=status,
        status_by_family=by_family,
        expansions=spread(expansions),
        step_checks=spread(checks),
        timing_mean_s={key: fmean(values) for key, values in timing.items()},
    )


def seed_identity(trials, rows, primary, arm, slots):
    """c4 is RP-BIT*'s seed stage on its own: the same
    status and, where published, the same path bytes."""

    checked, differing = 0, []
    for s in slots:
        a, b = trials / rows[primary, *s]["trial_id"], trials / rows[arm, *s]["trial_id"]
        if not (a / "worker.json").is_file() or not (b / "worker.json").is_file():
            checked += 1
            differing.append(f"{s[0]}__s{s[1]} (no worker output)")
            continue

        mine, theirs = read(a / "worker.json"), read(b / "worker.json")

        # the seed of RP-BIT* has no time limit; nothing to compare
        if theirs["lattice_status"] == "time_budget":
            continue

        checked += 1
        same = SEED_STATUS.get(theirs["lattice_status"]) == mine["seed_status"]
        if same and theirs["lattice_status"] == "published":
            first = json.loads((a / "progress.jsonl").read_text(encoding="utf-8").splitlines()[0])
            same = (
                first["event_origin"] == "lattice_seed_refined"
                and (a / "snapshots" / first["snapshot_id"] / "path_xy.csv").read_bytes()
                == (b / "snapshots" / "snapshot_0" / "path_xy.csv").read_bytes()
            )

        if not same:
            differing.append(f"{s[0]}__s{s[1]}")

    return dict(checked=checked, identical=checked - len(differing), differing=differing)


def identity_check(phase):
    """seed_identity on every slot of a phase that keeps
    its trial directories (the Kaggle gate check)."""
    items, methods, _, _ = load([phase])
    manifest = read(phase / "manifest.json")
    primary = manifest["config"]["phases"][manifest["phase"]]["primary_method"]
    c4 = next(
        name
        for name, spec in methods.items()
        if spec["kind"] == LATTICE and spec["variant"] == "c4"
    )
    rows = {key: dict(trial_id=item["trial_id"]) for key, item in items.items()}

    return seed_identity(phase / "trials", rows, primary, c4, sorted({key[1:] for key in items}))


def build(phase, report):
    items, methods, analysis, sources = load([phase])
    mine = [(s["config_sha256"], s["planned"], s["validated"], s["verdicts"]) for s in sources]
    if mine != [
        (s["config_sha256"], s["planned"], s["validated"], s["verdicts"]) for s in report["sources"]
    ]:
        raise ValueError("report.json was not written for these verdicts")

    manifest = read(phase / "manifest.json")
    primary = manifest["config"]["phases"][manifest["phase"]]["primary_method"]
    arms = {methods[name]["variant"]: name for name in methods if methods[name]["kind"] == LATTICE}
    if (
        methods.get(primary, {}).get("kind") != FAST
        or set(arms) != {"c4", "safe"}
        or set(methods) != {NATIVE, primary, *arms.values()}
    ):
        raise ValueError(
            "the phase needs exactly SEM-RRT*, an rp_bit_fast primary arm and the c4 and safe lattice arms"
        )

    rows = (
        None
        if any(item["verdict"] is None for item in items.values())
        else {key: dict(item["verdict"], trial_id=item["trial_id"]) for key, item in items.items()}
    )
    slots = sorted({key[1:] for key in items})
    family = {item["map_id"]: item["family"] for item in items.values()}
    trials = phase / "trials"
    strict = {
        name: [item["verdict"] for key, item in items.items() if key[0] == name]
        for name in (primary, *arms.values())
    }

    first = dict(
        complete=report["complete"],
        correctness_failures=report["correctness_failures"],
        strictly_validated={
            name: all(v is not None and v.get("full_validation") is True for v in values)
            for name, values in strict.items()
        },
    )

    first["pass"] = (
        first["complete"]
        and first["correctness_failures"] == 0
        and all(first["strictly_validated"].values())
    )

    out = dict(
        phase=str(phase),
        phase_name=manifest["phase"],
        primary=primary,
        lattice_arms=arms,
        methods={},
        criteria={"1_correctness": first},
        decision={},
    )

    for name in methods:
        subset = [
            item["verdict"] for key, item in items.items() if key[0] == name and item["verdict"]
        ]
        safe = [v for v in subset if v["success"]]
        entry = out["methods"][name] = dict(
            kind=methods[name]["kind"], success=len(safe), slots=len(slots)
        )

        entry["success_by_family"] = {
            f: sum(
                bool(item["verdict"] and item["verdict"]["success"])
                for key, item in items.items()
                if key[0] == name and item["family"] == f
            )
            for f in dict.fromkeys(family.values())
        }

        entry["terminations"] = {}
        for verdict in subset:
            reason = verdict.get("termination_reason")
            entry["terminations"][reason] = entry["terminations"].get(reason, 0) + 1

        entry["time"] = spread([solve(v) for v in safe])
        entry["before_solve"] = spread([before_solve(v) for v in safe])
        entry["time_with_before_solve"] = spread([whole(v) for v in safe])

        if name != NATIVE:
            checks = next((c for c in report["criteria"] if c["method"] == name), None)
            entry["vs_sem_ten_checks"] = (
                None
                if checks is None
                else dict(
                    {key: checks[key] for key in CHECKS}, passed=sum(checks[key] for key in CHECKS)
                )
            )

        if rows is None or name == NATIVE:
            continue

        entry["speed_vs_sem"] = speed(rows, name, slots, family, solve)
        entry["speed_vs_sem"]["with_before_solve"] = speed(rows, name, slots, family, whole)
        if trials.is_dir():
            entry.update(
                worker_detail(trials, rows, name, slots, family)
                if name == primary
                else dict(lattice=lattice_detail(trials, rows, name, slots, family))
            )

    if rows is None:
        out["decision"] = dict(reason="missing verdicts")
        out["paper_framing"] = None
        return out

    for variant, arm in arms.items():
        row = out["decision"][arm] = against(
            rows, primary, arm, slots, analysis["bootstrap_replicates"], analysis["bootstrap_seed"]
        )
        row["variant"] = variant

    out["paper_framing"] = framing(out["decision"][arms["safe"]])
    out["c4_equals_rp_bit_seed"] = (
        seed_identity(trials, rows, primary, arms["c4"], slots) if trials.is_dir() else None
    )

    return out


def markdown(out):
    pct = lambda x: "—" if x is None else f"{100 * x:+.3f}%"
    pp = lambda x: f"{100 * x:+.2f} điểm %"
    one = out["criteria"]["1_correctness"]
    mark = lambda flag: "đạt" if flag else "**không đạt**"

    lines = [
        f"# Baseline lưới + rpRefine so với RP-BIT* — `{out['phase_name']}`",
        "",
        f"RP-BIT* là nhánh `{out['primary']}`. ΔPSR = PSR(RP-BIT*) − PSR(lưới); d = J₃₀ gộp (RP-BIT* − lưới) / lưới trên "
        "các cặp đều an toàn. Cận một phía 95%, bootstrap bản đồ → seed. A: cận dưới ΔPSR > 0 hoặc cận trên d < −0,1%; "
        "B: cận trên ΔPSR ≤ 1 điểm % và cận dưới d ≥ −0,1%; C: còn lại.",
        "",
        f"Tiêu chí 1 (đúng đắn): đủ verdict {one['complete']}, lỗi correctness {one['correctness_failures']}, validate "
        f"nghiêm ngặt {one['strictly_validated']} → {mark(one['pass'])}.",
        "",
    ]

    if out["decision"].get("reason"):
        return "\n".join(lines + [f"Chưa chấm luật: {out['decision']['reason']}."]) + "\n"

    lines += [
        "| Nhánh lưới | PSR RP-BIT* / lưới | ΔPSR [cận dưới, cận trên] | Cặp | d gộp [cận dưới, cận trên] | "
        "Time RP-BIT* / lưới (s) | T(lưới) − T(RP) cận trên | Kết cục |",
        "|---|---|---|---:|---|---|---|---|",
    ]

    for arm, row in out["decision"].items():
        p = row["psr_difference_bootstrap"]
        j = row.get("j30_relative_bootstrap")
        t = row.get("time")

        lines.append(
            f"| `{arm}` | {row['primary_safe']}/{row['slots']} / {row['lattice_safe']}/{row['slots']} | "
            f"{pp(row['psr_difference'])} [{pp(p['lower95_one_sided'])}, {pp(p['upper95_one_sided'])}] | {row['safe_pairs']} | "
            + (
                f"{pct(row['j30_relative'])} [{pct(j['lower95_one_sided'])}, {pct(j['upper95_one_sided'])}] | "
                f"{t['primary_mean_s']:.3f} / {t['lattice_mean_s']:.3f} | "
                f"{t['lattice_minus_primary_bootstrap']['upper95_one_sided']:+.3f} | "
                if j
                else "— | — | — | "
            )
            + f"**{row['outcome']}** |"
        )

    lines += [
        "",
        f"Hướng paper (theo nhánh `{out['lattice_arms']['safe']}`): **{out['paper_framing']}**.",
        "",
    ]

    identity = out.get("c4_equals_rp_bit_seed")
    if identity:
        lines += [
            f"`{out['lattice_arms']['c4']}` trùng nghiệm mồi của RP-BIT*: {identity['identical']}/{identity['checked']} slot"
            + (f"; khác: {', '.join(identity['differing'])}" if identity["differing"] else "")
            + ".",
            "",
        ]

    lines += [
        "## Từng nhánh",
        "",
        "| Nhánh | PSR | Solve TB (s) | Trước solve TB (s) | SEM / nhánh (solve) | Nhanh hơn SEM | 10 kiểm tra so với SEM |",
        "|---|---|---|---|---|---|---|",
    ]

    for name, m in out["methods"].items():
        s, ten = m.get("speed_vs_sem"), m.get("vs_sem_ten_checks")
        lines.append(
            f"| `{name}` | {m['success']}/{m['slots']} | {m['time']['mean']:.3f} | {m['before_solve']['mean']:.3f} | "
            + (
                f"{s['ratio_of_means']:.2f} | {s['faster_pairs']}/{s['pairs']} | "
                if s and s["pairs"]
                else "— | — | "
            )
            + (f"{ten['passed']}/10 |" if ten else "— |")
            if m["time"]
            else f"| `{name}` | {m['success']}/{m['slots']} | — | — | — | — | — |"
        )

    names = list(out["methods"])
    lines += [
        "",
        "## Lượt an toàn theo họ bản đồ",
        "",
        "| Họ | " + " | ".join(f"`{n}`" for n in names) + " |",
        "|---|" + "---:|" * len(names),
    ]

    for f in out["methods"][names[0]]["success_by_family"]:
        lines.append(
            f"| {f} | "
            + " | ".join(str(out["methods"][n]["success_by_family"][f]) for n in names)
            + " |"
        )

    lines += [
        "",
        "## Trạng thái lưới",
        "",
        "| Nhánh | Trạng thái | Mở rộng TB | Kiểm bước TB | Thời gian TB (s) |",
        "|---|---|---|---|---|",
    ]

    for name, m in out["methods"].items():
        d = m.get("lattice")
        if d:
            timing = ", ".join(f"{k} {v:.3f}" for k, v in d["timing_mean_s"].items())
            lines.append(
                f"| `{name}` | {d['status']} | {d['expansions']['mean']:.0f} | {d['step_checks']['mean']:.0f} | {timing} |"
            )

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
    dump(args.output / "lattice_verdict.json", out)
    (args.output / "LATTICE_VERDICT.md").write_text(markdown(out), encoding="utf-8")
    print(
        f"correctness={out['criteria']['1_correctness']['pass']} framing={out['paper_framing']} -> {args.output}"
    )


if __name__ == "__main__":
    main()
