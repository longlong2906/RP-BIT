"""RP-BIT* verdict of a phase that runs SEM-RRT* and PUTN arms
beside the primary RP-BIT* arm (heldout_fast_putn, 20 s cap).

Against SEM-RRT*: criteria 1, 2a and 3 with the thresholds, helpers and Markdown of
tools/analyze_rp_bit_fast_sem.py (frozen by two registrations, and it accepts only SEM-RRT*
beside RP-BIT*, hence this tool). Against each PUTN arm: the ten checks of plan 5.3 from
the registered contrasts of report.json, reported as counts with no pass/fail of their own
(user decision of 2026-11-23, as for RP-BIT* base in heldout_putn), with PUTN / RP-BIT*
solve time on the pairs where both are final-safe. Reads the verdicts of one phase and the
report.json that tools/analyze_rp_bit.py wrote for it; never runs or selects a planner.

  python -B tools/analyze_rp_bit_fast_putn.py --input PHASE_DIR --report REPORT_DIR --output OUT_DIR
"""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import fmean

from analyze_rp_bit import load
from analyze_rp_bit_fast import (
    CHECKS,
    FASTER_SHARE,
    SPEED_RATIO,
    before_solve,
    solve,
    speed,
    spread,
    whole,
    worker_detail,
)
from analyze_rp_bit_fast_sem import markdown as sem_markdown
from rp_bit_protocol import FAST, NATIVE, PUTN
from trial_execution import atomic_json as dump, read


def against(rows, method, baseline, slots):
    """Baseline solve time over the method's on the slots where both final paths are safe."""
    pairs = [s for s in slots if rows[method, *s]["success"] and rows[baseline, *s]["success"]]
    if not pairs:
        return dict(pairs=0)

    mine = [solve(rows[method, *s]) for s in pairs]
    theirs = [solve(rows[baseline, *s]) for s in pairs]
    return dict(
        pairs=len(pairs),
        baseline_mean_s=fmean(theirs),
        method_mean_s=fmean(mine),
        ratio_of_means=fmean(theirs) / fmean(mine),
        faster_pairs=sum(a < b for a, b in zip(mine, theirs)),
    )


def build(phase, report):
    items, methods, _, sources = load([phase])
    mine = [(s["config_sha256"], s["planned"], s["validated"], s["verdicts"]) for s in sources]
    if mine != [
        (s["config_sha256"], s["planned"], s["validated"], s["verdicts"]) for s in report["sources"]
    ]:
        raise ValueError("report.json was not written for these verdicts")

    manifest = read(phase / "manifest.json")
    primary = manifest["config"]["phases"][manifest["phase"]]["primary_method"]
    putn = [name for name, spec in methods.items() if spec["kind"] == PUTN]
    if (
        methods.get(primary, {}).get("kind") != FAST
        or not putn
        or set(methods) != {NATIVE, primary, *putn}
    ):
        raise ValueError(
            "the phase needs exactly SEM-RRT*, an rp_bit_fast primary arm and PUTN arms"
        )

    if any(item["verdict"] is None for item in items.values()):
        rows = None
    else:
        rows = {
            key: dict(item["verdict"], trial_id=item["trial_id"]) for key, item in items.items()
        }

    slots = sorted({key[1:] for key in items})
    family = {item["map_id"]: item["family"] for item in items.values()}
    out = dict(
        phase=str(phase),
        phase_name=manifest["phase"],
        primary=primary,
        methods={},
        not_judged={"2b_j30_vs_base": "RP-BIT* base is not run in this phase"},
    )

    # Criteria 1, 2a and 3 exactly as tools/analyze_rp_bit_fast_sem.py.
    strict = [item["verdict"] for key, item in items.items() if key[0] == primary]
    first = dict(
        complete=report["complete"],
        correctness_failures=report["correctness_failures"],
        primary_strictly_validated=all(
            v is not None and v.get("full_validation") is True for v in strict
        ),
        primary_safe=sum(bool(v and v["success"]) for v in strict),
        slots=len(slots),
    )

    first["pass"] = (
        first["complete"]
        and first["correctness_failures"] == 0
        and first["primary_strictly_validated"]
    )
    checks = next(c for c in report["criteria"] if c["method"] == primary)

    criteria = {
        "1_correctness": first,
        "2a_ten_checks_vs_sem": dict(
            {key: checks[key] for key in CHECKS},
            passed=sum(checks[key] for key in CHECKS),
            **{"pass": all(checks[key] for key in CHECKS)},
        ),
    }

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
        entry["before_solve"] = dict(
            total=spread([before_solve(v) for v in safe]),
            worker_load=spread([v.get("preprocessing_s") or 0.0 for v in safe]),
            field_build=spread([v.get("field_build_s") or 0.0 for v in safe]),
        )
        entry["time_with_before_solve"] = spread([whole(v) for v in safe])

        if rows is None or name == NATIVE:
            continue

        entry["speed_vs_sem"] = speed(rows, name, slots, family, solve)
        entry["speed_vs_sem"]["with_before_solve"] = speed(rows, name, slots, family, whole)
        if name == primary and (phase / "trials").is_dir():
            entry.update(worker_detail(phase / "trials", rows, name, slots, family))

    if rows is not None and out["methods"][primary]["speed_vs_sem"]["pairs"] == 0:
        criteria["3_speed_vs_sem"] = {
            "pass": False,
            "reason": "no slot where both end on a final safe path",
        }
    elif rows is not None:
        ratio = out["methods"][primary]["speed_vs_sem"]
        criteria["3_speed_vs_sem"] = dict(
            pairs=ratio["pairs"],
            sem_mean_s=ratio["sem_mean"],
            fast_mean_s=ratio["method_mean"],
            ratio_of_means=ratio["ratio_of_means"],
            faster_pairs=ratio["faster_pairs"],
            faster_share=ratio["faster_pairs"] / ratio["pairs"],
            ratio_min=SPEED_RATIO,
            share_min=FASTER_SHARE,
            **{
                "pass": ratio["ratio_of_means"] >= SPEED_RATIO
                and ratio["faster_pairs"] >= FASTER_SHARE * ratio["pairs"]
            },
        )
    else:
        criteria["3_speed_vs_sem"] = {"pass": False, "reason": "missing verdicts"}

    out["criteria"] = criteria
    out["all_pass"] = all(c["pass"] for c in criteria.values())

    # RP-BIT* minus each PUTN arm: reported, not judged as a whole.
    out["vs_putn"] = {}
    for name in putn:
        contrast = next(
            (
                c
                for c in report.get("contrasts", [])
                if (c["method"], c["baseline"]) == (primary, name)
            ),
            None,
        )

        if contrast is None:
            raise ValueError(f"report.json has no registered contrast {primary} - {name}")

        pooled = next(row for row in contrast["comparisons"] if row["scope"] == "all")
        ten = {key: contrast["criteria"][key] for key in CHECKS}
        row = out["vs_putn"][name] = dict(
            checks=ten, passed=sum(ten.values()), safe_pairs=pooled["safe_pairs"]
        )
        for key in ("apl", "pri"):
            m = pooled["metrics"][key]
            row[key + "_relative"] = m["relative_pooled"]
            row[key + "_relative_upper95"] = m.get("relative_bootstrap", {}).get(
                "upper95_one_sided"
            )

        for key in ("j_sem", "time"):
            m = pooled["metrics"][key]
            row[key + "_difference"] = m["mean_difference"]
            row[key + "_difference_upper95"] = m.get("difference_bootstrap", {}).get(
                "upper95_one_sided"
            )

        row["speed"] = against(rows, primary, name, slots) if rows is not None else None

    return out


def markdown(out):
    pct = lambda x: "—" if x is None else f"{100 * x:+.2f}%"
    num = lambda x, d=3: "—" if x is None else f"{x:+.{d}f}"
    lines = [
        sem_markdown(out).rstrip("\n"),
        "",
        f"## `{out['primary']}` so với PUTN",
        "",
        "Mười tiêu chí mục 5.3 (RP-BIT* − nhánh PUTN) chỉ báo số đạt, không có kết luận đạt/trượt chung. Chỉ so trên "
        "các cặp mà cả hai đều có đường cuối an toàn; trong ngoặc là cận trên một phía 95%.",
        "",
        "| Nhánh PUTN | PSR PUTN | Cặp | ΔAPL gộp | ΔPRI gộp | ΔJ₃₀ | ΔTime (s) | PUTN / RP-BIT* (solve) | Đạt | Trượt |",
        "|---|---:|---:|---|---|---|---|---:|---:|---|",
    ]

    for name, row in out["vs_putn"].items():
        m, s = out["methods"][name], row["speed"]
        ratio = (
            f"{s['ratio_of_means']:.2f} ({s['faster_pairs']}/{s['pairs']} nhanh hơn)"
            if s and s["pairs"]
            else "—"
        )
        failed = ", ".join(key for key, value in row["checks"].items() if not value) or "—"
        lines.append(
            f"| `{name}` | {m['success']}/{m['slots']} | {row['safe_pairs']} | {pct(row['apl_relative'])} "
            f"[{pct(row['apl_relative_upper95'])}] | {pct(row['pri_relative'])} [{pct(row['pri_relative_upper95'])}] | "
            f"{num(row['j_sem_difference'])} [{num(row['j_sem_difference_upper95'])}] | {num(row['time_difference'])} "
            f"[{num(row['time_difference_upper95'])}] | {ratio} | {row['passed']}/10 | {failed} |"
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

    lines += ["", "## Lý do dừng", "", "| Nhánh | Lý do (số lượt) |", "|---|---|"]
    for name, m in out["methods"].items():
        lines.append(
            f"| `{name}` | "
            + ", ".join(f"{k}: {v}" for k, v in sorted(m["terminations"].items(), key=str))
            + " |"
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
    dump(args.output / "fast_verdict.json", out)
    (args.output / "FAST_VERDICT.md").write_text(markdown(out), encoding="utf-8")
    print(f"all_pass={out['all_pass']} -> {args.output}")


if __name__ == "__main__":
    main()
