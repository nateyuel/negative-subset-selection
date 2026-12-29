"""Build the revision LaTeX tables from the logs and the C8 result."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import yaml

DATASETS = ("cifar10", "cifar100", "stl10")
DNAME = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "stl10": "STL-10"}
LABEL = {"bpso": "BPSO-CNPM", "greedy": "Initialization only (swarm off)", "dcl_selected": "DCL + our selection",
         "dcl": "DCL", "hcl": "HCL", "fnc": "FNC", "mochi": "MoCHi", "topk_w16": "Top-$K$ (weight 16)",
         "random_k": "Random-$K$ (weight 16)", "simclr": "SimCLR (510 negatives)"}
ORDER = ["dcl_selected", "dcl", "bpso", "greedy", "mochi", "fnc", "simclr", "random_k", "hcl", "topk_w16"]


def final(path: Path, epochs: int | None = None) -> dict:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    last = rows[-1]
    if [r["epoch"] for r in rows] != list(range(1, last["total_epochs"] + 1)) or "linear_probe_top1" not in last:
        raise ValueError(f"{path}: incomplete run")
    if epochs is not None and last["total_epochs"] != epochs:
        raise ValueError(f"{path}: expected {epochs} epochs")
    return {"lp": last["linear_probe_top1"], "rows": rows}


def ms(x) -> str:
    return f"{np.mean(x):.2f} $\\pm$ {np.std(x, ddof=1):.2f}" if len(x) > 1 else f"{x[0]:.2f}"


def table(label, caption, colspec, header, body, note=None) -> str:
    out = ["\\begin{table}[t]", "\\centering", f"\\caption{{{caption}}}\\label{{{label}}}", "\\small",
           f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", header + " \\\\", "\\midrule", *[re.sub(r"(?<![\w$-])-(?=\d)", "$-$", r) + " \\\\" for r in body],
           "\\bottomrule", "\\end{tabular}"]
    if note:
        out.append(f"\\par\\smallskip\\footnotesize {note}")
    return "\n".join(out + ["\\end{table}", ""])


def main_results(c8, root):
    vals = {}
    for p in c8["provenance"]:
        vals.setdefault((p["dataset"], p["method"]), []).append(final(root / p["path"])["lp"])
    means = {m: [np.mean(vals[d, m]) for d in DATASETS] for m in ORDER}
    best = {d: max(ORDER, key=lambda m: np.mean(vals[d, m])) for d in DATASETS}
    body = []
    for m in ORDER:
        cells = [("\\textbf{" + ms(vals[d, m]) + "}") if best[d] == m else ms(vals[d, m]) for d in DATASETS]
        body.append(" & ".join([LABEL[m], *cells, f"{np.mean(means[m]):.2f}"]))
    csv_rows = [{"method": m, **{d: round(float(np.mean(vals[d, m])), 3) for d in DATASETS}} for m in ORDER]
    return table("tab:rev_main", "Linear-probe top-1 accuracy (\\%), mean $\\pm$ standard deviation over 5 seeds. "
                 "All methods use ResNet-18, batch 256 and the same training schedule. Best per dataset in bold.",
                 "lrrrr", "Method & CIFAR-10 & CIFAR-100 & STL-10 & Mean", body), vals, csv_rows


def paired(c8):
    names = {r["baseline"] for r in c8["per_dataset"]}
    order = [m for m in ORDER if m in names]
    get = {(r["dataset"], r["baseline"]): r for r in c8["per_dataset"]}
    ov = {o["baseline"]: o for o in c8["overall"]}
    body = []
    for d in (*DATASETS, "overall"):
        body.append(f"\\multicolumn{{4}}{{l}}{{\\textit{{{DNAME.get(d, 'Overall (mean of the three datasets)')}}}}}")
        for m in order:
            r = get[d, m] if d != "overall" else ov[m]
            lo, hi = r["ci95_percentile"]
            effect = f"{r['rank_biserial']:+.2f}" if d != "overall" else "--"
            body.append(f"\\quad {LABEL[m]} & {r['mean_difference']:+.2f} & [{lo:+.2f}, {hi:+.2f}] & {effect}")
    return table("tab:rev_paired", "BPSO-CNPM minus each method in linear-probe accuracy (points), paired by seed "
                 "(5 seeds per dataset), with 95\\% percentile-bootstrap intervals and the rank-biserial effect size "
                 "($+1$: BPSO-CNPM ahead in all five seeds). The overall rows average the three dataset differences and "
                 "resample seeds within each dataset.",
                 "lrcr", "Compared with & Difference & 95\\% interval & Effect", body,
                 "With five pairs, the exact two-sided signed-rank test cannot give $p<0.05$ "
                 "(smallest possible $p = 0.0625$), so we report intervals and effect sizes.")


def dcl_gain(vals, rng):
    body = []
    for d in DATASETS:
        x = np.array(vals[d, "dcl_selected"]) - np.array(vals[d, "dcl"])
        b = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
        body.append(f"{DNAME[d]} & {x.mean():+.2f} & [{np.quantile(b, .025):+.2f}, {np.quantile(b, .975):+.2f}] & "
                    f"{int((x > 0).sum())} of {len(x)}")
    return table("tab:rev_dcl_sel", "Effect of our negative selection on DCL: DCL trained on the 32 selected negatives "
                 "minus DCL on all 510 negatives (linear-probe points, paired by seed).",
                 "lrcc", "Dataset & Difference & 95\\% interval & Seeds ahead", body)


def collapse(c8, root):
    paths = {(p["dataset"], p["seed"]): root / p["path"] for p in c8["provenance"] if p["method"] == "topk_w16"}
    body = []
    for d in DATASETS:
        lps = [final(paths[d, s])["lp"] for s in range(5)]
        body.append(" & ".join([DNAME[d], *[f"{v:.2f}" for v in lps]]))
    return table("tab:rev_collapse", "Hardest-first selection (Top-$K$ with the same loss weight 16): final linear-probe "
                 "accuracy (\\%) for each seed. Seeds 2 and 4 collapse on CIFAR-10 and CIFAR-100 and do not recover.",
                 "lrrrrr", "Dataset & Seed 0 & Seed 1 & Seed 2 & Seed 3 & Seed 4", body)


E6 = [("Final setting, initialization only", None), ("Loss weight 1", "weight1"), ("Loss weight 4", "weight4"),
      ("Mask off", "mask_off"), ("No diversity term ($\\lambda_{\\mathrm{div}}=0$)", "ldiv0"),
      ("$K=8$, pool 128", "p128_k8"), ("$K=16$, pool 128", "p128_k16"), ("$K=64$, pool 128", "p128_k64"),
      ("$K=32$, pool 255", "p256_k32"), ("$K=128$, pool 255", "p256_k128")]


def ablation(root):
    body = []
    base = {s: final(root / f"logs/final/swarm_off/cifar100_bpso_cnpm_seed{s}.jsonl")["lp"] for s in range(3)}
    for name, tag in E6:
        if tag is None:
            seeds, lps = [0, 1, 2], [base[s] for s in range(3)]
        else:
            files = sorted((root / f"logs/e6/e6_cifar100_{tag}").glob("cifar100_bpso_cnpm_seed*.jsonl"))
            seeds = [int(f.stem.rsplit("seed", 1)[1]) for f in files]
            lps = [final(f, 100)["lp"] for f in files]
        diff = np.mean([lp - base[s] for lp, s in zip(lps, seeds)]) if tag else 0.0
        body.append(f"{name} & {len(seeds)} & {ms(lps)} & {'--' if tag is None else f'{diff:+.2f}'}")
    return table("tab:rev_ablation", "CIFAR-100 ablation. Each row changes one setting of the final method (initialization only, "
                 "pool 128, $K=32$, loss weight 16, mask on, $\\lambda_{\\mathrm{div}}=0.05$). The last column is the "
                 "mean paired difference to the final setting on the same seeds.",
                 "lcrr", "Setting & Seeds & Linear probe (\\%) & Difference", body,
                 "Pool 255 is the largest pool of distinct images at batch 256.")


LONG = (("simclr", "simclr_ep200", "simclr", "revision/simclr"), ("dcl", "dcl_ep200", "dcl", "revision/dcl"),
        ("bpso", "bpso_ep200", "bpso_cnpm", "final/bpso"))


def long_values(root):
    out = {}
    for m, tag, short, base in LONG:
        files = sorted((root / f"logs/revision/{tag}").glob(f"cifar100_{short}_seed*.jsonl"))
        for f in files:
            s = int(f.stem.rsplit("seed", 1)[1])
            p100 = root / f"logs/{base}/cifar100_{short}_seed{s}.jsonl"
            if not p100.exists():
                p100 = root / f"logs/revision/{m}/cifar100_{short}_seed{s}.jsonl"
            out[m, s] = (final(p100, 100)["lp"], final(f, 200)["lp"])
    return out


def long_runs(root):
    v = long_values(root)
    body = []
    for m, *_ in LONG:
        seeds = sorted(s for mm, s in v if mm == m)
        body.append(f"{LABEL[m]} & {len(seeds)} & {ms([v[m, s][0] for s in seeds])} & {ms([v[m, s][1] for s in seeds])}")
    return table("tab:rev_long", "CIFAR-100 with longer training: linear-probe accuracy (\\%) after 100 and 200 epochs "
                 "on the same seeds.", "lcrr", "Method & Seeds & 100 epochs & 200 epochs", body)


def cost(root):
    rows = list(csv.DictReader((root / "logs/revision/selector_cost/summary.csv").open()))
    get = {(r["dataset"], int(r["batch_size"]), int(r["num_negatives"]), r["method"],
            int(r["pool_size"]) if r["method"] in ("bpso", "greedy") else None): r for r in rows}
    cases = sorted({(int(r["batch_size"]), int(r["pool_size"]), int(r["num_negatives"]))
                    for r in rows if r["method"] == "bpso"})
    body = []
    for b, p, k in cases:
        g = lambda m, pool=p: get["cifar100", b, k, m, pool if m in ("bpso", "greedy") else None]
        body.append(f"{b} & {p} & {k} & {float(g('bpso')['ms_mean']):.1f} & {float(g('greedy')['ms_mean']):.1f} & "
                    f"{float(g('topk')['ms_mean']):.2f} & {float(g('random_k')['ms_mean']):.2f} & "
                    f"{float(g('bpso')['peak_gpu_mib']):.0f}")
    return table("tab:rev_cost", "Selector cost with the final score on a Tesla T4 (CIFAR-100 embeddings; STL-10 times "
                 "differ by a median of 1\\% and at most 8\\% for BPSO-CNPM and initialization only). Mean time per call over 30 timed calls after 10 warm-up calls, and peak allocated GPU "
                 "memory for BPSO-CNPM (MiB). Times are in milliseconds. Top-$K$ and Random-$K$ do not use a pool.",
                 "rrrrrrrr", "$B$ & $P$ & $K$ & BPSO & Init.\\ only & Top-$K$ & Random-$K$ & Memory", body,
                 "Distinct pools hold at most $B-1$ images, so pool 511 appears only at $B \\geq 512$.")


SNAPS = [("cifar100", 10), ("cifar100", 50), ("cifar100", 100), ("stl10", 10), ("stl10", 50)]


def screen_rows(root):
    out = []
    for d, ep in SNAPS:
        stem = root / f"logs/revision/c6/c6_{d}_simclr_seed0_ep{ep:03d}"
        man = json.loads(stem.with_suffix(".manifest.json").read_text())
        if man["status"] != "complete":
            raise ValueError(f"{stem}: screen not complete")
        rows = [json.loads(line) for line in stem.with_suffix(".jsonl").read_text().splitlines()]
        for s in man["screen"]:
            sub = [r for r in rows if r["K"] == s["K"]]
            out.append({"d": d, "ep": ep, "K": s["K"], "greedy": -np.mean([r["greedy_fitness"] for r in sub]),
                        "swarm": -np.mean([r["swarm_fitness"] for r in sub]), "gain": s["normalized_gain"],
                        "passes": s["passes_practical_screen"], "wins": sum(r["fitness_reduction"] > 1e-9 for r in sub),
                        "n": len(sub), "fnr_g": np.mean([r["greedy_fnr"] for r in sub]),
                        "fnr_s": np.mean([r["swarm_fnr"] for r in sub])})
    return out


def screen(root):
    body = []
    for r in sorted(screen_rows(root), key=lambda r: (r["K"], r["d"], r["ep"])):
        body.append(f"{DNAME[r['d']]}, epoch {r['ep']} & {r['K']} & {r['greedy']:.3f} & {r['swarm']:.3f} & "
                    f"{r['swarm'] - r['greedy']:.3f} & {100 * r['gain']:.1f} & {'yes' if r['passes'] else 'no'} & "
                    f"{100 * r['fnr_g']:.1f} / {100 * r['fnr_s']:.1f}")
    return table("tab:rev_screen", "Where the swarm could help: greedy pick and swarm on frozen embeddings with the whole "
                 "batch as the pool (all $P=510$ other views at $B=256$, so both views of each image), 30 seeds and 50 anchors per "
                 "snapshot. Scores are $F$ of "
                 "\\eqref{eq:score} (higher is better). Relative gain is the mean score gain divided by the mean absolute "
                 "greedy score (at least 1); the pre-set screen passes at 10\\%. The last column is the share of false "
                 "negatives in the selected sets (greedy / swarm), counted with labels after the search.",
                 "lrrrrrcr", "Snapshot & $K$ & Greedy & Swarm & Gain & Rel.\\ (\\%) & Passes & FN (\\%)", body,
                 "At $K=64$ the greedy score is close to zero, so the relative gain overstates the change; "
                 "compare the absolute gains.").replace("\\small\n", "\\small\n\\setlength{\\tabcolsep}{4pt}\n", 1)


def numbers(c8, vals, root) -> str:
    n = {}
    for (d, m), x in vals.items():
        n[f"lp.{m}.{d}"] = f"{np.mean(x):.2f}"
    for m in ORDER:
        n[f"lp.{m}.mean"] = f"{np.mean([np.mean(vals[d, m]) for d in DATASETS]):.2f}"
    for r in c8["per_dataset"]:
        k = f"{r['baseline']}.{r['dataset']}"
        n[f"diff.{k}"] = f"{r['mean_difference']:+.2f}"
        n[f"lo.{k}"], n[f"hi.{k}"] = (f"{v:+.2f}" for v in r["ci95_percentile"])
    for o in c8["overall"]:
        n[f"diff.{o['baseline']}.all"] = f"{o['mean_difference']:+.2f}"
        n[f"lo.{o['baseline']}.all"], n[f"hi.{o['baseline']}.all"] = (f"{v:+.2f}" for v in o["ci95_percentile"])
    rng = np.random.default_rng(0)
    for d in DATASETS:
        x = np.array(vals[d, "dcl_selected"]) - np.array(vals[d, "dcl"])
        b = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
        n[f"dclsel.{d}"] = f"{x.mean():+.2f}"
        n[f"dclsel.lo.{d}"], n[f"dclsel.hi.{d}"] = f"{np.quantile(b, .025):+.2f}", f"{np.quantile(b, .975):+.2f}"
    base = {s: final(root / f"logs/final/swarm_off/cifar100_bpso_cnpm_seed{s}.jsonl")["lp"] for s in range(3)}
    for _, tag in E6[1:]:
        files = sorted((root / f"logs/e6/e6_cifar100_{tag}").glob("cifar100_bpso_cnpm_seed*.jsonl"))
        d = [final(f, 100)["lp"] - base[int(f.stem.rsplit("seed", 1)[1])] for f in files]
        n[f"abl.{tag}"] = f"{np.mean(d):+.2f}"
    lv = long_values(root)
    for m, tag, *_ in LONG:
        seeds = sorted(s for mm, s in lv if mm == m)
        n[f"long.{tag}"] = f"{np.mean([lv[m, s][1] for s in seeds]):.2f}"
        n[f"long.{tag}.seeds"] = str(len(seeds))
    rng200 = np.random.default_rng(0)
    for other in ("simclr", "dcl"):
        seeds = sorted(s for mm, s in lv if mm == "bpso" and (other, s) in lv)
        d = np.array([lv["bpso", s][1] - lv[other, s][1] for s in seeds])
        b = d[rng200.integers(0, len(d), (10000, len(d)))].mean(1)
        n[f"long.diff.{other}"] = f"{d.mean():+.2f}"
        n[f"long.diff.{other}.abs"] = f"{abs(d.mean()):.2f}"
        n[f"long.lo.{other}"], n[f"long.hi.{other}"] = f"{np.quantile(b, .025):+.2f}", f"{np.quantile(b, .975):+.2f}"
        n[f"long.ahead.{other}"] = str(int((d > 0).sum()))
        n[f"long.behind.{other}"] = str(int((d < 0).sum()))
        n[f"long.gain.{other}"] = f"{np.mean([lv[other, s][1] - lv[other, s][0] for s in seeds]):.1f}"
    n["long.gain.bpso"] = f"{np.mean([lv['bpso', s][1] - lv['bpso', s][0] for s in sorted(s for mm, s in lv if mm == 'bpso')]):.1f}"
    rows = list(csv.DictReader((root / "logs/revision/selector_cost/summary.csv").open()))
    for r in rows:
        if r["dataset"] == "cifar100" and r["method"] in ("bpso", "greedy"):
            key = f"cost.{r['method']}.b{r['batch_size']}.p{r['pool_size']}"
            n[key + ".ms"] = f"{float(r['ms_mean']):,.0f}"
            n[key + ".mib"] = f"{float(r['peak_gpu_mib']):,.0f}"
    sr = screen_rows(root)
    for K in (32, 64):
        sub = [r for r in sr if r["K"] == K]
        gains = [r["swarm"] - r["greedy"] for r in sub]
        n[f"e4.k{K}.pass"] = str(sum(r["passes"] for r in sub))
        n[f"e4.k{K}.gainmin"], n[f"e4.k{K}.gainmax"] = f"{min(gains):.2f}", f"{max(gains):.2f}"
        n[f"e4.k{K}.relmin"], n[f"e4.k{K}.relmax"] = f"{100 * min(r['gain'] for r in sub):.1f}", f"{100 * max(r['gain'] for r in sub):.1f}"
        n[f"e4.k{K}.winmin"] = f"{min(r['wins'] for r in sub):,}"
        for r in sub:
            key = f"e4.{r['d']}.ep{r['ep']}.k{K}"
            n[key + ".fnrg"], n[key + ".fnrs"] = f"{100 * r['fnr_g']:.1f}", f"{100 * r['fnr_s']:.1f}"
    n["e4.n"] = f"{sr[0]['n']:,}"
    for k, v in list(n.items()):
        if k.startswith(("diff.", "dclsel.", "abl.")) and not k.startswith(("dclsel.lo", "dclsel.hi")):
            n[k + ".abs"] = v.lstrip("+-")
    lines = ["% Generated by analysis/revision_tables.py from the logs. Do not edit by hand.", "\\makeatletter",
             "\\newcommand{\\rv}[1]{\\ifcsname rv@#1\\endcsname\\csname rv@#1\\endcsname\\else\\errmessage{Unknown result #1}\\fi}"]
    lines += [f"\\@namedef{{rv@{k}}}{{{re.sub(r'^-', '$-$', v)}}}" for k, v in sorted(n.items())]
    return "\n".join(lines + ["\\makeatother", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--c8", type=Path, default=Path("results/revision/c8_result.json"))
    parser.add_argument("--out", type=Path, default=Path("results/revision/tables"))
    args = parser.parse_args()
    c8 = json.loads((args.root / args.c8).read_text())
    for p in c8["provenance"]:
        p["path"] = p["path"][p["path"].index("logs/"):]
    out = args.root / args.out
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    main_tex, vals, csv_rows = main_results(c8, args.root)
    parts = {"main_results": main_tex, "paired_differences": paired(c8), "dcl_selection": dcl_gain(vals, rng),
             "topk_collapse": collapse(c8, args.root), "ablation": ablation(args.root),
             "long_training": long_runs(args.root), "selector_cost": cost(args.root),
             "swarm_screen": screen(args.root)}
    for name, tex in parts.items():
        (out / f"{name}.tex").write_text(tex)
    (out / "numbers.tex").write_text(numbers(c8, vals, args.root))
    with (out / "main_results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", *DATASETS])
        w.writeheader()
        w.writerows(csv_rows)
    print(f"wrote {len(parts)} tables to {out}")


if __name__ == "__main__":
    main()
