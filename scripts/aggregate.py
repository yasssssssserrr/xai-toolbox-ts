"""Aggregate runs/*/results.json into results/summary.json and results/results.md (mean ± sd over cases)."""
import json
from pathlib import Path

import numpy as np

RUNS, OUT = Path("runs"), Path("results")
METHODS = ["gradcam_decoder", "gradcam_bottleneck", "integrated_gradients", "occlusion"]
SANITY_METHODS = ["gradcam_decoder", "gradcam_bottleneck", "integrated_gradients"]


def ms(values: list[float]) -> dict:
    v = np.asarray(values, float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if v.size > 1 else 0.0, "n": int(v.size)}


def fmt(d: dict, digits: int = 2) -> str:
    return f"{d['mean']:.{digits}f} ± {d['sd']:.{digits}f}"


def curve_mean(r: dict, key: str, mode: str) -> float:
    """Mean organ probability over the perturbation steps (area under the curve on a step axis)."""
    return float(np.mean([p for p, _dice in r["curves"][key][mode]]))


def random_mean(r: dict, mode: str) -> float:
    return float(np.mean([curve_mean(r, k, mode) for k in r["curves"] if k.startswith("random_")]))


def summarise(rs: list[dict]) -> dict:
    s = {"n_cases": len(rs), "cases": sorted(r["case"] for r in rs),
         "dice_pred_vs_gt": ms([r["dice_pred_vs_gt"] for r in rs]),
         "ig_completeness_error": ms([r["ig_completeness_error"] for r in rs]),
         "score_ratio_0.01x": ms([r["score_vs_input_scale"]["0.01"] / r["score_vs_input_scale"]["1.0"] for r in rs]),
         "faithfulness": {}, "sanity": {}, "target_randomisation": {}, "context": {}}
    for mode in ("deletion", "insertion"):
        rnd = [random_mean(r, mode) for r in rs]
        s["faithfulness"][mode] = {"random": ms(rnd)}
        for m in METHODS:
            vals = [curve_mean(r, m, mode) for r in rs]
            better = sum((v < b) if mode == "deletion" else (v > b) for v, b in zip(vals, rnd))
            s["faithfulness"][mode][m] = {**ms(vals), "better_than_random": f"{better}/{len(rs)}"}
    stages = [c["stage"] for c in rs[0]["cascade"]]
    for m in SANITY_METHODS:
        s["sanity"][m] = {st: {k: ms([r["cascade"][i][m][k] for r in rs]) for k in ("spearman", "ssim")}
                          for i, st in enumerate(stages)}
        s["target_randomisation"][m] = {k: ms([r["target_randomisation"][m][k] for r in rs]) for k in ("spearman", "ssim")}
    for k in rs[0]["context"]:
        s["context"][k] = ms([r["context"][k]["dice_vs_gt"] for r in rs])
    return s


def markdown(summary: dict) -> str:
    lines = []
    for organ, s in summary.items():
        n = s["n_cases"]
        lines += [f"### {organ} (n = {n} cases: {', '.join(s['cases'])})", "",
                  f"Dice of the prediction vs reference (3 mm grid): {fmt(s['dice_pred_vs_gt'], 3)}.  ",
                  f"Integrated Gradients completeness error (blurred baseline, 32 steps): {fmt(s['ig_completeness_error'])}.  ",
                  f"Target score at 1% input scale / at full scale: {fmt(s['score_ratio_0.01x'], 3)}.", "",
                  "| method | deletion ↓ | better than random | insertion ↑ | better than random |", "|---|---|---|---|---|"]
        f = s["faithfulness"]
        for m in METHODS:
            lines.append(f"| {m} | {fmt(f['deletion'][m])} | {f['deletion'][m]['better_than_random']} "
                         f"| {fmt(f['insertion'][m])} | {f['insertion'][m]['better_than_random']} |")
        lines += [f"| random order | {fmt(f['deletion']['random'])} | | {fmt(f['insertion']['random'])} | |", "",
                  "Sanity checks, Spearman rank correlation with the original map (1 = unchanged):", "",
                  "| method | output layer randomised | all layers randomised | other class as target |", "|---|---|---|---|"]
        for m, st in s["sanity"].items():
            first, last = next(iter(st.values())), list(st.values())[-1]
            lines.append(f"| {m} | {fmt(first['spearman'])} | {fmt(last['spearman'])} "
                         f"| {fmt(s['target_randomisation'][m]['spearman'])} |")
        lines += ["", "Context and robustness, Dice vs reference:", "", "| input | Dice |", "|---|---|"]
        lines += [f"| {k} | {fmt(v)} |" for k, v in s["context"].items()]
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    rs = [json.loads(p.read_text()) for p in sorted(RUNS.glob("*/results.json"))]
    summary = {o: summarise([r for r in rs if r["organ"] == o]) for o in sorted({r["organ"] for r in rs})}
    OUT.mkdir(exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    (OUT / "results.md").write_text(markdown(summary), encoding="utf-8")
    print(f"wrote {OUT}/results.md")


if __name__ == "__main__":
    main()
