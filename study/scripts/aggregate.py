"""Aggregate runs/*/results.json into results/summary.json and results/results.md (mean ± sd over cases)."""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation

RUNS, OUT = Path("runs"), Path("results")
METHODS = ["gradcam_decoder", "gradcam_bottleneck", "integrated_gradients", "occlusion"]
SANITY_METHODS = ["gradcam_decoder", "gradcam_bottleneck", "integrated_gradients"]


def ms(values: list[float]) -> dict:
    v = np.asarray(values, float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if v.size > 1 else 0.0, "n": int(v.size)}


def fmt(d: dict, digits: int = 2) -> str:
    return f"{d['mean']:.{digits}f} ± {d['sd']:.{digits}f}"


def curve_mean(r: dict, key: str, mode: str) -> float:
    """Mean organ probability over the interior steps (0.1% ... 50% of voxels; the steps are roughly evenly
    spaced on a log axis, so this is an area on a log-fraction axis). The 0% and 100% end points are equal
    for every order and are left out."""
    return float(np.mean([p for p, _dice in r["curves"][key][mode][1:-1]]))


def random_curves(r: dict, mode: str) -> list[float]:
    return [curve_mean(r, k, mode) for k in r["curves"] if k.startswith("random_")]


def top_share(run: str, method: str, near_vox: int = 5) -> tuple[float, float]:
    """Share of the map's top 1% voxels inside the predicted organ, and within `near_vox` voxels (15 mm) of it."""
    z = np.load(RUNS / run / "maps.npz")
    a, m = z[method].ravel(), z["mask"]
    top = np.argsort(-a)[: a.size // 100]
    return float(m.ravel()[top].mean()), float(binary_dilation(m, iterations=near_vox).ravel()[top].mean())


def summarise(rs: list[dict]) -> dict:
    s = {"n_cases": len(rs), "cases": sorted(r["case"] for r in rs),
         "dice_pred_vs_gt": ms([r["dice_pred_vs_gt"] for r in rs]),
         "ig_completeness_error": ms([r["ig_completeness_error"] for r in rs]),
         "ig_vs_input_term_spearman": ms([r["ig_vs_input_term_spearman"] for r in rs]),
         "score_ratio_0.01x": ms([r["score_vs_input_scale"]["0.01"] / r["score_vs_input_scale"]["1.0"] for r in rs]),
         "faithfulness": {}, "sanity": {}, "target_randomisation": {}, "context": {}, "top1pct": {}}
    for m in METHODS:
        shares = [top_share(f"{r['case']}_{r['organ']}", m) for r in rs]
        s["top1pct"][m] = {"in_organ": ms([a for a, _ in shares]), "within_15mm": ms([b for _, b in shares])}
    for mode in ("deletion", "insertion"):
        rnd = [random_curves(r, mode) for r in rs]
        s["faithfulness"][mode] = {"random": ms([np.mean(x) for x in rnd])}
        for m in METHODS:
            vals = [curve_mean(r, m, mode) for r in rs]
            # strict: better than every one of the random orders of that case
            better = sum((v < min(b)) if mode == "deletion" else (v > max(b)) for v, b in zip(vals, rnd))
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
    lines = ["gradcam_decoder = Grad-CAM on decoder.stages.1 (1/4 resolution, the first draft's layer); "
             "all decoder stages are compared at the end.", ""]
    for organ, s in summary.items():
        n = s["n_cases"]
        lines += [f"### {organ} (n = {n} cases: {', '.join(s['cases'])})", "",
                  f"Dice of the prediction vs reference (3 mm grid): {fmt(s['dice_pred_vs_gt'], 3)}.  ",
                  f"Integrated Gradients completeness error (blurred baseline, 32 steps): {fmt(s['ig_completeness_error'])}.  ",
                  f"Spearman of IG with its input term |x - baseline| alone: {fmt(s['ig_vs_input_term_spearman'])}.  ",
                  f"Target score at 1% input scale / at full scale: {fmt(s['score_ratio_0.01x'], 3)}.", "",
                  "| method | deletion ↓ | better than all random orders | insertion ↑ | better than all random orders |", "|---|---|---|---|---|"]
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
        lines += ["", "Share of each map's top 1% voxels inside the organ / within 15 mm of it:", "",
                  "| method | in organ | within 15 mm |", "|---|---|---|"]
        lines += [f"| {m} | {fmt(v['in_organ'])} | {fmt(v['within_15mm'])} |" for m, v in s["top1pct"].items()]
        lines += ["", "Context and robustness, Dice vs reference:", "", "| input | Dice |", "|---|---|"]
        lines += [f"| {k} | {fmt(v)} |" for k, v in s["context"].items()]
        lines.append("")
    return "\n".join(lines)


def layers_markdown(summary: dict) -> str:
    """Grad-CAM layer table: results/gradcam_layers.json (scripts/gradcam_layers.py), the bottleneck from the
    main runs, the organ-distance baseline (scripts/distance_baseline.py) and random order."""
    f, fd = OUT / "gradcam_layers.json", OUT / "distance_baseline.json"
    if not (f.exists() and fd.exists()):
        return ""
    d, dist = json.loads(f.read_text()), json.loads(fd.read_text())
    lines = ["", "## Grad-CAM by layer, against organ location", "",
             "Decoder stage 0 is the deepest (1/8 resolution), stage 3 the last before the output layer (full "
             "resolution). Deletion/insertion: mean organ probability over the interior steps, in brackets the cases "
             "better than all 5 random orders. *Distance to organ* ranks voxels by distance to the predicted mask "
             "(nearest first): a map that only knows where the organ is. Sanity: Spearman with the trained-model map.", ""]
    for organ, s in summary.items():
        rs = [v for k, v in d.items() if k.endswith("_" + organ)]
        ds = [v for k, v in dist.items() if k.endswith("_" + organ)]
        n, fa, bn = len(rs), s["faithfulness"], "gradcam_bottleneck"
        cnt = lambda xs, k: f"{sum(x[k] for x in xs)}/{len(xs)}"
        lines += [f"### {organ} (n={n})", "",
                  "| ranking | deletion ↓ | insertion ↑ | top 1% in organ | top 1% within 15 mm "
                  "| output layer randomised | all layers randomised | other class |", "|---|---|---|---|---|---|---|---|"]
        for L in [k for k in rs[0] if k.startswith("decoder.")]:
            g = lambda k: fmt(ms([r[L][k] for r in rs]))
            casc = lambda i: fmt(ms([r[L]["cascade"][i]["spearman"] for r in rs]))
            lines.append(f"| Grad-CAM {L} | {g('deletion')} ({cnt([r[L] for r in rs], 'del_beats_all_random')}) "
                         f"| {g('insertion')} ({cnt([r[L] for r in rs], 'ins_beats_all_random')}) "
                         f"| {g('top1pct_in_organ')} | {g('top1pct_within_15mm')} | {casc(0)} | {casc(-1)} | {g('other_class_spearman')} |")
        san = s["sanity"][bn]; st = list(san)
        lines.append(f"| Grad-CAM encoder.stages.4 (bottleneck) | {fmt(fa['deletion'][bn])} ({fa['deletion'][bn]['better_than_random']}) "
                     f"| {fmt(fa['insertion'][bn])} ({fa['insertion'][bn]['better_than_random']}) "
                     f"| {fmt(s['top1pct'][bn]['in_organ'])} | {fmt(s['top1pct'][bn]['within_15mm'])} "
                     f"| {fmt(san[st[0]]['spearman'])} | {fmt(san[st[-1]]['spearman'])} | {fmt(s['target_randomisation'][bn]['spearman'])} |")
        lines.append(f"| distance to organ | {fmt(ms([x['deletion'] for x in ds]))} ({cnt(ds, 'del_beats_all_random')}) "
                     f"| {fmt(ms([x['insertion'] for x in ds]))} ({cnt(ds, 'ins_beats_all_random')}) | | | | | |")
        lines.append(f"| random order | {fmt(fa['deletion']['random'])} | {fmt(fa['insertion']['random'])} | | | | | |")
        lines.append("")
    return "\n".join(lines)

def main() -> None:
    from aggregate_extras import extras_markdown  # imports this module for ms/fmt
    rs = [json.loads(p.read_text()) for p in sorted(RUNS.glob("*/results.json"))]
    summary = {o: summarise([r for r in rs if r["organ"] == o]) for o in sorted({r["organ"] for r in rs})}
    OUT.mkdir(exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    (OUT / "results.md").write_text(markdown(summary) + layers_markdown(summary) + extras_markdown(summary), encoding="utf-8")
    print(f"wrote {OUT}/results.md")


if __name__ == "__main__":
    main()
