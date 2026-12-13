"""Markdown tables for the follow-up experiments (cam_variants, expected_gradients, road, semantic_occlusion)."""
import json
from collections import defaultdict

import numpy as np

from aggregate import OUT, fmt, ms

LAYERS = ["decoder.stages.0", "decoder.stages.1", "decoder.stages.2", "decoder.stages.3", "encoder.stages.4"]
MODES = {"gradcam": "Seg-Grad-CAM", "hirescam": "HiResCAM", "layercam": "LayerCAM"}


def _load(name: str) -> dict:
    f = OUT / name
    return json.loads(f.read_text()) if f.exists() else {}


def _by_organ(d: dict, organ: str) -> list:
    return [v for k, v in d.items() if k.endswith("_" + organ)]


def _col(rs: list, key) -> str:
    return fmt(ms([key(r) for r in rs]))


def cam_table(organ: str, cams: dict, layers: dict, summary: dict) -> list[str]:
    rs, ls = _by_organ(cams, organ), _by_organ(layers, organ)
    lines = ["| mode | layer | deletion ↓ | insertion ↑ | Spearman with masked logit map | output layer randomised | all layers randomised | other class |",
             "|---|---|---|---|---|---|---|---|"]
    for L in LAYERS:
        for m, name in MODES.items():
            k = f"{m}/{L}"
            if m != "gradcam":  # new modes: curves from cam_variants.json
                dele, ins = (fmt(ms([r[k][t] for r in rs])) for t in ("deletion", "insertion"))
            elif L == "encoder.stages.4":  # bottleneck: from the main runs
                dele, ins = (fmt(summary[organ]["faithfulness"][t]["gradcam_bottleneck"]) for t in ("deletion", "insertion"))
            else:  # decoder stages: from gradcam_layers.json
                dele, ins = (fmt(ms([r[L][t] for r in ls])) for t in ("deletion", "insertion"))
            lines.append(f"| {name} | {L} | {dele} | {ins} | {_col(rs, lambda r: r[k]['spearman_vs_masked_logit'])} "
                         f"| {_col(rs, lambda r: r[k]['cascade'][0]['spearman'])} | {_col(rs, lambda r: r[k]['cascade'][-1]['spearman'])} "
                         f"| {_col(rs, lambda r: r[k]['other_class_spearman'])} |")
    return lines


def eg_table(organ: str, eg: dict, summary: dict) -> list[str]:
    rs, s = _by_organ(eg, organ), summary[organ]
    fa, ig = s["faithfulness"], "integrated_gradients"
    return ["| method | deletion ↓ | insertion ↑ | top 1% in organ | rank corr. with input term | output layer randomised | all layers randomised | other class |",
            "|---|---|---|---|---|---|---|---|",
            f"| Expected Gradients (5 real-CT baselines, 32 samples) | {_col(rs, lambda r: r['deletion'])} ({sum(r['del_beats_all_random'] for r in rs)}/{len(rs)}) "
            f"| {_col(rs, lambda r: r['insertion'])} ({sum(r['ins_beats_all_random'] for r in rs)}/{len(rs)}) | {_col(rs, lambda r: r['top1pct_in_organ'])} "
            f"| {_col(rs, lambda r: r['input_term_spearman'])} | {_col(rs, lambda r: r['cascade'][0]['spearman'])} | {_col(rs, lambda r: r['cascade'][-1]['spearman'])} "
            f"| {_col(rs, lambda r: r['other_class_spearman'])} |",
            f"| Integrated Gradients (blurred baseline, 32 steps) | {fmt(fa['deletion'][ig])} ({fa['deletion'][ig]['better_than_random']}) "
            f"| {fmt(fa['insertion'][ig])} ({fa['insertion'][ig]['better_than_random']}) | {fmt(s['top1pct'][ig]['in_organ'])} "
            f"| {fmt(s['ig_vs_input_term_spearman'])} | {fmt(s['sanity'][ig][list(s['sanity'][ig])[0]]['spearman'])} "
            f"| {fmt(s['sanity'][ig][list(s['sanity'][ig])[-1]]['spearman'])} | {fmt(s['target_randomisation'][ig]['spearman'])} |",
            f"Expected Gradients sampling noise (two 8-sample runs with different seeds, Spearman): {_col(rs, lambda r: r['sampling_noise_spearman'])}.",
            ]


def road_table(organ: str, road: dict) -> list[str]:
    rs = _by_organ(road, organ)
    keys = [k for k in rs[0] if k not in ("noise_sd", "random")]
    rows = sorted(keys, key=lambda k: -np.mean([r[k]["gap"] for r in rs]))
    lines = [f"Imputation noise sd (normalised units): {_col(rs, lambda r: r['noise_sd'])}. Random order (3 orders): {_col(rs, lambda r: r['random'])}.", "",
             "| ranking | MoRF ↓ | LeRF ↑ | gap (LeRF − MoRF) ↑ |", "|---|---|---|---|"]
    return lines + [f"| {k} | {_col(rs, lambda r: r[k]['morf'])} | {_col(rs, lambda r: r[k]['lerf'])} | {_col(rs, lambda r: r[k]['gap'])} |" for k in rows]


def semantic_table(organ: str, sem: dict) -> list[str]:
    agg = defaultdict(list)
    for rows in _by_organ(sem, organ):
        for q in rows:
            agg[q["structure"]].append(q)
    n = len(_by_organ(sem, organ))
    lines = ["| removed structure | cases | removed: 1 − Dice | size-matched control: 1 − Dice | voxels removed |", "|---|---|---|---|---|"]
    for name, qs in sorted(agg.items(), key=lambda kv: -np.mean([q["removed"] for q in kv[1]]))[:8]:
        lines.append(f"| {name} | {len(qs)}/{n} | {np.mean([q['removed'] for q in qs]):.3f} | {np.mean([q.get('control', np.nan) for q in qs]):.3f} "
                     f"| {int(np.mean([q['voxels'] for q in qs]))} |")
    return lines


READING_RULE = ("Reading, fixed before the run: a ranking is 'learned weights' if it beats all 5 location-matched nulls on the ROAD gap "
                "in at least 5 of 6 cases with trained weights and in at most 2 of 6 with randomised weights; 'image or architecture "
                "structure' if it does so in both; 'mostly location' if it beats them in fewer than 5 of 6 cases with trained weights.")


def reading(trained_beats: int, rand_beats: int, n: int) -> str:
    if trained_beats < n - 1:
        return "mostly location"
    return "learned weights" if rand_beats <= 2 else "image or architecture structure"


def location_table(organ: str, null: dict, cpu: dict) -> list[str]:
    ps = sorted(k for k in null if k.endswith("_" + organ))
    n = len(ps)
    lines = ["| ranking | location share | trained: gap − null | cases above all nulls | randomised weights: gap − null | cases above all nulls | deletion − null ↓ | insertion − null ↑ | reading |",
             "|---|---|---|---|---|---|---|---|---|"]
    for k in [*null[ps[0]]["trained"]]:
        t, r = [null[p]["trained"][k] for p in ps], [null[p]["randomised"][k] for p in ps]
        tb, rb = sum(x["beats_all_nulls_gap"] for x in t), sum(x["beats_all_nulls_gap"] for x in r)
        share = fmt(ms([cpu[p][k]["location_share"] for p in ps])) if cpu and k in cpu[ps[0]] else "–"
        lines.append(f"| {k} | {share} | {fmt(ms([x['gap_diff'] for x in t]))} | {tb}/{n} | {fmt(ms([x['gap_diff'] for x in r]))} | {rb}/{n} "
                     f"| {fmt(ms([x['diff']['deletion'] for x in t]))} | {fmt(ms([x['diff']['insertion'] for x in t]))} | {reading(tb, rb, n)} |")
    for k in null[ps[0]]["controls"]:
        c = [null[p]["controls"][k] for p in ps]
        lines.append(f"| control: {k} | – | {fmt(ms([x['gap_diff'] for x in c]))} | {sum(x['beats_all_nulls_gap'] for x in c)}/{n} | – | – "
                     f"| {fmt(ms([x['diff']['deletion'] for x in c]))} | {fmt(ms([x['diff']['insertion'] for x in c]))} | should be about 0 |")
    return lines


COMBINED = [("Seg-Grad-CAM stage 3", "gradcam/decoder.stages.3"), ("HiResCAM stage 3", "hirescam/decoder.stages.3"),
            ("LayerCAM stage 3", "layercam/decoder.stages.3"), ("LayerCAM stage 2", "layercam/decoder.stages.2"),
            ("LayerCAM stage 1", "layercam/decoder.stages.1"), ("LayerCAM stage 0", "layercam/decoder.stages.0"),
            ("HiResCAM stage 2", "hirescam/decoder.stages.2"), ("Seg-Grad-CAM stage 1 (first draft)", "gradcam/decoder.stages.1"),
            ("Seg-Grad-CAM bottleneck", "gradcam/encoder.stages.4"), ("Integrated Gradients", "integrated_gradients"),
            ("Expected Gradients", "expected_gradients"), ("Occlusion (48 mm cubes)", "occlusion"), ("distance to organ", "distance_to_organ")]


def meanfill(pair: str, key: str, cams: dict, layers: dict, dist: dict, eg: dict, summary_runs: dict) -> tuple[float, float]:
    """(deletion, insertion) mean-fill scores of one ranking in one pair."""
    mode, _, layer = key.partition("/")
    if key == "distance_to_organ":
        return dist[pair]["deletion"], dist[pair]["insertion"]
    if key == "expected_gradients":
        return eg[pair]["deletion"], eg[pair]["insertion"]
    if mode == "gradcam" and layer.startswith("decoder"):
        return layers[pair][layer]["deletion"], layers[pair][layer]["insertion"]
    if mode in ("hirescam", "layercam"):
        return cams[pair][key]["deletion"], cams[pair][key]["insertion"]
    name = {"gradcam/encoder.stages.4": "gradcam_bottleneck"}.get(key, key)
    c = summary_runs[pair]["curves"][name]
    return tuple(float(np.mean([p for p, _ in c[m][1:-1]])) for m in ("deletion", "insertion"))


def combined_table(organ: str) -> list[str]:
    cams, layers, dist, eg, road = (_load(f) for f in ("cam_variants.json", "gradcam_layers.json", "distance_baseline.json", "expected_gradients.json", "road.json"))
    runs = {p.parent.name: json.loads(p.read_text()) for p in (OUT.parent / "runs").glob("s*_*/results.json")}
    pairs = sorted(k for k in road if k.endswith("_" + organ))
    lines = ["| ranking | mean-fill deletion ↓ | mean-fill insertion ↑ | ROAD MoRF ↓ | ROAD LeRF ↑ | ROAD gap ↑ | ROAD gap above distance baseline (cases) |", "|---|---|---|---|---|---|---|"]
    for name, key in COMBINED:
        mf = np.array([meanfill(p, key, cams, layers, dist, eg, runs) for p in pairs])
        g = lambda t: fmt(ms([road[p][key][t] for p in pairs]))
        above = "–" if key == "distance_to_organ" else f"{sum(road[p][key]['gap'] > road[p]['distance_to_organ']['gap'] for p in pairs)}/{len(pairs)}"
        lines.append(f"| {name} | {fmt(ms(mf[:, 0]))} | {fmt(ms(mf[:, 1]))} | {g('morf')} | {g('lerf')} | {g('gap')} | {above} |")
    rnd = [np.mean([p for p, _ in runs[p_]["curves"][f"random_{i}"]["deletion"][1:-1]]) for p_ in pairs for i in range(5)]
    rni = [np.mean([p for p, _ in runs[p_]["curves"][f"random_{i}"]["insertion"][1:-1]]) for p_ in pairs for i in range(5)]
    lines.append(f"| random order | {np.mean(rnd):.2f} | {np.mean(rni):.2f} | {_col([road[p] for p in pairs], lambda r: r['random'])} | – | – | – |")
    return lines


def extras_markdown(summary: dict) -> str:
    cams, layers, eg, road, sem = (_load(f) for f in ("cam_variants.json", "gradcam_layers.json", "expected_gradients.json", "road.json", "semantic_occlusion.json"))
    out = []
    if road and cams and eg:
        out += ["", "## All rankings side by side (added after the first results)", "",
                "Mean-fill: the removed voxels are set to the dataset mean; ROAD: removed by noisy linear imputation "
                "(MoRF = most relevant removed first, LeRF = least relevant first). Mean ± SD over 6 cases.", ""]
        for organ in summary:
            out += [f"### {organ}", "", *combined_table(organ), ""]
    null, cpu = _load("location_null.json"), _load("location_cpu.json")
    if null:
        out += ["", "## Location or explanation? Location-matched null test (added after the first results)", "", READING_RULE, "",
                "Gap = ROAD LeRF − MoRF. 'gap − null' is the ranking's gap minus the mean gap of 5 orderings that keep its distance-shell "
                "profile and are random within shells; deletion/insertion use the mean fill. Location share = share of the variance of the "
                "map's ranks that lies between distance shells. Maps from the fully randomised network are scored by the trained network.", ""]
        for organ in summary:
            out += [f"### {organ}", "", *location_table(organ, null, cpu), ""]
    for title, data, fn in (("Seg-Grad-CAM, HiResCAM and LayerCAM by layer (added after the first results)", cams, lambda o: cam_table(o, cams, layers, summary)),
                            ("Expected Gradients against Integrated Gradients (added after the first results)", eg, lambda o: eg_table(o, eg, summary)),
                            ("ROAD-style faithfulness: removal by noisy linear imputation (added after the first results)", road, lambda o: road_table(o, road)),
                            ("Semantic occlusion: remove one neighbouring structure (added after the first results)", sem, lambda o: semantic_table(o, sem))):
        if not data:
            continue
        out += ["", f"## {title}", ""]
        for organ in summary:
            out += [f"### {organ}", "", *fn(organ), ""]
    return "\n".join(out)
