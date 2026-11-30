"""Part B step 2 + 5: per-layer weight counts against the measured RAM frontier.

Singh's own RAM mode stages one layer at a time as FP32. The feasibility frontier
measured in frontier.py says how many weights that can hold (416). The
conventional int16/int8 staged-RAM comparison holds 768 and 1,536 weights.

This lists every layer of the five topologies in results/dataset_c_scaling.csv and
marks whether it fits each frontier. It decides which topologies step 3 would
have to build: under Singh's FP32 RAM mode none does, and the first layer of
every topology is the one that fails.

    python topologies.py
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

# 42-input MLP, no bias in these counts (biases are one per output neuron).
TOPOLOGIES = {
    "small1":  {"shape": "42-16-8-5",   "layers": [("42x16", 42 * 16), ("16x8", 16 * 8), ("8x5", 8 * 5)]},
    "small2":  {"shape": "42-24-12-5",  "layers": [("42x24", 42 * 24), ("24x12", 24 * 12), ("12x5", 12 * 5)]},
    "current": {"shape": "42-32-16-5",  "layers": [("42x32", 42 * 32), ("32x16", 32 * 16), ("16x5", 16 * 5)]},
    "large1":  {"shape": "42-48-24-5",  "layers": [("42x48", 42 * 48), ("48x24", 48 * 24), ("24x5", 24 * 5)]},
    "large2":  {"shape": "42-64-32-5",  "layers": [("42x64", 42 * 64), ("64x32", 64 * 32), ("32x5", 32 * 5)]},
}


def main():
    frontier = json.loads((RESULTS / "frontier_summary.json").read_text())["measured_fit_weights"]
    widths = {int(k): v for k, v in frontier.items()}

    out = {
        "frontier_weights": widths,
        "note": "fits = layer weight count <= the measured single-layer RAM frontier "
                "for that staging width; biases are excluded from the count.",
        "topologies": {},
    }
    for name, t in TOPOLOGIES.items():
        layers = []
        for lname, n in t["layers"]:
            fits = {str(bits): n <= lim for bits, lim in widths.items()}
            layers.append({"layer": lname, "weights": n, "fits": fits})
        all_fit = {str(bits): all(l["fits"][str(bits)] for l in layers) for bits in widths}
        first_fail = {str(bits): next((l["layer"] for l in layers if not l["fits"][str(bits)]), None)
                      for bits in widths}
        out["topologies"][name] = {
            "shape": t["shape"],
            "total_weights": sum(n for _, n in t["layers"]),
            "layers": layers,
            "all_layers_fit": all_fit,
            "first_failing_layer": first_fail,
        }

    (RESULTS / "topology_fit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    tex = [r"\begin{tabular}{llrrrr}", r"\toprule",
           r"Topology & Layer & Weights & FP32 & Int16 & Int8 \\",
           r"\midrule"]
    for name, t in out["topologies"].items():
        for l in t["layers"]:
            mark = {k: (r"\checkmark" if v else r"--") for k, v in l["fits"].items()}
            tex.append(f"{name} & {l['layer']} & {l['weights']} & "
                       f"{mark['32']} & {mark['16']} & {mark['8']} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (RESULTS / "frontier_table.tex").write_text("\n".join(tex), encoding="utf-8")

    lines = ["# Part B: per-layer fit against the measured RAM frontier", "",
             "Frontier (single staged layer, batch 1): "
             + ", ".join(f"{bits}-bit {lim} weights" for bits, lim in sorted(widths.items()))
             + ". Layer counts are weights only; each layer adds one bias per output neuron.",
             "",
             "| topology | layer | weights | FP32 (<=%d) | int16 (<=%d) | int8 (<=%d) |"
             % (widths[32], widths[16], widths[8]),
             "|---|---|---:|:--:|:--:|:--:|"]
    for name, t in out["topologies"].items():
        for l in t["layers"]:
            lines.append(
                f"| {name} | {l['layer']} | {l['weights']} | "
                f"{'yes' if l['fits']['32'] else 'no'} | "
                f"{'yes' if l['fits']['16'] else 'no'} | "
                f"{'yes' if l['fits']['8'] else 'no'} |")
    lines += ["", "## Where each topology fails (Singh's FP32 RAM mode)", "",
              "| topology | first failing layer | allocation if staged as FP32 |",
              "|---|---|---:|"]
    for name, t in out["topologies"].items():
        lname = t["first_failing_layer"]["32"]
        n = next(l["weights"] for l in t["layers"] if l["layer"] == lname)
        lines.append(f"| {name} | {lname} | {n * 4:,} B |")
    lines += ["",
              "Under Singh's FP32 RAM mode no topology has all layers fitting, so Phase 3 "
              "step 3 has no qualifying topology; this is recorded as the Part B result "
              "(step 5). Under int8 staged RAM, `small1`, `small2` and `current` fit every "
              "layer; the deployed `current` topology is built as the representative "
              "Singh-style firmware (`singh_asl.py`).", ""]
    (RESULTS / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {RESULTS / 'topology_fit.json'}")
    print(f"wrote {RESULTS / 'summary.md'}")


if __name__ == "__main__":
    main()
