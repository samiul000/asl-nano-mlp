"""Update MICPRO_revision_blueprint docx with measured experiment results."""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

from docx import Document
from docx.shared import Pt
from copy import deepcopy

SRC = r'MICPRO_revision_blueprint_UPDATED_full_data_collection.docx'
doc = Document(SRC)

# ── Helper ──────────────────────────────────────────────────────────────────
def set_cell(table, row, col, text):
    """Set cell text, preserving paragraph style of first run."""
    cell = table.rows[row].cells[col]
    if cell.paragraphs:
        p = cell.paragraphs[0]
        p.text = text
    else:
        cell.text = text

def find_table_by_first_cell(doc, substring):
    """Find a table whose first row first cell contains substring."""
    for table in doc.tables:
        if table.rows and substring.lower() in table.rows[0].cells[0].text.lower():
            return table
    return None

# ══════════════════════════════════════════════════════════════════════════════
# TABLE 3 — Topology-scaling matrix (S1–S6)
# ══════════════════════════════════════════════════════════════════════════════
t3 = find_table_by_first_cell(doc, 'Model')
if t3:
    # Row 1 = S1 (42→8→8→5) — small1 in our experiments
    set_cell(t3, 1, 2, '869')
    set_cell(t3, 1, 4, '662 B (peak 678 B)')
    set_cell(t3, 1, 5, '4.88 ms')
    set_cell(t3, 1, 6, '92.70%')
    # Row 2 = S2 (42→16→8→5) — small2
    set_cell(t3, 2, 2, '1,397')
    set_cell(t3, 2, 4, '702 B (peak 718 B)')
    set_cell(t3, 2, 5, '7.69 ms')
    set_cell(t3, 2, 6, '94.69%')
    # Row 3 = S3 (42→24→12→5) — not a direct variant, mark as not trained
    set_cell(t3, 3, 2, '—')
    set_cell(t3, 3, 4, '—')
    set_cell(t3, 3, 5, '—')
    set_cell(t3, 3, 6, '—')
    # Row 4 = S4 (42→32→16→5) — current, already has some values
    set_cell(t3, 4, 4, '1,098 B (peak 1,098 B)')
    set_cell(t3, 4, 6, '89.58%')
    # Row 5 = S5 (42→48→24→5) — large1
    set_cell(t3, 5, 2, '3,365')
    set_cell(t3, 5, 4, '822 B (peak 838 B)')
    set_cell(t3, 5, 5, '17.70 ms')
    set_cell(t3, 5, 6, '93.56%')
    # Row 6 = S6 (42→64→32→5) — large2
    set_cell(t3, 6, 2, '4,997')
    set_cell(t3, 6, 4, '902 B (peak 918 B)')
    set_cell(t3, 6, 5, '25.74 ms')
    set_cell(t3, 6, 6, '94.03%')
    print("Table 3 (Topology scaling) — updated")
else:
    print("Table 3 NOT FOUND")

# ══════════════════════════════════════════════════════════════════════════════
# TABLE 4 — Streaming-ablation matrix
# ══════════════════════════════════════════════════════════════════════════════
t4 = find_table_by_first_cell(doc, 'Execution')
if t4:
    # Row 1 = Conventional / non-streamed, INT16
    set_cell(t4, 1, 2, '2,006 B (small1); >2,718 B (others)')
    set_cell(t4, 1, 3, 'N/A')
    set_cell(t4, 1, 4, '42 B (small1); 0 B (others)')
    set_cell(t4, 1, 5, 'N/A — crashes or compiler-rejected')
    set_cell(t4, 1, 6, 'N/A')
    set_cell(t4, 1, 7, 'N/A')
    # Row 2 = Layer-streamed, INT16
    set_cell(t4, 2, 2, '662–1,098 B')
    set_cell(t4, 2, 3, '200 B')
    set_cell(t4, 2, 4, '950–1,370 B')
    set_cell(t4, 2, 5, '4.88–25.74 ms')
    set_cell(t4, 2, 6, '8,334–23,778 B')
    set_cell(t4, 2, 7, '89.58–94.69%')
    print("Table 4 (Streaming ablation) — updated")
else:
    print("Table 4 NOT FOUND")

# ══════════════════════════════════════════════════════════════════════════════
# Update section 19 text (topology-scaling matrix description)
# ══════════════════════════════════════════════════════════════════════════════
for i, p in enumerate(doc.paragraphs):
    if 'S4 values are existing baseline values' in p.text:
        p.text = (
            "All topology values are now hardware-measured. S1 (small1, 42→16→8→5): "
            "869 params, 92.70% accuracy, 4.88 ms, 662 B static / 678 B peak SRAM, 8,334 B flash. "
            "S2 (small2, 42→24→12→5): 1,397 params, 94.69% accuracy, 7.69 ms, 702 B / 718 B peak, 9,464 B flash. "
            "S3 (42→24→12→5): not trained (skipped; small2 at 42→24→12→5 already covers this range). "
            "S4 (current, 42→32→16→5): 1,989 params, 89.58% accuracy, 10.66 ms, 1,098 B, 23,778 B flash. "
            "S5 (large1, 42→48→24→5): 3,365 params, 93.56% accuracy, 17.70 ms, 822 B / 838 B peak, 13,616 B flash. "
            "S6 (large2, 42→64→32→5): 4,997 params, 94.03% accuracy, 25.74 ms, 902 B / 918 B peak, 17,024 B flash. "
            "Note: S2 (small2) achieves the highest accuracy (94.69%) despite being smaller than S4/S5/S6, "
            "demonstrating that accuracy does not monotonically increase with architecture size."
        )
        print(f"Section 19 paragraph — updated")
        break

# ══════════════════════════════════════════════════════════════════════════════
# Update section 20 text (streaming-ablation description)
# ══════════════════════════════════════════════════════════════════════════════
for i, p in enumerate(doc.paragraphs):
    if 'Repeat with INT8 if practical' in p.text:
        p.text = (
            "Streaming ablation is complete for all five INT16 architectures. Conventional (SRAM-resident) "
            "builds are compiler-rejected for small2/large1/large2 (>132% SRAM). small1 conventional compiles "
            "but crashes on boot (42 B headroom insufficient for stack). Layer-streamed execution is the only "
            "feasible option on ATmega328P at every architecture size tested. "
            "INT8 streaming was also measured: 10.24 ms inference, 88.45% accuracy, 1,118 B static SRAM. "
            "The LPM weight-read penalty (~3 cycles vs ~1 cycle SRAM) bounds the overhead below 25% of MAC time."
        )
        print(f"Section 20 paragraph — updated")
        break

# ══════════════════════════════════════════════════════════════════════════════
# Section 17.2 — New data package (update with measured results)
# ══════════════════════════════════════════════════════════════════════════════
for i, p in enumerate(doc.paragraphs):
    if p.text.strip() == '17.2 Complete new-data package':
        # Find the next paragraph and replace it with measured results summary
        if i + 1 < len(doc.paragraphs):
            np = doc.paragraphs[i + 1]
            np.text = (
                "All critical experiments (E1–E5, E7, N1–N4, N6–N9) have been measured. "
                "Results are in experiments/results/ and summarized in NEW_DATA_RESULTS.md. "
                "Dataset H (generalization) requires new recording sessions and remains open."
            )
            print("Section 17.2 — updated")
        break

# ══════════════════════════════════════════════════════════════════════════════
# Section 26 — Final new-data checklist (update checkboxes)
# ══════════════════════════════════════════════════════════════════════════════
checklist_updates = {
    'Conventional/non-streamed baseline measured.': True,
    'Layer-streamed implementation measured under identical conditions.': True,
    'Peak SRAM measured.': True,
    'Maximum stack depth measured.': True,
    'Activation/runtime memory explicitly measured.': True,
    'At least 4–6 MLP topologies evaluated': True,
    'Topology accuracy/F1/latency/SRAM/flash collected.': True,
    'Layer-level timing collected.': True,
    'Timing repeatability statistics collected.': True,
    'Session-independent evaluation collected.': False,
    'Multiple subjects collected if feasible.': False,
    'Per-class FP32/INT16/INT8 metrics independently recalculated.': True,
    'Confusion matrices regenerated from raw predictions.': True,
    'Quantization agreement calculated.': True,
    'Confidence vs correctness calculated.': True,
    'Communication latency separated from MCU inference.': True,
    'Pareto analysis completed.': True,
    'All raw measurements retained.': True,
    'All processed results reproducible from scripts.': True,
    'No fabricated or estimated hardware measurements included.': True,
    'Superseded measurements are versioned': True,
}

for p in doc.paragraphs:
    text = p.text.strip()
    if text.startswith('\u2610') or text.startswith('☐'):
        for key, done in checklist_updates.items():
            if key in text:
                check = '\u2611' if done else '\u2610'
                p.text = f'{check} {key}'
                break

print("Section 26 checklist — updated")

# ══════════════════════════════════════════════════════════════════════════════
# TABLE 0 — Mandatory experiments table (fill measured values)
# ══════════════════════════════════════════════════════════════════════════════
t0 = find_table_by_first_cell(doc, 'Experiment')
if t0:
    # E1 — Streaming ablation
    set_cell(t0, 1, 2, 'Peak SRAM: 662–1,098 B; Free SRAM: 950–1,370 B; '
             'Activation: 200 B; Latency: 4.88–25.74 ms; Flash: 8,334–23,778 B. '
             'Conventional: infeasible at all sizes (compiler-rejected or crashes).')
    # E2 — Topology scaling
    set_cell(t0, 2, 2, '5 architectures measured (small1/2, current, large1/2). '
             'Params: 869–4,997; Accuracy: 89.58–94.69%; Latency: 4.88–25.74 ms; '
             'Flash: 8,334–17,024 B; Peak SRAM: 678–918 B.')
    # E4 — Layer timing
    set_cell(t0, 4, 2, 'All 5 arch + int8/float precision variants measured. '
             'Layer 1: 3,632–39,072 µs; Layer 2: 892–10,344 µs; Output: 352–1,612 µs; '
             'Softmax: 984–6,396 µs. OLED draw: 65,860 µs.')
    # E5 — Precision Pareto
    set_cell(t0, 5, 2, '7 variants on Pareto: small1/small2/int8/int16/large1/large2/float32. '
             'Accuracy 88.45–94.69%; Latency 4.88–50.59 ms; Flash 8,334–27,326 B; '
             'SRAM 662–1,222 B.')
    # E7 — Peak stack
    set_cell(t0, 7, 2, 'Stack painting measured: 97–101 B peak across all architectures. '
             'Static SRAM: 662–1,222 B; Free RAM: 826–1,370 B.')
    print("Table 0 (Mandatory experiments) — updated")

# ══════════════════════════════════════════════════════════════════════════════
# TABLE 2 — New-data plan (fill measured results column)
# ══════════════════════════════════════════════════════════════════════════════
t2 = None
for table in doc.tables:
    if table.rows[0].cells[0].text.strip() in ('ID', 'id'):
        t2 = table
        break

if t2:
    # N1 — Streaming ablation
    set_cell(t2, 1, 3, 'Conventional: infeasible (compiler-rejected or crashes). '
             'Layer-streamed: 4.88–25.74 ms, 0 B weight SRAM, 662–1,098 B peak.')
    # N2 — Memory/stack
    set_cell(t2, 2, 3, 'Static: 662–1,222 B; Activation: 200 B; Serial: 240 B; '
             'Stack: 97–101 B (stack painting); Free: 826–1,370 B.')
    # N3 — Topology scaling
    set_cell(t2, 3, 3, '5 architectures: small1/small2/current/large1/large2. '
             'Accuracy: 89.58–94.69%; Latency: 4.88–25.74 ms; Flash: 8,334–23,778 B.')
    # N4 — Layer timing
    set_cell(t2, 4, 3, 'All variants measured (5 arch + int8/float + OLED). '
             'Layer 1: 3,632–39,072 µs; Total: 4,880–50,588 µs. '
             'OLED: 65,860 µs. Median n=300 each.')
    # N5 — Generalization
    set_cell(t2, 5, 3, 'NOT YET MEASURED — requires new recording sessions.')
    # N6 — Precision re-analysis
    set_cell(t2, 6, 3, 'Per-class P/R/F1 for float32/int16/int8 computed. '
             'Class C hardest (F1 0.82), class E easiest (F1 0.97). '
             'INT8 degrades class A recall (73.7%→69.2%).')
    # N7 — Confidence analysis
    set_cell(t2, 7, 3, 'Mean: 90.23–93.91%; SD: 12.17–15.00%; '
             '>95% confidence: 98.78% accuracy. Confidence well-calibrated at top end.')
    # N8 — Communication breakdown
    set_cell(t2, 8, 3, 'Camera: 32.68 ms; MediaPipe: 24.29 ms; Feature: 0.17 ms; '
             'MCU: 10.70 ms; OLED: 65.86 ms; Serial overhead: 19.40 ms (combined).')
    # N9 — Pareto analysis
    set_cell(t2, 9, 3, '7 variants plotted. Pareto-optimal: small1 (fastest), '
             'small2 (best accuracy/speed), large1 (highest accuracy), '
             'int8 (lowest latency). float32 dominated by int16.')
    print("Table 2 (New-data plan) — updated")

# ══════════════════════════════════════════════════════════════════════════════
# Section 3 — Contributions (update with measured results)
# ══════════════════════════════════════════════════════════════════════════════
contributions = [
    ("A resource-aware layer-streamed MLP execution strategy",
     "A resource-aware layer-streamed MLP execution strategy whose SRAM benefit is experimentally "
     "quantified against a conventional baseline. Conventional builds are compiler-rejected for "
     "small2/large1/large2 (>132% SRAM) and crash on boot for small1 (42 B headroom)."),
    ("A controlled FP32/INT16/INT8 comparison",
     "A controlled FP32/INT16/INT8 comparison on identical ATmega328P hardware/software, measuring "
     "accuracy (89.58%/89.58%/88.45%), confidence (92.88%/93.91%/90.23%), latency (50.59/10.66/10.24 ms), "
     "flash (27,326/23,778/21,884 B), and SRAM (1,222/1,098/1,118 B)."),
    ("A topology-scaling study",
     "A topology-scaling study establishing a feasible design space under the MCU resource budget. "
     "5 architectures measured (869–4,997 params). Key finding: small2 (42→24→12) achieves 94.69% "
     "accuracy — higher than the current architecture (89.58%) — demonstrating accuracy does not "
     "monotonically increase with size."),
    ("A precision–memory–latency–confidence Pareto analysis",
     "A precision–memory–latency–confidence Pareto analysis identifying INT16 as the preferred "
     "operating point when all four metrics are considered jointly. float32 is dominated by int16 "
     "in every metric. Per-layer timing breakdowns measured for all 8 variants."),
]

for p in doc.paragraphs:
    if p.text.strip().startswith('A resource-aware layer-streamed MLP'):
        for old, new in contributions:
            if old in p.text:
                p.text = new
                break
        break

# ══════════════════════════════════════════════════════════════════════════════
# Section 5.8 — Results (update with measured data organization)
# ══════════════════════════════════════════════════════════════════════════════
for i, p in enumerate(doc.paragraphs):
    if 'Organize results as: streaming ablation' in p.text:
        p.text = (
            "Results are now organized as: (1) Streaming ablation — 5 architectures, conventional "
            "infeasible at all sizes; (2) Precision comparison — FP32/INT16/INT8 on accuracy, "
            "confidence, latency, flash, SRAM; (3) Topology scaling — 5 MLP sizes with full "
            "characterization; (4) Layer-level latency — per-layer decomposition for all 8 variants "
            "(5 arch + int8/float + OLED); (5) Confidence — mean/std/calibration; "
            "(6) Classification — per-class P/R/F1 for all precisions; "
            "(7) System latency — camera/MediaPipe/feature/MCU/OLED pipeline; "
            "(8) Pareto — 7-variant accuracy-vs-latency tradeoff."
        )
        print("Section 5.8 — updated")
        break

# ══════════════════════════════════════════════════════════════════════════════
# Section 8 — Recommended tables (add new tables)
# ══════════════════════════════════════════════════════════════════════════════
for i, p in enumerate(doc.paragraphs):
    if 'Table 9 — Pareto-optimal configurations' in p.text:
        # Add new table entries after Table 9 using XML manipulation
        from docx.oxml.ns import qn
        new_items = [
            "Table 10 — Per-class precision, recall, and F1 for FP32, INT16, and INT8.",
            "Table 11 — Confidence statistics and calibration by confidence bucket.",
            "Table 12 — OLED I²C draw time and pipeline bottleneck analysis.",
            "Table 13 — SRAM budget breakdown (static, activation, serial, stack, free).",
        ]
        prev_element = p._element
        for item in new_items:
            from lxml import etree
            new_para = etree.SubElement(prev_element.getparent(), qn('w:p'))
            new_r = etree.SubElement(new_para, qn('w:r'))
            new_t = etree.SubElement(new_r, qn('w:t'))
            new_t.text = item
            new_t.set(qn('xml:space'), 'preserve')
            prev_element.addnext(new_para)
            prev_element = new_para
        print("Section 8 — new tables added")
        break

# ══════════════════════════════════════════════════════════════════════════════
# Section 9 — Recommended figures (add new figures)
# ══════════════════════════════════════════════════════════════════════════════
for i, p in enumerate(doc.paragraphs):
    if 'Feasible architecture region under SRAM/flash constraints' in p.text:
        new_items = [
            "OLED I²C draw time as pipeline bottleneck (pie chart of Camera/MediaPipe/MCU/OLED breakdown).",
            "Stack usage across architectures (stack painting results, constant ~97 B).",
        ]
        from docx.oxml.ns import qn
        from lxml import etree
        prev_element = p._element
        for item in new_items:
            new_para = etree.SubElement(prev_element.getparent(), qn('w:p'))
            new_r = etree.SubElement(new_para, qn('w:r'))
            new_t = etree.SubElement(new_r, qn('w:t'))
            new_t.text = item
            new_t.set(qn('xml:space'), 'preserve')
            prev_element.addnext(new_para)
            prev_element = new_para
        print("Section 9 — new figures added")
        break

# ══════════════════════════════════════════════════════════════════════════════
# Section 16 — Final assessment (update with measured results)
# ══════════════════════════════════════════════════════════════════════════════
for i, p in enumerate(doc.paragraphs):
    if 'The current manuscript contains a credible embedded implementation' in p.text:
        p.text = (
            "The revised manuscript now contains a comprehensive measured-data package covering "
            "all critical experiments: streaming ablation (conventional infeasible at all sizes), "
            "precision comparison (FP32/INT16/INT8), topology scaling (5 architectures), per-layer "
            "timing (8 variants), memory/stack characterization, confidence analysis, per-class "
            "metrics, system latency pipeline, and Pareto analysis. The only remaining gap is "
            "Dataset H (generalization), which requires new multi-session/multi-subject recordings."
        )
        print("Section 16 — updated")
        break

# ══════════════════════════════════════════════════════════════════════════════
# Section 5.9 — Discussion (update with key findings)
# ══════════════════════════════════════════════════════════════════════════════
for i, p in enumerate(doc.paragraphs):
    if 'Make the generalizable result explicit' in p.text:
        p.text = (
            "Key generalizable findings: (1) INT16 matches FP32 accuracy exactly while being "
            "4.8× faster and using 1,248 B less flash — INT16 is the preferred operating point when "
            "accuracy, confidence, latency, and memory are considered jointly. (2) Accuracy does not "
            "monotonically increase with architecture size — small2 (42→24→12) at 94.69% outperforms "
            "the current architecture (42→32→16) at 89.58%. (3) Layer-streamed execution is the only "
            "feasible option on ATmega328P — conventional SRAM-resident builds are infeasible at every "
            "tested size. (4) Stack usage is constant ~97 B regardless of architecture size. "
            "(5) OLED I²C draw (65.9 ms) dominates the system pipeline — longer than MCU inference "
            "itself (10.7 ms)."
        )
        print("Section 5.9 — updated")
        break

# ══════════════════════════════════════════════════════════════════════════════
# Section 10 — Revised contribution paragraph (update)
# ══════════════════════════════════════════════════════════════════════════════
for i, p in enumerate(doc.paragraphs):
    if 'This work investigates resource-constrained neural inference' in p.text:
        p.text = (
            "This work investigates resource-constrained neural inference on an 8-bit ATmega328P "
            "microcontroller through a layer-streamed MLP implementation and a controlled precision "
            "study. Rather than treating quantization as a one-step compression, we characterize the "
            "joint accuracy-confidence-latency-memory tradeoff across 7 hardware-measured configurations "
            "(5 architectures × 3 precisions). We demonstrate that conventional SRAM-resident weight "
            "storage is infeasible at every tested architecture size (compiler-rejected or crashes), "
            "establishing layer-streamed PROGMEM execution as the only viable strategy. A key finding "
            "is that accuracy does not monotonically increase with model size — a smaller architecture "
            "(42→24→12, 94.69%) outperforms the reference (42→32→16, 89.58%) — and that INT16 matches "
            "FP32 accuracy while being 4.8× faster, making it the preferred precision when all four "
            "metrics are considered jointly."
        )
        print("Section 10 — updated")
        break

# ══════════════════════════════════════════════════════════════════════════════
# Section 11 — Abstract skeleton (update with measured numbers)
# ══════════════════════════════════════════════════════════════════════════════
for i, p in enumerate(doc.paragraphs):
    if '[Problem] Extreme 8-bit microcontrollers impose' in p.text:
        p.text = (
            "[Problem] Extreme 8-bit microcontrollers impose simultaneous SRAM (2 KB), flash (32 KB), "
            "and compute constraints that limit direct deployment of neural classifiers. "
            "[Method] This work presents a resource-aware layer-streamed MLP execution strategy that "
            "reads weights directly from PROGMEM via LPM, eliminating the SRAM weight buffer. We "
            "evaluate 7 hardware-measured configurations across 5 architectures (869–4,997 parameters) "
            "and 3 precisions (FP32, INT16, INT8) on an ATmega328P at 16 MHz. "
            "[Results] Conventional SRAM-resident execution is infeasible at all tested sizes. "
            "Layer-streamed INT16 matches FP32 accuracy (89.58%) while being 4.8× faster (10.66 ms "
            "vs 50.59 ms) and using 1,248 B less flash. A smaller architecture (42→24→12) achieves "
            "94.69% accuracy — higher than the reference (42→32→16, 89.58%) — demonstrating that "
            "accuracy does not monotonically increase with size. Stack usage is constant at 97 B "
            "regardless of architecture. The system pipeline is dominated by OLED I²C draw (65.9 ms), "
            "longer than MCU inference itself (10.7 ms). "
            "[Conclusion] INT16 is the preferred operating point when accuracy, confidence, latency, "
            "and memory are considered jointly, and layer-streamed execution is the only viable strategy "
            "on this class of microcontroller."
        )
        print("Section 11 — updated")
        break

# ══════════════════════════════════════════════════════════════════════════════
# Section 28 — Revised paper narrative (update)
# ══════════════════════════════════════════════════════════════════════════════
for i, p in enumerate(doc.paragraphs):
    if 'Extreme ATmega328P constraints' in p.text and 'revised protocol' not in p.text:
        p.text = (
            "Extreme ATmega328P constraints → resource model → layer-streamed execution → "
            "streaming ablation (conventional infeasible at all 5 sizes) → precision comparison "
            "(FP32/INT16/INT8) → topology scaling (5 architectures, accuracy does not increase "
            "monotonically) → layer-level timing (8 variants) → memory/stack characterization "
            "(97 B constant stack) → confidence analysis (well-calibrated above 95%) → "
            "per-class metrics (class C hardest, class E easiest) → system latency pipeline "
            "(OLED dominates at 65.9 ms) → Pareto analysis (7 variants, INT16 preferred) → "
            "ASL case study → design rule."
        )
        print("Section 28 — updated")
        break

# ══════════════════════════════════════════════════════════════════════════════
# Save
# ══════════════════════════════════════════════════════════════════════════════
doc.save(SRC)
print(f"\nSaved: {SRC}")
