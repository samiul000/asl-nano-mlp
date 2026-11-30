"""Generate all 10 recommended figures from measured experiment data."""
import sys, io, os, csv
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

OUT = r'experiments\results\figures'
RESULTS = r'experiments\results'
os.makedirs(OUT, exist_ok=True)

# ── Global style ─────────────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.dpi': 200,
    'savefig.bbox': 'tight',
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'legend.fontsize': 8,
})

COLORS = {
    'small1': '#2196F3',
    'small2': '#4CAF50',
    'current': '#FF9800',
    'int16': '#FF9800',
    'int8': '#9C27B0',
    'float32': '#F44336',
    'large1': '#795548',
    'large2': '#607D8B',
}

def read_csv(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 1 — Layer-level latency decomposition (all 8 variants)
# ══════════════════════════════════════════════════════════════════════════════
timing_files = {
    'small1': 'dataset_d_timing_arch_small1_timing.csv',
    'small2': 'dataset_d_timing_arch_small2_timing.csv',
    'current': 'dataset_d_timing.csv',
    'large1': 'dataset_d_timing_arch_large1_timing.csv',
    'large2': 'dataset_d_timing_arch_large2_timing.csv',
    'int8': 'dataset_d_timing_current_int8_timing.csv',
    'float32': 'dataset_d_timing_current_float_timing.csv',
    'current+OLED': 'dataset_d_timing_current_oled_timing.csv',
}

layers = ['Layer 1', 'Layer 2', 'Output', 'Softmax']
layer_colors = ['#1565C0', '#42A5F5', '#90CAF9', '#E3F2FD']

fig, ax = plt.subplots(figsize=(12, 5))
variant_names = list(timing_files.keys())
x = np.arange(len(variant_names))
width = 0.6
bottoms = np.zeros(len(variant_names))

for li, (layer, color) in enumerate(zip(layers, layer_colors)):
    vals = []
    for v in variant_names:
        rows = read_csv(os.path.join(RESULTS, timing_files[v]))
        row = next((r for r in rows if r['stage'] == layer), None)
        vals.append(float(row['time_us']) if row else 0)
    bars = ax.bar(x, vals, width, bottom=bottoms, label=layer, color=color, edgecolor='white', linewidth=0.5)
    bottoms += np.array(vals)

# Total label on top = full stack height (dense + softmax), 2-decimal ms
# CSV 'Total' rows are dense-only by manuscript definition — do not print them here
for i in range(len(variant_names)):
    ax.text(i, bottoms[i] + max(bottoms) * 0.02, f'{bottoms[i]/1000:.2f} ms',
            ha='center', va='bottom', fontsize=8, fontweight='bold')

ax.set_xticks(x)
ax.set_xticklabels(variant_names, rotation=30, ha='right')
ax.set_ylabel('Latency (us)')
ax.set_title('Layer-Level Latency Decomposition — All Variants (n=300 median)')
ax.legend(loc='upper left')
ax.set_ylim(0, max(bottoms) * 1.15)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig1_layer_latency_decomposition.png'), dpi=300)
plt.close()
print('fig1 done')

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 2 — Accuracy–Latency Pareto frontier
# ══════════════════════════════════════════════════════════════════════════════
pareto = read_csv(os.path.join(RESULTS, 'dataset_j_pareto.csv'))

# 5-seed means drive accuracy plots; point column is the deployed seed
def _pmean(row):
    return float(row.get('accuracy_mean') or row['accuracy'])

def _psd(row):
    return float(row.get('accuracy_sd') or 0)

def _front(rows, xfn):
    pts = sorted([(xfn(r), _pmean(r)) for r in rows], key=lambda p: p[0])
    fx, fy, best = [], [], -1
    for x, y in pts:
        if y > best:
            fx.append(x)
            fy.append(y)
            best = y
    return fx, fy

fig, ax = plt.subplots(figsize=(8, 5))
for row in pareto:
    v = row['variant']
    acc, sd = _pmean(row), _psd(row)
    lat = float(row['latency_ms'])
    c = COLORS.get(v, '#333')
    ax.errorbar(lat, acc, yerr=sd if sd else None, fmt='o', ms=7, c=c, zorder=5,
                ecolor='black', elinewidth=1, capsize=3,
                markeredgecolor='black', markeredgewidth=0.5)
    ax.annotate(v, (lat, acc), textcoords='offset points', xytext=(6, 4), fontsize=8)

fx, fy = _front(pareto, lambda r: float(r['latency_ms']))
ax.plot(fx, fy, 'r--', alpha=0.5, linewidth=1, label='Pareto front (means)')

ax.set_xlabel('Inference Latency (ms)')
ax.set_ylabel('Test Accuracy (5-seed mean ± SD)')
ax.set_title('Accuracy vs Latency — Pareto Frontier')
ax.set_xlim(0, 55)
ax.set_ylim(0.55, 1.0)
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig2_accuracy_latency_pareto.png'))
plt.close()
print('fig2 done')

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 3 — Accuracy–Flash Pareto frontier
# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8, 5))
for row in pareto:
    v = row['variant']
    acc, sd = _pmean(row), _psd(row)
    # flash_sketch is the whole compiled firmware and already contains the model
    # arrays; adding flash_model would double-count them (see tab:pareto).
    flash = float(row['flash_sketch']) / 1024
    c = COLORS.get(v, '#333')
    ax.errorbar(flash, acc, yerr=sd if sd else None, fmt='o', ms=7, c=c, zorder=5,
                ecolor='black', elinewidth=1, capsize=3,
                markeredgecolor='black', markeredgewidth=0.5)
    ax.annotate(v, (flash, acc), textcoords='offset points', xytext=(6, 4), fontsize=8)

fx, fy = _front(pareto, lambda r: float(r['flash_sketch']) / 1024)
ax.plot(fx, fy, 'r--', alpha=0.5, linewidth=1, label='Pareto front (means)')

ax.set_xlabel('Total Flash (KB)')
ax.set_ylabel('Test Accuracy (5-seed mean ± SD)')
ax.set_title('Accuracy vs Flash — Pareto Frontier')
ax.set_xlim(0, 40)
ax.set_ylim(0.55, 1.0)
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig3_accuracy_flash_pareto.png'))
plt.close()
print('fig3 done')

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 4 — Confidence distributions (mean +/- SD)
# ══════════════════════════════════════════════════════════════════════════════
conf_raw = open(os.path.join(RESULTS, 'dataset_g_confidence.csv'), encoding='utf-8').read()
# Split into two sections (the CSV has two header blocks separated by blank line)
conf_sections = conf_raw.split('\n\n')
conf_stream = list(csv.DictReader(io.StringIO(conf_sections[0])))
conf_buckets = list(csv.DictReader(io.StringIO(conf_sections[1])))

sources = [r for r in conf_stream if r['source'].startswith('stream_')]
labels = [r['source'].replace('stream_', '').upper() for r in sources]
means = [float(r['mean_confidence_pct']) for r in sources]
stds = [float(r['std_confidence_pct']) for r in sources]

fig, ax = plt.subplots(figsize=(7, 4))
# CSV key is 'float', palette key is 'float32' — alias it
colors_bar = [COLORS.get('float32' if l.lower() == 'float' else l.lower(), '#333') for l in labels]
bars = ax.bar(labels, means, yerr=stds, capsize=5, color=colors_bar, edgecolor='black', linewidth=0.5)
for bar, m, s in zip(bars, means, stds):
    ax.text(bar.get_x() + bar.get_width()/2, m + s + 1, f'{m:.1f}%', ha='center', va='bottom', fontsize=9)
ax.set_ylabel('Mean Confidence (%)')
ax.set_title('Mean Confidence by Precision (stream data)')
ax.set_ylim(70, 110)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig4_confidence_distributions.png'))
plt.close()
print('fig4 done')

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 5 — Confidence vs Accuracy (calibration curve)
# ══════════════════════════════════════════════════════════════════════════════
buckets = [r for r in conf_buckets if r.get('confidence_bucket_pct', '').strip()]
bucket_labels = [r['confidence_bucket_pct'] for r in buckets]
bucket_n = [int(r['n']) for r in buckets]
bucket_acc = [float(r['accuracy']) * 100 if r.get('accuracy') else 0 for r in buckets]
bucket_mid = [20, 30, 50, 70, 85, 92.5, 97.5][:len(buckets)]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

# Left: accuracy per bucket
ax1.bar(bucket_labels, bucket_acc, color='#42A5F5', edgecolor='black', linewidth=0.5)
ax1.set_xlabel('Confidence Bucket (%)')
ax1.set_ylabel('Accuracy (%)')
ax1.set_title('Calibration: Accuracy per Confidence Bucket')
ax1.set_ylim(0, 105)
ax1.axhline(y=20, color='red', linestyle=':', alpha=0.5, label='Chance baseline (20%)')
ax1.legend()
ax1.grid(axis='y', alpha=0.3)

# Right: sample count per bucket
ax2.bar(bucket_labels, bucket_n, color='#FF9800', edgecolor='black', linewidth=0.5)
ax2.set_xlabel('Confidence Bucket (%)')
ax2.set_ylabel('Sample Count')
ax2.set_title('Prediction Count per Confidence Bucket')
ax2.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig5_confidence_calibration.png'))
plt.close()
print('fig5 done')

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 6 — Feasible region under SRAM/flash constraints
# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8, 5))
for row in pareto:
    v = row['variant']
    sram = float(row['static_sram'])
    # flash_sketch is the whole compiled firmware and already contains the model
    # arrays; adding flash_model would double-count them (see tab:pareto).
    flash = float(row['flash_sketch']) / 1024
    acc = _pmean(row)
    c = COLORS.get(v, '#333')
    ax.scatter(flash, sram, s=acc * 200, c=c, zorder=5, edgecolors='black', linewidth=0.5, alpha=0.8)
    # small1 label lands inside the small2 marker — put it left-below its own ball
    if v == 'small1':
        ax.annotate(v, (flash, sram), textcoords='offset points', xytext=(-8, -14), fontsize=8, ha='right')
    else:
        ax.annotate(v, (flash, sram), textcoords='offset points', xytext=(6, 4), fontsize=8)

# Constraint lines
ax.axhline(y=2048, color='red', linestyle='--', linewidth=1.5, label='SRAM limit (2,048 B)')
ax.axvline(x=30, color='blue', linestyle='--', linewidth=1.5, label='Flash limit (30,720 B / 30 KB)')

# Feasible region shading
ax.fill_between([0, 30], [0, 0], [2048, 2048], alpha=0.05, color='green')

ax.set_xlabel('Total Flash (KB)')
ax.set_ylabel('Static SRAM (B)')
ax.set_title('Feasible Architecture Region (marker size = mean accuracy)')
ax.set_xlim(0, 40)
ax.set_ylim(400, 2200)
ax.legend(loc='upper right')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig6_feasible_region_sram_flash.png'))
plt.close()
print('fig6 done')

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 7 — Pipeline bottleneck (pie chart)
# ══════════════════════════════════════════════════════════════════════════════
lat = read_csv(os.path.join(RESULTS, 'dataset_i_latency.csv'))
stages = []
times = []
for r in lat:
    if r['time_ms'] and r['stage'] not in ('Serial TX+RX+PC round-trip overhead',):
        stages.append(r['stage'].replace(' (OLED draw)', ''))
        times.append(float(r['time_ms']))

fig, ax = plt.subplots(figsize=(7, 5))
colors_pie = ['#F44336', '#9C27B0', '#FF9800', '#4CAF50', '#2196F3']
wedges, texts, autotexts = ax.pie(
    times, labels=stages, autopct='%1.1f%%', startangle=140,
    colors=colors_pie[:len(stages)], pctdistance=0.75
)
for t in autotexts:
    t.set_fontsize(9)
ax.set_title('System Latency Pipeline Breakdown\n(Camera -> MediaPipe -> Feature -> MCU -> OLED)')
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig7_pipeline_bottleneck.png'))
plt.close()
print('fig7 done')

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 8 — Stack usage across architectures
# ══════════════════════════════════════════════════════════════════════════════
mem = read_csv(os.path.join(RESULTS, 'dataset_e_memory.csv'))
arch_mem = [r for r in mem if r['metric'] == 'stack_peak_measured' and r['variant'] in
            ('small1', 'small2', 'large1', 'large2')]
arch_names = [r['variant'] for r in arch_mem]
stack_vals = [float(r['bytes']) for r in arch_mem]

fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(arch_names, stack_vals, color=[COLORS.get(a, '#333') for a in arch_names],
              edgecolor='black', linewidth=0.5)
for bar, v in zip(bars, stack_vals):
    ax.text(bar.get_x() + bar.get_width()/2, v + 1, f'{v:.0f} B', ha='center', va='bottom', fontsize=9)
ax.axhline(y=2048, color='red', linestyle='--', linewidth=1, alpha=0.7, label='Total SRAM (2,048 B)')
ax.set_ylabel('Peak Stack Usage (B)')
ax.set_title('Stack Usage Across Architectures (stack painting, measured)')
ax.set_ylim(0, 2200)
ax.legend()
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig8_stack_usage.png'))
plt.close()
print('fig8 done')

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 9 — Architecture/data-flow diagram
# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(12, 4))
ax.set_xlim(0, 12)
ax.set_ylim(0, 4)
ax.axis('off')
ax.set_title('System Architecture: Host-Assisted Perception + On-MCU Classification', fontsize=12, pad=10)

boxes = [
    (0.5, 1.5, 2, 1.5, '#FFCDD2', 'Camera\n(YUYV/RGB)'),
    (3, 1.5, 2, 1.5, '#E1BEE7', 'MediaPipe\n(Pose/Holistic)'),
    (5.5, 1.5, 2, 1.5, '#C8E6C9', 'Feature Extraction\n(42 landmarks)'),
    (8, 1.5, 2, 1.5, '#BBDEFB', 'Arduino Nano\n(ATmega328P)'),
    (10.5, 1.5, 1.2, 1.5, '#FFF9C4', 'OLED\n(SH1106)'),
]

for x, y, w, h, color, label in boxes:
    rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.1',
                                     facecolor=color, edgecolor='black', linewidth=1.5)
    ax.add_patch(rect)
    ax.text(x + w/2, y + h/2, label, ha='center', va='center', fontsize=9, fontweight='bold')

# Arrows
for i in range(len(boxes) - 1):
    x1 = boxes[i][0] + boxes[i][2]
    x2 = boxes[i+1][0]
    y = boxes[i][1] + boxes[i][3]/2
    ax.annotate('', xy=(x2, y), xytext=(x1, y),
                arrowprops=dict(arrowstyle='->', color='black', lw=1.5))

# Labels below
labels_below = [
    (1.5, 0.8, '32.68 ms'),
    (4, 0.8, '24.29 ms'),
    (6.5, 0.8, '0.17 ms'),
    (9, 0.8, '10.70 ms'),
    (11.1, 0.8, '65.86 ms'),
]
for x, y, label in labels_below:
    ax.text(x, y, label, ha='center', va='center', fontsize=8, color='#555', style='italic')

# Serial link annotation
ax.annotate('Serial\n(115200 baud)', xy=(8, 2.8), xytext=(6.8, 3.3),
            fontsize=7, color='#666', ha='center',
            arrowprops=dict(arrowstyle='->', color='#666', lw=0.8))

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig9_architecture_dataflow.png'))
plt.close()
print('fig9 done')

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 10 — Flash/SRAM memory map (stacked horizontal bar)
# ══════════════════════════════════════════════════════════════════════════════
variants_for_mem = ['small1', 'small2', 'int16', 'large1', 'large2', 'float32', 'int8']
mem_components = ['global_sram_total', 'activation_sram', 'serial_buffer']

# Build data
data = {}
for v in variants_for_mem:
    # memory CSV names this variant 'float', not 'float32'
    mv = 'float' if v == 'float32' else v
    vrows = [r for r in mem if r['variant'] == mv]
    flash_total = float(next((r['bytes'] for r in vrows if r['metric'] == 'flash_total'), 0))
    static = float(next((r['bytes'] for r in vrows if r['metric'] == 'global_sram_total'), 0))
    activation = float(next((r['bytes'] for r in vrows if r['metric'] == 'activation_sram'), 0))
    serial = float(next((r['bytes'] for r in vrows if r['metric'] == 'serial_buffer'), 0))
    free_ram = float(next((r['bytes'] for r in vrows if r['metric'] in ('free_sram', 'free_sram_probe_min')), 0))
    data[v] = {'flash': flash_total, 'static': static, 'activation': activation,
               'serial': serial, 'free': free_ram}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Left: SRAM breakdown
y_pos = np.arange(len(variants_for_mem))
sram_static = [data[v]['static'] for v in variants_for_mem]
sram_free = [data[v]['free'] for v in variants_for_mem]

ax1.barh(y_pos, sram_static, color='#1565C0', label='Static SRAM', edgecolor='black', linewidth=0.5)
ax1.barh(y_pos, sram_free, left=sram_static, color='#90CAF9', label='Free RAM', edgecolor='black', linewidth=0.5)
ax1.axvline(x=2048, color='red', linestyle='--', linewidth=1.5, label='2,048 B limit')
ax1.set_yticks(y_pos)
ax1.set_yticklabels(variants_for_mem)
ax1.set_xlabel('SRAM (B)')
ax1.set_title('SRAM Budget Breakdown')
ax1.legend(loc='lower right')
ax1.set_xlim(0, 2200)
ax1.grid(axis='x', alpha=0.3)

# Right: Flash breakdown
flash_sketch = [data[v]['flash'] for v in variants_for_mem]
ax2.barh(y_pos, flash_sketch, color='#FF9800', edgecolor='black', linewidth=0.5)
ax2.axvline(x=30720, color='red', linestyle='--', linewidth=1.5, label='30,720 B limit')
for i, v in enumerate(variants_for_mem):
    ax2.text(flash_sketch[i] + 200, i, f'{flash_sketch[i]/1024:.1f} KB', va='center', fontsize=8)
ax2.set_yticks(y_pos)
ax2.set_yticklabels(variants_for_mem)
ax2.set_xlabel('Flash (B)')
ax2.set_title('Flash Usage')
ax2.legend(loc='lower right')
ax2.set_xlim(0, 35000)
ax2.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig10_memory_map.png'))
plt.close()
print('fig10 done')

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 13 — Accuracy + latency vs parameter count (dual y-axis)
# ══════════════════════════════════════════════════════════════════════════════
scaling = read_csv(os.path.join(RESULTS, 'dataset_c_scaling.csv'))
sc_params = [int(r['params']) for r in scaling]
sc_archs = [r['arch'] for r in scaling]
sc_acc = [float(r['accuracy_mean']) for r in scaling]
sc_sd = [float(r['accuracy_sd']) for r in scaling]
sc_lat = [float(r['infer_us']) / 1000 for r in scaling]

fig, ax1 = plt.subplots(figsize=(9, 5))
ax1.errorbar(sc_params, sc_acc, yerr=sc_sd, fmt='o-', color='#1565C0', linewidth=1.5,
             markersize=6, label='Accuracy (5-seed mean ± SD)',
             ecolor='#0D47A1', elinewidth=1, capsize=3)
for x, y, s, a in zip(sc_params, sc_acc, sc_sd, sc_archs):
    # 'current' labels collide with its latency label — push apart
    off = (6, 14) if a == 'current' else (6, 4)
    ax1.annotate(f'{a} ({y:.3f}±{s:.3f})', (x, y), textcoords='offset points', xytext=off, fontsize=8)
ax1.set_xlabel('Parameter Count')
ax1.set_ylabel('Test Accuracy', color='#1565C0')
ax1.tick_params(axis='y', labelcolor='#1565C0')
ax1.set_xticks(sc_params)
ax1.set_xticklabels([f'{p}' for p in sc_params], rotation=20, ha='right')
ax1.grid(True, alpha=0.3)
ax1.set_ylim(0.15, 1.0)
ax1.set_xlim(0, 6000)

ax2 = ax1.twinx()
ax2.plot(sc_params, sc_lat, 's--', color='#FF9800', linewidth=1.5, markersize=6, label='Latency')
for x, y, a in zip(sc_params, sc_lat, sc_archs):
    off = (6, -22) if a == 'current' else (6, -12)
    ax2.annotate(f'{y:.1f} ms', (x, y), textcoords='offset points', xytext=off, fontsize=8, color='#E65100')
ax2.set_ylabel('Inference Latency (ms)', color='#E65100')
ax2.tick_params(axis='y', labelcolor='#E65100')
ax2.set_ylim(0, max(sc_lat) * 1.25)

ax1.set_title('Accuracy + Latency vs Parameter Count — 5 Topologies')
fig.tight_layout()
plt.savefig(os.path.join(OUT, 'scaling_topology.png'))
plt.close()
print('scaling_topology done')

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 14 — Conventional vs layer-streamed dataflow (side-by-side)
# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(12, 6))
ax.set_xlim(0, 12)
ax.set_ylim(0, 7)
ax.axis('off')
ax.set_title('Weight-Read Path: Conventional vs Layer-Streamed', fontsize=12, pad=10)

MONO = 'DejaVu Sans Mono'

def flow_box(x, y, w, h, color, lines, mono_idx=None):
    rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.08',
                                   facecolor=color, edgecolor='black', linewidth=1.2)
    ax.add_patch(rect)
    n = len(lines)
    for i, line in enumerate(lines):
        yy = y + h/2 + (n - 1) * 0.22 - i * 0.44
        kw = dict(ha='center', va='center', fontsize=8.5)
        if mono_idx is not None and i in mono_idx:
            kw.update(family=MONO, fontsize=8, fontweight='bold')
        else:
            kw.update(fontweight='bold' if i == 0 else 'normal')
        ax.text(x + w/2, yy, line, **kw)

def varrow(x, y1, y2, label=None):
    ax.annotate('', xy=(x, y2), xytext=(x, y1),
                arrowprops=dict(arrowstyle='->', color='black', lw=1.5))
    if label:
        ax.text(x + 0.12, (y1 + y2)/2, label, fontsize=7, color='#555',
                va='center', style='italic')

# --- Left: conventional ---
LX, LW = 0.5, 4.8
ax.text(LX + LW/2, 6.4, 'Conventional (baseline)', ha='center', fontsize=11,
        fontweight='bold', color='#B71C1C')
flow_box(LX, 5.0, LW, 1.0, '#EEEEEE', ['PROGMEM weights (flash)'])
varrow(LX + LW/2, 4.9, 4.6)
# SRAM box oversized + red to visualize overflow vs 2048 B budget
flow_box(LX, 3.5, LW, 1.0, '#FFCDD2', ['memcpy_P(wbuf, W, sizeof(W))', 'SRAM buffer: 1,344-6,400 B'], mono_idx={0})
varrow(LX + LW/2, 3.35, 3.05, 'buffer full layer first')
flow_box(LX, 2.0, LW, 1.0, '#FFEBEE', ['MAC reads hit SRAM', '2-cycle loads'])
varrow(LX + LW/2, 1.9, 1.6)
flow_box(LX, 0.5, LW, 1.0, '#B71C1C', ['INFEASIBLE', '42 B headroom: crash / compiler-rejected'])
ax.text(LX + LW/2, 0.15, 'vs 2,048 B SRAM total', ha='center', fontsize=7,
        color='#B71C1C', style='italic')

# --- Right: streamed ---
RX, RW = 6.7, 4.8
ax.text(RX + RW/2, 6.4, 'Layer-streamed (deployed)', ha='center', fontsize=11,
        fontweight='bold', color='#1B5E20')
flow_box(RX, 5.0, RW, 1.0, '#EEEEEE', ['PROGMEM weights (flash)'])
varrow(RX + RW/2, 4.9, 4.6)
flow_box(RX, 3.5, RW, 1.0, '#C8E6C9', ['pgm_read_word(&W[...]) per MAC', 'weight SRAM: 0 B'], mono_idx={0})
varrow(RX + RW/2, 3.35, 3.05, 'one weight at a time')
flow_box(RX, 2.0, RW, 1.0, '#E8F5E9', ['int32 accumulate, neuron by neuron', 'LPM reads (3-cycle class)'])
varrow(RX + RW/2, 1.9, 1.6)
flow_box(RX, 0.5, RW, 1.0, '#1B5E20', ['DEPLOYED', '950-1,370 B free - 4.88-25.71 ms'])
ax.text(RX + RW/2, 0.15, 'fastest of the three staging strategies tested', ha='center',
        fontsize=7, color='#1B5E20', style='italic')

# Divider
ax.plot([6.1, 6.1], [0.3, 6.0], color='#999', linewidth=1, linestyle='--', alpha=0.7)

fig.tight_layout()
plt.savefig(os.path.join(OUT, 'streaming_diagram.png'))
plt.close()
print('streaming_diagram done')

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 15 — Merged accuracy Pareto (latency + flash side-by-side)
# ══════════════════════════════════════════════════════════════════════════════
pareto_m = read_csv(os.path.join(RESULTS, 'dataset_j_pareto.csv'))

fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 5))
for row in pareto_m:
    v = row['variant']
    acc, sd = _pmean(row), _psd(row)
    lat = float(row['latency_ms'])
    # flash_sketch is the whole compiled firmware and already contains the model
    # arrays; adding flash_model would double-count them (see tab:pareto).
    flash = float(row['flash_sketch']) / 1024
    c = COLORS.get(v, '#333')
    err = dict(yerr=sd if sd else None, ecolor='black', elinewidth=1, capsize=3)
    for _ax, _x in ((axL, lat), (axR, flash)):
        _ax.errorbar(_x, acc, fmt='o', ms=7, c=c, zorder=5,
                     markeredgecolor='black', markeredgewidth=0.5, **err)
        _ax.annotate(v, (_x, acc), textcoords='offset points', xytext=(6, 4), fontsize=8)

fx, fy = _front(pareto_m, lambda r: float(r['latency_ms']))
axL.plot(fx, fy, 'r--', alpha=0.5, linewidth=1, label='Pareto front (means)')
axL.set_xlabel('Inference Latency (ms)')
axL.set_ylabel('Test Accuracy (5-seed mean ± SD)')
axL.set_title('Accuracy vs Latency')
axL.set_xlim(0, 55)
axL.set_ylim(0.55, 1.0)
axL.legend()
axL.grid(True, alpha=0.3)

fx, fy = _front(pareto_m, lambda r: float(r['flash_sketch']) / 1024)
axR.plot(fx, fy, 'r--', alpha=0.5, linewidth=1, label='Pareto front (means)')
axR.set_xlabel('Total Flash (KB)')
axR.set_title('Accuracy vs Flash')
axR.set_xlim(0, 40)
axR.set_ylim(0.55, 1.0)
axR.legend()
axR.grid(True, alpha=0.3)

fig.suptitle('Accuracy Pareto Frontiers', fontsize=12)
fig.tight_layout()
plt.savefig(os.path.join(OUT, 'fig_pareto_merged.png'))
plt.close()
print('fig_pareto_merged done')

print(f'\nAll 10 figures saved to {OUT}')
