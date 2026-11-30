"""Generate confusion matrix heatmaps + hidden-layer representation scatter plots."""
import sys, io, csv, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

OUT = r'experiments\results\figures'
RESULTS = r'experiments\results'
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({'figure.dpi': 200, 'savefig.bbox': 'tight', 'font.size': 10})

LABELS = ['A', 'B', 'C', 'D', 'E']
COLORS = ['#F44336', '#FF9800', '#FFEB3B', '#4CAF50', '#2196F3']


def read_csv(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 11 — Confusion matrices (3 panels)
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
precisions = ['float', 'int16', 'int8']
titles = ['FP32', 'INT16', 'INT8']

for ax, prec, title in zip(axes, precisions, titles):
    rows = read_csv(os.path.join(RESULTS, f'dataset_f_confusion_{prec}.csv'))
    cm = np.array([[int(row[lbl]) for lbl in LABELS] for row in rows])
    # Normalize by row (recall)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    im = ax.imshow(cm_norm, cmap='YlOrRd', vmin=0, vmax=1, aspect='equal')
    ax.set_xticks(range(len(LABELS)))
    ax.set_yticks(range(len(LABELS)))
    ax.set_xticklabels(LABELS)
    ax.set_yticklabels(LABELS)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(f'{title} Confusion Matrix')

    # Annotate cells
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            val = cm_norm[i, j]
            count = cm[i, j]
            color = 'white' if val > 0.5 else 'black'
            ax.text(j, i, f'{count}\n({val:.2f})', ha='center', va='center',
                    fontsize=8, color=color)

fig.colorbar(im, ax=axes, shrink=0.8, label='Recall (normalized)')
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig11_confusion_matrices.png'))
plt.close()
print('fig11 done')

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 12 — Hidden-layer representation (PCA scatter)
# ══════════════════════════════════════════════════════════════════════════════
hidden_rows = read_csv(os.path.join(RESULTS, 'dataset_h_hidden_activations.csv'))
h1_cols = [c for c in hidden_rows[0].keys() if c.startswith('h1_')]
h2_cols = [c for c in hidden_rows[0].keys() if c.startswith('h2_')]

h1 = np.array([[float(r[c]) for c in h1_cols] for r in hidden_rows])
h2 = np.array([[float(r[c]) for c in h2_cols] for r in hidden_rows])
gt = np.array([int(r['ground_truth']) for r in hidden_rows])

# PCA to 2D
pca_h1 = PCA(n_components=2).fit_transform(h1)
pca_h2 = PCA(n_components=2).fit_transform(h2)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

for lbl_idx in range(len(LABELS)):
    mask = gt == lbl_idx
    ax1.scatter(pca_h1[mask, 0], pca_h1[mask, 1], c=COLORS[lbl_idx],
                label=LABELS[lbl_idx], alpha=0.6, s=15, edgecolors='none')
    ax2.scatter(pca_h2[mask, 0], pca_h2[mask, 1], c=COLORS[lbl_idx],
                label=LABELS[lbl_idx], alpha=0.6, s=15, edgecolors='none')

ax1.set_title('Hidden Layer 1 (32-dim) PCA Projection')
ax1.set_xlabel('PC1')
ax1.set_ylabel('PC2')
ax1.legend(markerscale=2, fontsize=8)
ax1.grid(alpha=0.3)

ax2.set_title('Hidden Layer 2 (16-dim) PCA Projection')
ax2.set_xlabel('PC1')
ax2.set_ylabel('PC2')
ax2.legend(markerscale=2, fontsize=8)
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig12_hidden_representation_pca.png'))
plt.close()
print('fig12 done')

print(f'\nFigures 11-12 saved to {OUT}')
