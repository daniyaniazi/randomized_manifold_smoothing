"""Plot the saved single-run classification and segmentation summaries."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

parser = argparse.ArgumentParser()
parser.add_argument('--output-root', type=Path, default=Path('output'))
parser.add_argument('--save', type=Path, default=Path('docs/images/certified_accuracy.png'))
args = parser.parse_args()
specs = [
    ('CelebA', 'Image classification', 'smile_classification/celeba/certify', 'certified_accuracy'),
    ('CelebA-HQ', 'Image classification', 'smile_classification/celebahq/certify', 'certified_accuracy'),
    ('CelebAMask-HQ', 'Semantic segmentation', 'segmentation/celebamaskhq/certify', 'mean_certified_pixel_acc'),
]
methods = [('pixel_isotropic', 'Isotropic', '#526d91', 'o'),
           ('pixel_manifold', 'Manifold', '#8054a8', '^')]
fig, axes = plt.subplots(1, 3, figsize=(12.2, 5.3), sharey=True)
fig.suptitle('Manifold smoothing preserves certified accuracy as noise increases',
             fontsize=16, fontweight='bold', color='#1f2937', y=.97)
fig.text(.5, .885, 'Local PCA-shaped perturbations compared with ambient isotropic noise',
         ha='center', color='#536174', fontsize=10)
fig.legend(handles=[Line2D([0], [0], color=c, marker=m, linewidth=2, markersize=6, label=l)
                    for _, l, c, m in methods],
           loc='upper center', bbox_to_anchor=(.5, .845), ncol=2, frameon=False, fontsize=10)

for ax, (title, task, folder, metric) in zip(axes, specs):
    at_half = {}
    for mode, label, color, marker in methods:
        rows = []
        for path in (args.output_root / folder / mode).glob('sigma_*/metrics.json'):
            data = json.loads(path.read_text())
            sigma = data.get('smoothing', {}).get('sigma')
            if sigma is not None and 0 <= sigma <= 1 and metric in data:
                rows.append((float(sigma), 100 * float(data[metric])))
        if not rows:
            raise SystemExit(f'No {metric} results in {args.output_root / folder / mode}')
        rows.sort()
        ax.plot(*zip(*rows), color=color, marker=marker, markersize=3.1,
                linewidth=1.8, zorder=2)
        at_half[label] = next((y for x, y in rows if abs(x - .5) < 1e-8), None)
    ax.set_title(f'{title}\n{task}', fontsize=11, fontweight='bold', color='#263348', pad=12)
    ax.set_xlabel(r'Noise scale $\sigma$', labelpad=7)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 103)
    ax.set_xticks([0, .25, .5, .75, 1])
    ax.grid(axis='y', color='#e5e9ef', linewidth=.8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_axisbelow(True)
    if all(v is not None for v in at_half.values()):
        iso, mani = at_half['Isotropic'], at_half['Manifold']
        ax.axvline(.5, color='#c6ccd6', linestyle=':', linewidth=1, zorder=0)
        ax.scatter([.5, .5], [iso, mani], s=40, color=['#526d91', '#8054a8'],
                   edgecolor='white', linewidth=.8, zorder=4)
        ax.text(.5, .08, f'At σ = 0.5\n{iso:.1f}%  →  {mani:.1f}%',
                transform=ax.transAxes, ha='center', va='bottom', fontsize=9,
                color='#263348', bbox=dict(boxstyle='round,pad=.4', facecolor='#f4f6fa', edgecolor='none'))
axes[0].set_ylabel('Certified accuracy (%)', labelpad=8)
fig.text(.5, .015, 'Classification: certified accuracy  •  Segmentation: certified pixel accuracy',
         ha='center', color='#687487', fontsize=8.5)
fig.subplots_adjust(left=.07, right=.985, bottom=.15, top=.68, wspace=.12)
args.save.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(args.save, dpi=180, bbox_inches='tight', facecolor='white')
print(f'Saved {args.save}')
