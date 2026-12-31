"""Plot the saved single-run classification and segmentation summaries."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument('--output-root', type=Path, default=Path('output'))
parser.add_argument('--save', type=Path, default=Path('docs/images/certified_accuracy.png'))
args = parser.parse_args()
specs = [
    ('CelebA', 'smile_classification/celeba/certify', 'certified_accuracy'),
    ('CelebA-HQ', 'smile_classification/celebahq/certify', 'certified_accuracy'),
    ('CelebAMask-HQ', 'segmentation/celebamaskhq/certify', 'mean_certified_pixel_acc'),
]
fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.8), sharey=True, layout='constrained')
for ax, (title, folder, metric) in zip(axes, specs):
    for mode, label, color, marker in [('pixel_isotropic', 'Isotropic', '#526d91', 'o'),
                                      ('pixel_manifold', 'Manifold', '#8054a8', '^')]:
        rows = []
        for path in (args.output_root/folder/mode).glob('sigma_*/metrics.json'):
            data = json.loads(path.read_text())
            sigma = data.get('smoothing', {}).get('sigma')
            if sigma is not None and 0 <= sigma <= 1 and metric in data:
                rows.append((float(sigma), 100*float(data[metric])))
        if not rows:
            raise SystemExit(f'No {metric} results in {args.output_root/folder/mode}')
        rows.sort()
        ax.plot(*zip(*rows), color=color, marker=marker, markersize=3.3,
                linewidth=1.8, label=label)
    ax.set_title(title, fontsize=11, fontweight='bold', pad=9)
    ax.set_xlabel(r'Noise scale $\sigma$')
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 103)
    ax.grid(axis='y', color='#e5e9ef', linewidth=.8)
    ax.spines[['top','right']].set_visible(False)
    ax.set_axisbelow(True)
axes[0].set_ylabel('Certified accuracy (%)')
axes[2].set_title('CelebAMask-HQ\n(certified pixel accuracy)', fontsize=11, fontweight='bold')
axes[0].legend(frameon=False, loc='lower left')
args.save.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(args.save, dpi=180, bbox_inches='tight', facecolor='white')
print(f'Saved {args.save}')
