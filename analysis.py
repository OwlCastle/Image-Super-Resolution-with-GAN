"""Post-hoc analysis of saved results (no GPU, no retraining needed).

Reads the Set5 comparison images written by hw7.py
(results/<run>/Set5/<name>_comparison.png, panels: bicubic | SR | HR)
and the training logs (results/<run>_training.csv), then writes:

  results/analysis/set5_color_stats.csv  per-image RGB PSNR and channel statistics
  results/analysis/loss_balance.csv      generator/discriminator balance from the logs
  results/analysis/set5_grid.png         labelled Set5 comparison grid
  results/analysis/set5_zoom.png         zoomed crops for visual inspection

Note: PSNR here is computed on full RGB 8-bit images without border cropping,
so it is not directly comparable to the Y-channel numbers in metrics.csv.
It is only used to compare bicubic / baseline / pretrained on the same images.

Usage: python analysis.py [results_dir]
"""
import csv
import sys
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

RUNS = {'x4_baseline': '基础模型', 'x4_pretrained': '改进模型（MSE 预训练）'}
NAMES = ['baby', 'bird', 'butterfly', 'head', 'woman']
# (top, left, size) of the zoom window in HR pixels
ZOOM = {'baby': (150, 120, 128), 'butterfly': (60, 40, 96), 'woman': (90, 70, 96)}
ADV_WEIGHT = 1e-3


def set_cjk_font():
    for name in ['Noto Sans CJK SC', 'Noto Sans CJK JP', 'PingFang SC',
                 'Microsoft YaHei', 'SimHei', 'WenQuanYi Zen Hei']:
        if any(name == f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams['font.family'] = name
            break
    plt.rcParams['axes.unicode_minus'] = False


def split_panels(path):
    array = np.asarray(Image.open(path).convert('RGB')).astype(np.float64)
    width = array.shape[1] // 3
    return array[:, :width], array[:, width:2 * width], array[:, 2 * width:]


def psnr(x, ref):
    return 10 * np.log10(255 ** 2 / np.mean((x - ref) ** 2))


def color_stats(results):
    rows, panels = [], {}
    for name in NAMES:
        for run in RUNS:
            bicubic, sr, hr = split_panels(results / run / 'Set5' / f'{name}_comparison.png')
            panels[name, run] = sr
            panels[name, 'bicubic'], panels[name, 'hr'] = bicubic, hr
            row = dict(image=name, run=run,
                       rgb_psnr_bicubic=float(round(psnr(bicubic, hr), 2)),
                       rgb_psnr_sr=float(round(psnr(sr, hr), 2)),
                       std_sr=float(round(sr.std(), 1)), std_hr=float(round(hr.std(), 1)))
            for i, channel in enumerate('RGB'):
                row[f'mean_{channel}_sr'] = float(round(sr[..., i].mean(), 1))
                row[f'mean_{channel}_hr'] = float(round(hr[..., i].mean(), 1))
            rows.append(row)
    return rows, panels


def loss_balance(results):
    rows = []
    for run in ['x4_baseline', 'x4_pretrained', 'x2', 'x3']:
        log = list(csv.DictReader((results / f'{run}_training.csv').open()))
        gan = [r for r in log if r['phase'] == 'GAN'][-10:]
        mean = {k: np.mean([float(r[k]) for r in gan])
                for k in ['generator', 'discriminator', 'content', 'adversarial']}
        rows.append(dict(run=run,
                         d_loss_last10=float(round(mean['discriminator'], 4)),
                         adversarial_last10=float(round(mean['adversarial'], 2)),
                         content_last10=float(round(mean['content'], 3)),
                         weighted_adv_share_percent=round(
                             100 * ADV_WEIGHT * mean['adversarial'] / mean['generator'], 3)))
    return rows


def write_csv(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def show(ax, array, title=None):
    ax.imshow(np.clip(array, 0, 255).astype(np.uint8))
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title, fontsize=11)


def plot_grid(panels, out):
    columns = [('bicubic', '双三次插值'), ('x4_baseline', '基础模型'),
               ('x4_pretrained', '改进模型'), ('hr', '原图 HR')]
    fig, axes = plt.subplots(len(NAMES), 4, figsize=(10, 13))
    for r, name in enumerate(NAMES):
        for c, (key, label) in enumerate(columns):
            show(axes[r, c], panels[name, key], label if r == 0 else None)
        axes[r, 0].set_ylabel(name, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_zoom(panels, out):
    columns = [('bicubic', '双三次插值'), ('x4_baseline', '基础模型'),
               ('x4_pretrained', '改进模型'), ('hr', '原图 HR')]
    fig, axes = plt.subplots(len(ZOOM), 4, figsize=(10, 2.7 * len(ZOOM)))
    for r, (name, (top, left, size)) in enumerate(ZOOM.items()):
        for c, (key, label) in enumerate(columns):
            crop = panels[name, key][top:top + size, left:left + size]
            show(axes[r, c], crop, label if r == 0 else None)
            axes[r, c].images[0].set_interpolation('nearest')
        axes[r, 0].set_ylabel(name, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(results):
    out = results / 'analysis'
    out.mkdir(exist_ok=True)
    set_cjk_font()
    stats, panels = color_stats(results)
    write_csv(out / 'set5_color_stats.csv', stats)
    write_csv(out / 'loss_balance.csv', loss_balance(results))
    plot_grid(panels, out / 'set5_grid.png')
    plot_zoom(panels, out / 'set5_zoom.png')
    for row in stats:
        print(row)
    print(f'Written to {out}')


if __name__ == '__main__':
    main(Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent / 'results'))
