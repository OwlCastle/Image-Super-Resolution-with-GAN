import csv
import json
import random
import re
import shutil
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import VGG19_Weights, vgg19

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUT = ROOT / 'results'
CHECKPOINTS = ROOT / 'checkpoints'
BATCH = 16
PATCH = 96
RUNS = [('x4_baseline', 4, 0, 100), ('x2', 2, 0, 100),
        ('x3', 3, 0, 100), ('x4_pretrained', 4, 8, 100)]
COUNTS = {'Set5': 5, 'Set14': 14, 'B100': 100, 'Urban100': 100}


def unpack(search_root):
    archives = list(search_root.rglob('*.zip'))
    names = ['DIV2K_train_HR', 'DIV2K_train_LR_bicubic_X4',
             'DIV2K_valid_HR', 'DIV2K_valid_LR_bicubic_X4', 'benchmark']
    for name in names:
        folder = DATA / name
        if (folder / '.complete').exists():
            continue
        matches = [p for p in archives if p.stem.casefold() == name.casefold()]
        if len(matches) != 1:
            raise RuntimeError(f'Expected one {name}.zip under {search_root}, found {matches}')
        print(f'Extracting {matches[0]}', flush=True)
        with zipfile.ZipFile(matches[0]) as archive:
            archive.extractall(folder)
        (folder / '.complete').touch()


def images(folder):
    return sorted(p for p in folder.rglob('*')
                  if p.suffix.lower() in {'.png', '.bmp', '.jpg', '.jpeg'}
                  and not any(part.startswith(('.', '__MACOSX')) for part in p.relative_to(folder).parts))


def pair(hr, lr, expected, scale=4):
    def key(path):
        return re.sub(rf'x{scale}$', '', path.stem.casefold())
    indexed = {key(path): path for path in lr}
    if len(hr) != expected or len(lr) != expected or len(indexed) != expected:
        raise ValueError(f'Expected {expected} HR/LR pairs, found HR={len(hr)}, LR={len(lr)}')
    return [(path, indexed[key(path)]) for path in hr]


def benchmark_pairs(name):
    benchmark_root = DATA / 'benchmark'
    matches = [
        path for path in benchmark_root.rglob(name)
        if path.is_dir()
        and not any(part.startswith(('.', '__MACOSX'))
                    for part in path.relative_to(benchmark_root).parts)
    ]
    if len(matches) != 1:
        raise ValueError(f'Expected a single benchmark folder for {name}: {matches}')
    root = matches[0]
    hr = images(root / 'HR')
    lr = [p for p in images(root) if any(x.lower() == 'x4'
          for x in p.relative_to(root).parts[:-1]) ]
    bicubic = [p for p in lr if 'bicubic' in str(p.relative_to(root)).lower()]
    return pair(hr, bicubic or lr, COUNTS[name])


def rgb(path):
    array = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if array is None:
        raise ValueError(f'Cannot decode {path}')
    return cv2.cvtColor(array, cv2.COLOR_BGR2RGB)


def read_pair(hr_path, lr_path, scale):
    hr = rgb(hr_path)
    if lr_path is None:
        h, w = hr.shape[:2]
        hr = hr[:h - h % scale, :w - w % scale]
        lr = cv2.resize(hr, (w // scale, h // scale), interpolation=cv2.INTER_CUBIC)
    else:
        lr = rgb(lr_path)
        h, w = (size * scale for size in lr.shape[:2])
        if not (abs(hr.shape[0] - h) < scale and abs(hr.shape[1] - w) < scale):
            raise ValueError(f'Shape mismatch: {hr_path} {hr.shape}, {lr_path} {lr.shape}')
        hr = hr[:h, :w]
    return hr, lr


def tensor(array):
    return torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1))).float() / 255


class Patches(Dataset):
    def __init__(self, pairs, scale):
        self.pairs = pairs
        self.scale = scale

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        s = self.scale
        hr, lr = read_pair(*self.pairs[index], s)
        size = PATCH // s
        y = random.randint(0, lr.shape[0] - size)
        x = random.randint(0, lr.shape[1] - size)
        lr = lr[y:y + size, x:x + size]
        hr = hr[s*y:s*y + PATCH, s*x:s*x + PATCH]
        if random.random() < 0.5:
            lr, hr = lr[:, ::-1], hr[:, ::-1]
        if random.random() < 0.5:
            lr, hr = lr[::-1], hr[::-1]
        return tensor(lr), tensor(hr)


def conv(cin, cout, k=3, stride=1):
    return nn.Conv2d(cin, cout, k, stride, k // 2)


class Residual(nn.Sequential):
    def __init__(self):
        super().__init__(conv(64, 64), nn.BatchNorm2d(64), nn.PReLU(64),
                         conv(64, 64), nn.BatchNorm2d(64))

    def forward(self, x):
        return x + super().forward(x)


class Generator(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.head = nn.Sequential(conv(3, 64, 9), nn.PReLU(64))
        self.body = nn.Sequential(*(Residual() for _ in range(16)),
                                  conv(64, 64), nn.BatchNorm2d(64))
        self.up = nn.Sequential(*(layer for factor in ([2, 2] if scale == 4 else [scale])
                                  for layer in (conv(64, 64 * factor**2),
                                                nn.PixelShuffle(factor), nn.PReLU(64))),
                                conv(64, 3, 9), nn.Tanh())

    def forward(self, x):
        features = self.head(x)
        return (self.up(features + self.body(features)) + 1) / 2


def discriminator():
    layers = [conv(3, 64), nn.LeakyReLU(0.2)]
    cin = 64
    for cout, stride in [(64, 2), (128, 1), (128, 2), (256, 1),
                         (256, 2), (512, 1), (512, 2)]:
        layers.extend((conv(cin, cout, stride=stride), nn.BatchNorm2d(cout),
                       nn.LeakyReLU(0.2)))
        cin = cout
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(512 * 6 * 6, 1024),
                         nn.LeakyReLU(0.2), nn.Linear(1024, 1))


def save_checkpoint(path, state):
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def fit(name, scale, warmup, epochs, pairs, vgg):
    random.seed(7)
    torch.manual_seed(7)
    generator = Generator(scale).cuda()
    judge = discriminator().cuda()
    go = torch.optim.Adam(generator.parameters(), lr=1e-4)
    do = torch.optim.Adam(judge.parameters(), lr=1e-4)
    path = CHECKPOINTS / f'{name}.pt'
    history = []
    if path.exists():
        state = torch.load(path, map_location='cpu', weights_only=True)
        generator.load_state_dict(state['g'])
        judge.load_state_dict(state['d'])
        go.load_state_dict(state['go'])
        do.load_state_dict(state['do'])
        history = state['history']
        del state

    loader = DataLoader(Patches(pairs, scale), batch_size=BATCH, shuffle=True,
                        num_workers=4, pin_memory=True)
    mse = nn.MSELoss()
    bce = nn.BCEWithLogitsLoss()
    mean = torch.tensor([.485, .456, .406], device='cuda')[None, :, None, None]
    std = torch.tensor([.229, .224, .225], device='cuda')[None, :, None, None]

    for epoch in range(len(history), epochs):
        torch.manual_seed(7 + epoch)
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        pretrain = epoch < warmup
        totals = torch.zeros(4, device='cuda')
        for step, (lr, hr) in enumerate(loader, 1):
            lr, hr = lr.cuda(non_blocking=True), hr.cuda(non_blocking=True)
            go.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                sr = generator(lr)
                if pretrain:
                    content = loss_g = mse(sr, hr)
                    loss_d = adv = torch.zeros((), device='cuda')
                else:
                    judge.train().requires_grad_(True)
                    do.zero_grad(set_to_none=True)
                    logits = judge(torch.cat((hr, sr.detach()), dim=0))
                    real, fake = logits.chunk(2)
                    loss_d = (bce(real, torch.ones_like(real)) +
                              bce(fake, torch.zeros_like(fake))) / 2

            if not pretrain:
                loss_d.backward()
                do.step()
                judge.eval().requires_grad_(False)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    fake = judge(sr)
                    adv = bce(fake, torch.ones_like(fake))
                    with torch.no_grad():
                        target = vgg((hr - mean) / std)
                    content = mse(vgg((sr - mean) / std), target)
                    loss_g = content + 1e-3 * adv

            loss_g.backward()
            go.step()
            totals += torch.stack((loss_g.detach(), loss_d.detach(), content.detach(), adv.detach()))
            if step == 1 or step % 25 == 0:
                if not torch.isfinite(totals).all():
                    raise FloatingPointError(f'{name} epoch {epoch+1} step {step}')
                print(f'{name} {epoch+1}/{epochs} step {step}/{len(loader)}', flush=True)

        losses = (totals / len(loader)).tolist()
        if not np.isfinite(losses).all():
            raise FloatingPointError(f'{name} epoch {epoch+1}')
        row = dict(epoch=epoch+1, phase='MSE' if pretrain else 'GAN',
                   generator=losses[0], discriminator=losses[1], content=losses[2],
                   adversarial=losses[3], seconds=round(time.perf_counter()-started, 2),
                   peak_allocated_gib=round(torch.cuda.max_memory_allocated()/2**30, 3))
        history.append(row)
        save_checkpoint(path, dict(g=generator.state_dict(), d=judge.state_dict(),
                                   go=go.state_dict(), do=do.state_dict(), history=history))
        print(name, row, flush=True)
    write_csv(OUT / f'{name}_training.csv', history)
    return generator.eval()


def write_csv(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def infer(generator, lr, scale):
    # Overlap exceeds the generator's receptive-field radius in LR pixels.
    output = np.empty((lr.shape[0]*scale, lr.shape[1]*scale, 3), dtype=np.uint8)
    h, w = lr.shape[:2]
    for y in range(0, h, 256):
        for x in range(0, w, 256):
            y1, x1 = min(y+256, h), min(x+256, w)
            top, left = max(0, y-40), max(0, x-40)
            patch = lr[top:min(h,y1+40), left:min(w,x1+40)]
            sr = generator(tensor(patch)[None].cuda())[0]
            rows = slice((y-top)*scale, (y1-top)*scale)
            cols = slice((x-left)*scale, (x1-left)*scale)
            pixels = sr[:, rows, cols].mul(255).round().clamp(0, 255)
            output[y*scale:y1*scale, x*scale:x1*scale] = pixels.byte().permute(1, 2, 0).cpu().numpy()
    return output


def luminance(rgb_image, border):
    return (rgb_image[border:-border, border:-border] @
            (np.array([65.481, 128.553, 24.966])/255) + 16)


def write_image(path, array):
    if not cv2.imwrite(str(path), cv2.cvtColor(array, cv2.COLOR_RGB2BGR)):
        raise OSError(f'Could not write {path}')


def evaluate(name, generator, scale, datasets):
    rows, summary = [], []
    for dataset, pairs in datasets.items():
        group = []
        for hr_path, lr_path in pairs:
            hr, lr = read_pair(hr_path, lr_path, scale)
            sr = infer(generator, lr, scale)[:hr.shape[0], :hr.shape[1]]
            ref, estimate = luminance(hr, scale), luminance(sr, scale)
            row = dict(run=name, dataset=dataset, image=hr_path.name,
                       psnr=peak_signal_noise_ratio(ref, estimate, data_range=255),
                       ssim=structural_similarity(ref, estimate, data_range=255,
                                                  gaussian_weights=True, sigma=1.5,
                                                  use_sample_covariance=False))
            rows.append(row)
            group.append(row)
            if dataset == 'Set5':
                folder = OUT / name / 'Set5'
                folder.mkdir(parents=True, exist_ok=True)
                bicubic = cv2.resize(lr, (lr.shape[1] * scale, lr.shape[0] * scale),
                                     interpolation=cv2.INTER_CUBIC)[:hr.shape[0], :hr.shape[1]]
                write_image(folder / f'{hr_path.stem}_SR.png', sr)
                # Panel order: bicubic | generated | ground truth.
                write_image(folder / f'{hr_path.stem}_comparison.png',
                            np.concatenate((bicubic, sr, hr), axis=1))
        avg = dict(run=name, dataset=dataset, images=len(group),
                   psnr=np.mean([row['psnr'] for row in group]),
                   ssim=np.mean([row['ssim'] for row in group]))
        summary.append(avg)
        print(avg, flush=True)
    write_csv(OUT / f'{name}_per_image.csv', rows)
    return summary


def main(search_root):
    if not torch.cuda.is_available():
        raise RuntimeError('Select a RunPod PyTorch GPU instance.')
    print(f'GPU: {torch.cuda.get_device_name()}', flush=True)
    cv2.setNumThreads(0)
    torch.set_float32_matmul_precision('high')
    OUT.mkdir(exist_ok=True)
    CHECKPOINTS.mkdir(exist_ok=True)
    unpack(search_root)
    train = images(DATA / 'DIV2K_train_HR')
    valid = images(DATA / 'DIV2K_valid_HR')
    train4 = pair(train, images(DATA / 'DIV2K_train_LR_bicubic_X4'), 800)
    valid4 = pair(valid, images(DATA / 'DIV2K_valid_LR_bicubic_X4'), 100)
    benchmark = {name: benchmark_pairs(name) for name in COUNTS}
    for pairs in [train4, valid4, *benchmark.values()]:
        read_pair(*pairs[0], 4)

    config = dict(runs=RUNS, batch_size=BATCH, hr_patch=PATCH, seed=7,
                  learning_rate=1e-4, adversarial_weight=1e-3,
                  vgg_feature='relu3_4', gpu=torch.cuda.get_device_name(),
                  torch_version=torch.__version__, crop_border='scale',
                  metric='BT.601 Y; PSNR 255; Gaussian SSIM 11x11',
                  set5_panel_order=['bicubic', 'SRGAN', 'ground truth'])
    (OUT / 'config.json').write_text(json.dumps(config, indent=2))
    vgg = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features[:18].eval().requires_grad_(False).cuda()
    summary = []
    for name, scale, warmup, epochs in RUNS:
        training = train4 if scale == 4 else [(path, None) for path in train]
        datasets = ({'DIV2K_valid': valid4, **benchmark} if scale == 4 else
                    {'DIV2K_valid': [(path, None) for path in valid]})
        generator = fit(name, scale, warmup, epochs, training, vgg)
        summary.extend(evaluate(name, generator, scale, datasets))
        del generator
        write_csv(OUT / 'metrics.csv', summary)

    archive_path = ROOT / 'result.zip'
    with zipfile.ZipFile(ROOT / 'result.tmp', 'w', zipfile.ZIP_DEFLATED) as archive:
        for filename in ['hw7.py', 'requirements.txt', 'run.sh']:
            archive.write(ROOT / filename, filename)
        for path in sorted(OUT.rglob('*')):
            if path.is_file():
                archive.write(path, path.relative_to(ROOT))
    (ROOT / 'result.tmp').replace(archive_path)
    print(f'Completed: {archive_path}', flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1] if len(sys.argv) > 1 else '/workspace').resolve())
