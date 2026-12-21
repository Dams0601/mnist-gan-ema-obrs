"""Judge: compare 10 000 generated MNIST images with the 10 000 images of MNIST test.

Metrics, computed in a fixed feature space (--space):
  - FID: distance between two Gaussians fitted on the features (lower is better);
  - precision / recall: k-NN estimator of Kynkaanniemi et al. (2019), k = 3 (higher is better);
  - class balance: share of each digit (predicted by the judge CNN) and KL(shares || uniform).
Feature spaces:
  - cnn: 128-d penultimate layer of a small CNN trained once on MNIST train (eval/mnist_cnn.pth).
    Used only to evaluate, never inside the GAN or the method;
  - inception: 2048-d features of torchvision's ImageNet Inception-v3 (not the TF-FID weights, so the
    FID values are not comparable with the literature).

  python evaluate.py samples --name baseline --seed 0 --epoch 100 --space cnn   # one line in results/results.csv
  python evaluate.py --sanity --space cnn         # the judge on real images: results/sanity_checks_cnn.md
"""
import argparse
import csv
import fcntl
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import linalg
from torchvision import datasets

CLASSIFIER = 'eval/mnist_cnn.pth'  # versioned: everybody uses exactly the same judge
# columns of results/results.csv: one line = one set of 10 000 images evaluated in one feature space
FIELDS = ['name', 'seed', 'epoch', 'space', 'k', 'fid', 'precision', 'recall', 'class_kl', 'class_hist', 'acceptance',
          'samples_dir']
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ----------------------------------------------------------------------------- images

def mnist(train):
    """MNIST train or test as (N, 1, 28, 28) floats in [0, 1], and the labels."""
    root = os.getenv('DATA') or 'data'  # $DATA on Juliet, ./data elsewhere (downloaded the first time)
    ds = datasets.MNIST(root=root, train=train, download=not os.path.isdir(os.path.join(root, 'MNIST')))
    return ds.data.unsqueeze(1).float() / 255., ds.targets


def load_folder(folder):
    """The PNG files written by generate.py, as (N, 1, 28, 28) floats in [0, 1]."""
    # numeric order (0.png, 1.png, ..., 10.png) rather than alphabetical (0.png, 1.png, 10.png, ...)
    files = sorted((f for f in os.listdir(folder) if f.endswith('.png')), key=lambda f: (len(f), f))
    imgs = np.stack([np.array(Image.open(os.path.join(folder, f)).convert('L')) for f in files])
    return torch.from_numpy(imgs).unsqueeze(1).float() / 255.


def as_png(x):
    """Round x to 8 bits like a PNG file, so that real test images go through the same path as samples."""
    return (x.clamp(0, 1) * 255 + 0.5).floor() / 255.


# ----------------------------------------------------------------------------- feature spaces

class MNISTCNN(nn.Module):
    """Small CNN classifier; `features` is the 128-d layer before the last one."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        self.dropout = nn.Dropout(0.3)

    def features(self, x):
        x = (x - 0.1307) / 0.3081  # mean and std of MNIST pixels
        # two convolution + pooling blocks: 28 x 28 -> 14 x 14 -> 7 x 7, with 64 channels
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        return F.relu(self.fc1(x.flatten(1)))

    def forward(self, x):
        return self.fc2(self.dropout(self.features(x)))


def load_classifier():
    """The judge CNN; trained once (5 epochs, Adam, seed 0, ~99 % test accuracy) if the file is missing."""
    model = MNISTCNN().to(DEVICE)
    if os.path.exists(CLASSIFIER):
        model.load_state_dict(torch.load(CLASSIFIER, map_location=DEVICE, weights_only=True))
        return model.eval()
    # trained on MNIST train only: MNIST test stays the untouched reference of every evaluation
    torch.manual_seed(0)
    x, y = mnist(train=True)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(5):
        perm = torch.randperm(len(x))
        for i in range(0, len(x), 128):
            idx = perm[i:i + 128]
            loss = F.cross_entropy(model(x[idx].to(DEVICE)), y[idx].to(DEVICE))
            opt.zero_grad()
            loss.backward()
            opt.step()
    os.makedirs(os.path.dirname(CLASSIFIER), exist_ok=True)
    torch.save(model.state_dict(), CLASSIFIER)
    return model.eval()


def load_inception():
    """torchvision Inception-v3 (ImageNet weights, downloaded once) without its classifier."""
    from torchvision.models import Inception_V3_Weights, inception_v3
    model = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)
    model.fc = nn.Identity()  # drop the 1000 ImageNet classes: the 2048 values before them are the features
    return model.to(DEVICE).eval()


@torch.no_grad()
def features(x, space, cnn, inception=None, batch_size=200):
    """Features of images x in [0, 1] in the chosen space, and the digit predicted by the CNN."""
    feats, labels = [], []
    mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)
    for i in range(0, len(x), batch_size):
        xb = x[i:i + batch_size].to(DEVICE)
        f = cnn.features(xb)
        labels.append(cnn.fc2(f).argmax(1).cpu())  # the digit is always read by the CNN, whatever the space
        if space == 'inception':  # Inception expects 299 x 299 colour images: resize, copy the grey channel 3 times
            xb = F.interpolate(xb, size=(299, 299), mode='bilinear', align_corners=False).repeat(1, 3, 1, 1)
            f = inception((xb - mean) / std)
        feats.append(f.cpu())
    return torch.cat(feats).numpy(), torch.cat(labels).numpy()


# ----------------------------------------------------------------------------- metrics

def fid(real, fake):
    """||mu_r - mu_f||^2 + Tr(S_r + S_f - 2 (S_r S_f)^(1/2)) between the Gaussians of the two sets."""
    # each set of features is summarised by a Gaussian: its mean (centre) and covariance (spread);
    # the first term compares the centres, the trace term compares the spreads
    real, fake = real.astype(np.float64), fake.astype(np.float64)
    s_r, s_f = np.cov(real, rowvar=False), np.cov(fake, rowvar=False)
    covmean = linalg.sqrtm(s_r @ s_f)  # matrix square root
    covmean = covmean[0] if isinstance(covmean, tuple) else covmean  # tuple in some scipy versions
    return float(((real.mean(0) - fake.mean(0)) ** 2).sum() + np.trace(s_r + s_f - 2 * covmean.real))


def knn_radius(f, k):
    """Distance of each point to its k-th nearest neighbour in its own set."""
    # k + 1: the closest point to a point is itself (distance 0). Computed 1000 rows at a time to save memory.
    return torch.cat([torch.cdist(f[i:i + 1000], f).kthvalue(k + 1, dim=1).values for i in range(0, len(f), 1000)])


def share_inside(query, centers, k):
    """Share of the query points that fall in at least one ball B(center, distance to its k-th neighbour)."""
    radius = knn_radius(centers, k)
    # (distance from query i to center j) <= (radius of ball j): is query i inside ball j? any(1): inside one ball
    inside = [(torch.cdist(query[i:i + 1000], centers) <= radius[None]).any(1) for i in range(0, len(query), 1000)]
    return torch.cat(inside).float().mean().item()


def precision_recall(real, fake, k=3):
    """precision: generated images inside the real manifold; recall: real images inside the generated one."""
    real, fake = torch.from_numpy(real).float().to(DEVICE), torch.from_numpy(fake).float().to(DEVICE)
    # precision: balls around the real images, generated images counted; recall: the other way round
    return share_inside(fake, real, k), share_inside(real, fake, k)


def class_balance(labels):
    """Share of each digit and KL(shares || uniform), 0 when every digit is 10 %."""
    hist = np.bincount(labels, minlength=10) / len(labels)
    # KL = sum_d h_d log(h_d / 0.1); a missing digit (h_d = 0) adds nothing (0 log 0 = 0)
    return hist, float(sum(h * np.log(10 * h) for h in hist if h > 0))


class Judge:
    """Loads the networks and the features of MNIST test once, then scores any set of images."""

    def __init__(self, space='cnn'):
        self.space = space
        self.cnn = load_classifier()
        self.inception = load_inception() if space == 'inception' else None
        cache = f'eval/ref_test_{space}.npy'  # features of MNIST test, computed once
        if not os.path.exists(cache):
            # written under another name, then renamed in one step: a job started at the same time never
            # reads a half-written file
            tmp = f'{cache}.{os.getpid()}.npy'
            np.save(tmp, self.features(as_png(mnist(train=False)[0]))[0])
            os.replace(tmp, cache)
        self.real = np.load(cache)

    def features(self, x):
        return features(x, self.space, self.cnn, self.inception)

    def __call__(self, x, k=3):
        fake, labels = self.features(x)
        precision, recall = precision_recall(self.real, fake, k)
        hist, kl = class_balance(labels)
        return dict(space=self.space, k=k, fid=fid(self.real, fake), precision=precision, recall=recall,
                    class_kl=kl, class_hist=';'.join(f'{h:.4f}' for h in hist))


def save_row(row, path='results/results.csv'):
    """Append one line to results/results.csv (locked: several Slurm jobs may write at the same time)."""
    with open(path, 'a', newline='') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction='ignore')
        if f.tell() == 0:
            w.writeheader()
        w.writerow(row)


# ----------------------------------------------------------------------------- sanity checks

def sanity_checks(space):
    """The judge on real images, where the right answer is known: MNIST train (should be close to
    MNIST test), digits 0-4 only (recall should halve), Gaussian noise (quality should drop), and
    k = 3, 5, 10 on two independent draws (stability of the estimator)."""
    x, y = mnist(train=True)
    rng = np.random.RandomState(0)  # fixed draws: the table is reproducible
    draw = lambda mask: x[rng.choice(np.flatnonzero(mask), 10000, replace=False)]  # 10 000 images among `mask`
    a, b = draw(np.ones(len(y), bool)), draw(np.ones(len(y), bool))
    sets = {'train (draw A)': a, 'train (draw B)': b, 'digits 0-4': draw(y.numpy() <= 4)}
    for sigma in (0.1, 0.3, 0.5):
        noise = torch.randn(a.shape, generator=torch.Generator().manual_seed(int(sigma * 10)))
        sets[f'noise sigma={sigma}'] = a + sigma * noise

    judge = Judge(space)
    lines = [f'# Sanity checks of the judge ({space} space), against MNIST test', '',
             '| images | k | FID | precision | recall | class KL |', '|---|---|---|---|---|---|']
    for name, imgs in sets.items():
        for k in ((3, 5, 10) if name.startswith('train') else (3,)):
            m = judge(as_png(imgs), k)  # as_png also clips the noisy images to [0, 1], like a PNG file
            lines.append(f"| {name} | {k} | {m['fid']:.2f} | {m['precision']:.3f} | {m['recall']:.3f} | {m['class_kl']:.3f} |")
            print(lines[-1])
    os.makedirs('results', exist_ok=True)
    with open(f'results/sanity_checks_{space}.md', 'w') as f:
        f.write('\n'.join(lines) + '\n')


def main():
    p = argparse.ArgumentParser(description='FID, precision, recall and class balance of a folder of samples.')
    p.add_argument('samples_dir', nargs='?', default='samples')
    p.add_argument('--space', choices=['cnn', 'inception'], default='cnn')
    p.add_argument('--k', type=int, default=3)
    p.add_argument('--name', default='samples', help='Name of the experiment in results/results.csv.')
    p.add_argument('--seed', default='')
    p.add_argument('--epoch', default='')
    p.add_argument('--sanity', action='store_true', help='Run the sanity checks instead.')
    p.add_argument('--no_save', action='store_true', help='Print the scores without adding a line to results/results.csv.')
    args = p.parse_args()

    if args.sanity:
        return sanity_checks(args.space)
    m = Judge(args.space)(load_folder(args.samples_dir), args.k)
    print(f"FID {m['fid']:.2f}  precision {m['precision']:.3f}  recall {m['recall']:.3f}  "
          f"class KL {m['class_kl']:.3f}  shares {m['class_hist']}")
    if not args.no_save:
        save_row(dict(m, name=args.name, seed=args.seed, epoch=args.epoch, samples_dir=args.samples_dir))


if __name__ == '__main__':
    main()
