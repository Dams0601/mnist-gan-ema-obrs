import copy
import torch
import os
from tqdm import trange
import argparse
from torchvision import datasets, transforms
import torch.nn as nn
import torch.optim as optim
from model import Generator, Discriminator
from utils import D_train, G_train, ema_update, save_models, set_seed

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train GAN on MNIST.')
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs for training.")
    parser.add_argument("--lr", type=float, default=0.0002, help="Learning rate.")
    parser.add_argument("--batch_size", type=int, default=64, help="Size of mini-batches for SGD.")
    parser.add_argument("--gpus", type=int, default=-1, help="Number of GPUs to use (-1 for all available).")
    parser.add_argument("--seed", type=int, default=0, help="Random seed (weights, z, data order).")
    parser.add_argument("--spectral_norm", action="store_true", help="Spectral normalisation of D's layers.")
    parser.add_argument("--lr_d", type=float, default=None, help="Learning rate of D if different from G's (TTUR).")
    parser.add_argument("--r1", type=float, default=0., help="Weight gamma of the R1 penalty on D (0: none).")
    parser.add_argument("--feature_matching", action="store_true", help="G matches D's features on real images.")
    parser.add_argument("--logit_loss", action="store_true", help="BCE on D's logit: no zero gradient at saturation.")
    parser.add_argument("--ema", type=float, default=0., help="Decay of the moving average of G, saved instead of G (0: none).")
    parser.add_argument("--name", default=None, help="Name of the variant: runs/<name>_seed<seed>.")
    args = parser.parse_args()
    variant = args.name or ('sn' if args.spectral_norm else 'baseline')
    run_dir = os.path.join('runs', f'{variant}_seed{args.seed}')  # G_epoch010.pth ... G_epoch100.pth
    # Seed set before anything random happens: it fixes the initial weights of G and D and every z.
    # The data order has its own generator (DataLoader below). Same seed -> same model, bit for bit.
    set_seed(args.seed)

    to_download=False
    if torch.cuda.is_available():
        device = torch.device("cuda")
        device_type = "cuda"
        print(f"Using device: CUDA")
        # Use all available GPUs if args.gpus is -1
        if args.gpus == -1:
            args.gpus = torch.cuda.device_count()
            print(f"Using {args.gpus} GPUs.")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        device_type = "mps"
        print(f"Using device: MPS (Apple Metal)")
    else:
        device = torch.device("cpu")
        device_type = "cpu"
        print(f"Using device: CPU")
        

    

    data_path = os.getenv('DATA')
    if data_path is None:
        data_path = "data"
        to_download = True
    # Data Pipeline: pixels mapped from [0, 1] to [-1, 1] by Normalize(0.5, 0.5), the range of G's tanh output
    print('Dataset loading...')
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5,), std=(0.5,))
    ])
    train_dataset = datasets.MNIST(root=data_path, train=True, transform=transform, download=to_download)

    train_loader = torch.utils.data.DataLoader(
        dataset=train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,  # Use multiple workers for data loading
        pin_memory=(device_type == "cuda"),  # Faster data transfer to GPU
        generator=torch.Generator().manual_seed(args.seed),  # reproducible data order
    )
    print('Dataset loaded.')

    # Model setup
    print('Model loading...')
    mnist_dim = 784
    G = Generator(g_output_dim=mnist_dim).to(device)
    D = Discriminator(mnist_dim, args.spectral_norm).to(device)

    # Wrap models in DataParallel if multiple GPUs are available
    if args.gpus > 1:
        G = torch.nn.DataParallel(G)
        D = torch.nn.DataParallel(D)
    print('Model loaded.')

    # Loss and optimizers. BCE = binary cross-entropy: D is trained as a real (1) / fake (0) classifier.
    # Its optimum is D = p / (p + p_hat), which is what makes exp(logit D) an estimate of p / p_hat (obrs.py).
    criterion = nn.BCEWithLogitsLoss() if args.logit_loss else nn.BCELoss()
    G_optimizer = optim.Adam(G.parameters(), lr=args.lr)
    D_optimizer = optim.Adam(D.parameters(), lr=args.lr_d or args.lr)


    # The average only reads G: it draws no random number, so the training itself is the same as without it
    G_ema = copy.deepcopy(G) if args.ema > 0 else None

    print('Start training:')
    n_epoch = args.epochs
    for epoch in trange(1, n_epoch + 1):
        for batch_idx, (x, _) in enumerate(train_loader):  # labels unused: the GAN does not know the digits
            x = x.view(-1, mnist_dim).to(device)  # 28 x 28 images flattened to 784 values for the MLPs
            # one D step then one G step per batch (the provided schedule)
            D_train(x, G, D, D_optimizer, criterion, device, args.r1, args.logit_loss)
            G_train(x, G, D, G_optimizer, criterion, device, args.feature_matching, args.logit_loss)
            if G_ema is not None:
                ema_update(G_ema, G, args.ema)

        if epoch % 10 == 0:  # kept every 10 epochs to draw the training curve (experiments.py curve)
            save_models(G_ema or G, D, run_dir, suffix=f'_epoch{epoch:03d}')

    print('Training done.')
