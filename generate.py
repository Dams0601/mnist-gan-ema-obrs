import torch 
import torchvision
import os
import json
import argparse


from model import Generator
from utils import load_model
from obrs import sample, load_D

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate 10 000 MNIST images with the trained GAN.')
    parser.add_argument("--batch_size", type=int, default=2048,
                      help="The batch size to use for training.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for the latent vectors.")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints", help="Folder of the generator.")
    parser.add_argument("--checkpoint", type=str, default="G.pth", help="Generator file in checkpoint_dir.")
    parser.add_argument("--out_dir", type=str, default="samples", help="Output folder for the 10000 images.")
    parser.add_argument("--no_rejection", action="store_true", help="Ignore obrs.json: plain generator.")
    args = parser.parse_args()
    torch.manual_seed(args.seed)



    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using device: CUDA")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print(f"Using device: MPS (Apple Metal)")
    else:
        device = torch.device("cpu")
        print(f"Using device: CPU")

    print('Model Loading...')
    # Model Pipeline
    mnist_dim = 784

    model = Generator(g_output_dim=mnist_dim).to(device)
    model = load_model(model, args.checkpoint_dir, device, args.checkpoint)
    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
    model.eval()

    # OBRS if checkpoint_dir/obrs.json exists: D decides which of G's images are kept.
    # obrs.json holds the rule and its constant c, computed once by `python obrs.py ... --export checkpoints`.
    params, D = dict(method='none'), None
    obrs_path = os.path.join(args.checkpoint_dir, 'obrs.json')
    if os.path.exists(obrs_path) and not args.no_rejection:
        with open(obrs_path) as f:
            params = json.load(f)
        D = load_D(args.checkpoint_dir, params['discriminator'], device)
        print(f"Rejection sampling: {params['method']}, budget K = {params['K']:g}")

    print('Model loaded.')



    print('Start Generating')
    os.makedirs(args.out_dir, exist_ok=True)

    # exactly 10 000 images either way; with OBRS about K times more images of G are drawn
    x, acceptance = sample(model, D, 10000, params, args.batch_size, device)
    # G ends with tanh -> [-1, 1]; save_image expects [0, 1] and clips everything below 0
    x = (x.reshape(-1, 28, 28) + 1) / 2
    for k in range(x.shape[0]):
        torchvision.utils.save_image(x[k:k+1], os.path.join(args.out_dir, f'{k}.png'))
    print(f'{x.shape[0]} images in {args.out_dir} (acceptance rate {acceptance:.3f})')
