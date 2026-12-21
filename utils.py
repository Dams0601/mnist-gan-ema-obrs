import torch
import os
import random
import numpy as np


def set_seed(seed):
    # fix every random number generator used (python, numpy, torch on CPU and GPU)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)



def r1_penalty(D, x):
    # R1 (Mescheder et al., 2018): mean squared gradient of D's logit at the real images. D stays flat around
    # the data, without limiting it elsewhere (spectral normalisation limits every layer everywhere).
    x = x.detach().requires_grad_(True)
    grad, = torch.autograd.grad(D.logit(x).sum(), x, create_graph=True)
    return grad.pow(2).sum(1).mean()


def D_train(x, G, D, D_optimizer, criterion, device, r1=0., logit_loss=False):
    #=======================Train the discriminator=======================#
    D.zero_grad()
    # In float32 the sigmoid rounds to exactly 1 from a logit of about 17: BCELoss then returns a zero gradient,
    # and D can no longer correct itself. With logit_loss, criterion is BCEWithLogitsLoss and gets the logit.
    score = D.logit if logit_loss else D

    # train discriminator on real
    x_real = x.to(device)
    y_real = torch.ones(x.shape[0], 1, device=device)

    D_output = score(x_real)
    D_real_loss = criterion(D_output, y_real)
    D_real_score = D_output

    # train discriminator on fake
    # (x_fake is not detached: backward also fills G's gradients, but only D's optimizer steps here,
    # and G_train starts with G.zero_grad())
    z = torch.randn(x.shape[0], 100, device=device)
    x_fake = G(z)
    y_fake = torch.zeros(x.shape[0], 1, device=device)

    D_output = score(x_fake)
    
    D_fake_loss = criterion(D_output, y_fake)
    D_fake_score = D_output

    # gradient backprop & optimize ONLY D's parameters
    D_loss = D_real_loss + D_fake_loss
    if r1 > 0:
        D_loss = D_loss + r1 / 2 * r1_penalty(D, x_real)
    D_loss.backward()
    D_optimizer.step()
        
    return  D_loss.data.item()


def G_train(x, G, D, G_optimizer, criterion, device, feature_matching=False, logit_loss=False):
    #=======================Train the generator=======================#
    G.zero_grad()

    # G wants D to answer "real" (label 1) on its images: it minimises -log D(G(z))
    z = torch.randn(x.shape[0], 100, device=device)
    y = torch.ones(x.shape[0], 1, device=device)
                 
    G_output = G(z)
    D_output = (D.logit if logit_loss else D)(G_output)
    G_loss = criterion(D_output, y)
    if feature_matching:
        # Salimans et al., 2016: instead of fooling D, G matches the mean of D's features on the real images.
        # Only G's loss changes: D is still trained with the BCE, so exp(logit D) still estimates p / p_hat.
        G_loss = (D.features(x).mean(0).detach() - D.features(G_output).mean(0)).pow(2).sum()

    # gradient backprop & optimize ONLY G's parameters
    G_loss.backward()
    G_optimizer.step()
        
    return G_loss.data.item()



@torch.no_grad()
def ema_update(G_ema, G, decay):
    # moving average of G's weights (Yazici et al., 2019): G oscillates while it chases D, the average does not
    for p_ema, p in zip(G_ema.parameters(), G.parameters()):
        p_ema.lerp_(p, 1 - decay)


def save_models(G, D, folder, suffix=''):
    # unwrap DataParallel so that the checkpoints load on a single device
    G, D = [m.module if isinstance(m, torch.nn.DataParallel) else m for m in (G, D)]
    os.makedirs(folder, exist_ok=True)
    torch.save(G.state_dict(), os.path.join(folder, f'G{suffix}.pth'))
    torch.save(D.state_dict(), os.path.join(folder, f'D{suffix}.pth'))


def load_model(G, folder, device, filename='G.pth'):
    ckpt_path = os.path.join(folder, filename)
    ckpt = torch.load(ckpt_path, map_location=device)
    # 'module.' prefixes come from DataParallel (multi-GPU training): removed so that any file loads
    G.load_state_dict({k.replace('module.', ''): v for k, v in ckpt.items()})
    return G
