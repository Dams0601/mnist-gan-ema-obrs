import torch
import torch.nn as nn
import torch.nn.functional as F


# Generator: noise z (100 values) -> 256 -> 512 -> 1024 -> 784 pixels in [-1, 1] (tanh). Kept as provided.
class Generator(nn.Module):
    def __init__(self, g_output_dim):
        super(Generator, self).__init__()       
        self.fc1 = nn.Linear(100, 256)
        self.fc2 = nn.Linear(self.fc1.out_features, self.fc1.out_features*2)
        self.fc3 = nn.Linear(self.fc2.out_features, self.fc2.out_features*2)
        self.fc4 = nn.Linear(self.fc3.out_features, g_output_dim)

    # forward method
    def forward(self, x): 
        x = F.leaky_relu(self.fc1(x), 0.2)
        x = F.leaky_relu(self.fc2(x), 0.2)
        x = F.leaky_relu(self.fc3(x), 0.2)
        return torch.tanh(self.fc4(x))

# Discriminator: 784 pixels -> 1024 -> 512 -> 256 -> 1 value, then sigmoid: probability that the image is real.
# The value before the sigmoid (the logit) is what obrs.py uses: exp(logit) estimates p / p_hat.
class Discriminator(nn.Module):
    def __init__(self, d_input_dim, spectral_norm=False):
        super(Discriminator, self).__init__()
        self.fc1 = nn.Linear(d_input_dim, 1024)
        self.fc2 = nn.Linear(self.fc1.out_features, self.fc1.out_features//2)
        self.fc3 = nn.Linear(self.fc2.out_features, self.fc2.out_features//2)
        self.fc4 = nn.Linear(self.fc3.out_features, 1)
        # Spectral normalisation (Miyato et al., 2018): each weight matrix W is divided by its largest singular
        # value, so no layer can amplify a small change of its input by more than 1. D becomes smoother, which
        # steadies the training signal G receives. Off by default: then D is exactly the provided one.
        if spectral_norm:
            for name in ('fc1', 'fc2', 'fc3', 'fc4'):
                setattr(self, name, nn.utils.spectral_norm(getattr(self, name)))

    # last hidden layer (256 values): what D has extracted from the image, used by feature matching and R1
    def features(self, x):
        x = F.leaky_relu(self.fc1(x), 0.2)
        x = F.leaky_relu(self.fc2(x), 0.2)
        return F.leaky_relu(self.fc3(x), 0.2)

    # value before the sigmoid
    def logit(self, x):
        return self.fc4(self.features(x))

    # forward method
    def forward(self, x):
        return torch.sigmoid(self.logit(x))
