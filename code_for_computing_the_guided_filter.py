import torch
import torch.nn as nn


def guided_filter(p, I, r, eps):
    """
    Args:
        p: input image (batch, channel, height, width)
        I: guidance image (batch, channel, height, width)
        r: radius (int)
        eps: epsilon (float)
    Returns:
        O: filtered image (batch, channel, height, width)
    """
    window_radius = 2 * r + 1
    kernel_size = (window_radius, window_radius)

    def mean_filter(x):
        x = x.permute(0, 3, 4, 1, 2)
        shape = x.shape[:-2]
        x = x.flatten(0, -3)
        x = nn.ReflectionPad2d(window_radius // 2)(x)
        x = nn.AvgPool2d(kernel_size, 1)(x)
        x = x.unflatten(0, shape)
        x = x.permute(0, 3, 4, 1, 2)
        return x

    p = p.permute(0, 2, 3, 1).unsqueeze(-2)
    I = I.permute(0, 2, 3, 1).unsqueeze(-1)
    U = torch.eye(p.size(-1)).to(I.device).unsqueeze(0).unsqueeze(0).unsqueeze(0)

    mu = mean_filter(I)
    p_means = mean_filter(p)
    covariance = mean_filter(I * I.transpose(-1, -2)) - mu * mu.transpose(-1, -2)
    covariance_inverse = torch.linalg.inv(covariance + eps * U)
    cross_covariance = mean_filter(I * p) - (mu * p_means)
    A = covariance_inverse @ cross_covariance
    B = p_means.transpose(-1, -2) - A.transpose(-1, -2) @ mu
    a_means = mean_filter(A)
    b_means = mean_filter(B)
    O = a_means.transpose(-1, -2) @ I + b_means

    O = O.squeeze(-1)
    O = O.permute(0, 3, 1, 2)
    O = torch.clamp(O, min=0.0, max=1.0)
    return O