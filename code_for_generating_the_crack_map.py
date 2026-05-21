import numpy as np
from opensimplex import OpenSimplex


def generate_crack_map(
        size=(2048, 2048),
        seed=None,
        freq_x=8192,
        freq_y=8192,
        octaves=12,
        threshold=0.025):
    if seed is None:
        seed = int(np.random.randint(0, 2 ** 32, dtype=np.uint32))
    noise_generator = OpenSimplex(seed=seed)

    def normalize(x):
        return (x - np.min(x)) / (np.max(x) - np.min(x))

    u = np.arange(size[0]) / freq_x
    v = np.arange(size[1]) / freq_y

    Z = np.zeros(size)
    for o in range(octaves):
        Z += noise_generator.noise2array(u * 2 ** o, v * 2 ** o) / 2 ** o
    Z = np.abs(Z)

    M = np.zeros_like(Z)
    M[Z < threshold] = 1
    D = M * normalize(np.abs(Z - threshold))
    return D