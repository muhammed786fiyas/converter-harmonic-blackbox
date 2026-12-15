"""Shared helpers: settings, harmonic phasors from a time window, and back to time."""
import numpy as np
import yaml

F0 = 50.0
PARAMS_FILE = '../params.yaml'


def load_params(path):
    with open(path) as f:
        return yaml.safe_load(f)


def tuned_name(layers):
    # Model key from the hidden layers, e.g. [64, 64] -> 'MLP_2x64', [32, 64] -> 'MLP_32x64'
    if len(set(layers)) == 1:
        return f'MLP_{len(layers)}x{layers[0]}'
    return 'MLP_' + 'x'.join(str(n) for n in layers)


def window_phasors(x, n_periods, H):
    # x: (..., n_samples) covering exactly n_periods of F0.
    # Returns peak phasors X (..., len(H)) such that x(t) ~ sum Re(X e^{j h w0 t}).
    n = x.shape[-1]
    spec = np.fft.rfft(x, axis=-1) * 2 / n
    return spec[..., n_periods * np.asarray(H)]


def phasors_to_time(X, t, H):
    # Inverse DFT restricted to the orders in H. X: (..., len(H)), t: (n_t,) in s.
    w = 2 * np.pi * F0 * np.asarray(H)
    return np.real(X @ np.exp(1j * np.outer(w, t)))


def rotate_phasors(X, angle, H):
    # Rotate harmonic h by h * angle (rad). Used for the V1 phase reference and for
    # the -120/-240 deg phase symmetry. angle must have the shape of X without its
    # last axis (or be a scalar), e.g. X (n, 9) with angle (n,).
    return X * np.exp(1j * np.multiply.outer(angle, np.asarray(H)))


def to_complex(Y):
    # [Re(I_h)..., Im(I_h)...] -> complex phasors, one column per harmonic order
    n_h = Y.shape[-1] // 2
    return Y[..., :n_h] + 1j * Y[..., n_h:]


def rrmse(pred, true):
    # Percent RMS error relative to the RMS of the true waveform, one value per row
    num = np.sqrt(np.mean((pred - true) ** 2, axis=-1))
    den = np.sqrt(np.mean(true ** 2, axis=-1))
    return 100 * num / den


def build_xy(d):
    # Inputs: Re/Im of phase-R PoC voltage phasors, load conductance 1/RL, upstream L (uH).
    # 1/RL is used instead of RL because load power and current scale with it.
    # Targets: Re/Im of phase-R current phasors.
    V = d['V'][:, 0, :]
    I = d['I'][:, 0, :]
    G = 1 / d['R_L']
    L_uH = d['L_up'] * 1e6
    X = np.hstack([V.real, V.imag, G[:, None], L_uH[:, None]])
    Y = np.hstack([I.real, I.imag])
    return X, Y
