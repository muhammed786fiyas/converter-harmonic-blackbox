"""Shared helpers: settings, harmonic phasors from a time window, and back to time."""
import numpy as np
import yaml

F0 = 50.0
VDC_NOM = 559.0     # V, ideal bridge DC voltage 3*sqrt(3)/pi * 338 V, for the nominal load power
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


def power_pq(V, I):
    # Three-phase P and Q (W, var) from phase-R peak phasors, summed over all orders.
    # Computed from the current, so they carry information about the targets (paper inputs only).
    S = 1.5 * np.sum(V * np.conj(I), axis=-1)
    return S.real, S.imag


def build_xy(d, extra_inputs):
    # Inputs: Re/Im of phase-R PoC voltage phasors, then the extra inputs in the given order:
    # P_nom = nominal load power Vdc^2 / RL (kW), the operating point a grid study knows;
    # G = load conductance 1/RL (same information as P_nom), L_up = upstream L (uH),
    # P, Q = active and reactive power at the PoC (computed from the current).
    # Targets: Re/Im of phase-R current phasors.
    V = d['V'][:, 0, :]
    I = d['I'][:, 0, :]
    P, Q = power_pq(V, I)
    columns = {'P_nom': VDC_NOM ** 2 / d['R_L'] / 1000, 'G': 1 / d['R_L'], 'L_up': d['L_up'] * 1e6, 'P': P, 'Q': Q}
    cols = [V.real, V.imag]
    for name in extra_inputs:
        if name not in columns:
            raise ValueError(f'Unknown input {name}, choose from {list(columns)}')
        cols.append(columns[name][:, None])
    X = np.hstack(cols)
    Y = np.hstack([I.real, I.imag])
    return X, Y
