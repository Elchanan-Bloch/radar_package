"""Topic (pilot, 11 November 2026): radar waveform design under interference.

x is the transmitted pulse: N complex samples of modulus 1 (the amplifier works at full power, so only the
phases are free). Interference source i is a burst in time and frequency,

    c_i[n] = a_i exp(-((n - tau_i) / L_i)^2 / 2) exp(2 pi i (f_i n + beta_i n^2 / 2)),      n = 0, ..., N-1,

and wanted component j is a chirp s_j[n] = b_j exp(2 pi i (g_j n + eta_j n^2 / 2)). The problem is

    minimize   f(x) = (1/N) ( sum_i |c_i^H x|^2 - sum_j |s_j^H x|^2 ) = x^H A x / N
    s.t.       |x_n| = 1 for every n,

with A = sum_i c_i c_i^H - sum_j s_j s_j^H (Hermitian; positive semidefinite when there are no wanted components).
The interference is scaled so that sum_i ||c_i||^2 = N: a waveform with random phases has f about 1.
Starting point x0: the linear chirp x0[n] = exp(i pi n^2 / N).
"""
import numpy as np

from common.instances import load_npz

TOPIC = "waveform"
def _bursts(N, a, block=1024):
    n = np.arange(N, dtype=float)[:, None]
    K = len(a["freq"])
    C = np.empty((N, K), dtype=complex)
    for k in range(0, K, block):                      # in blocks of sources: less memory for large N
        s = slice(k, k + block)
        t = (n - a["tau"][None, s]) / a["width"][None, s]
        C[:, s] = a["amp"][None, s] * np.exp(-0.5 * t * t) * np.exp(
            2j * np.pi * (n * a["freq"][None, s] + 0.5 * a["chirp"][None, s] * n * n))
    return C


def _chirps(N, a):
    n = np.arange(N, dtype=float)[:, None]
    return a["s_amp"][None, :] * np.exp(2j * np.pi * (n * a["s_freq"][None, :] + 0.5 * a["s_chirp"][None, :] * n * n))


class Instance:
    feas_tol = 1e-9

    def __init__(self, arrays, meta):
        self.meta = meta
        self.kind = meta["kind"]
        self.N, self.K, self.J = meta["N"], meta["K"], meta["J"]
        self.freq, self.tau, self.width = arrays["freq"], arrays["tau"], arrays["width"]
        self.chirp, self.amp = arrays["chirp"], arrays["amp"]
        self.s_freq, self.s_chirp, self.s_amp = arrays["s_freq"], arrays["s_chirp"], arrays["s_amp"]
        self.C = _bursts(self.N, arrays)                      # N x K: column i is c_i
        self.S = _chirps(self.N, arrays)                      # N x J: column j is s_j
        A = np.zeros((self.N, self.N), dtype=complex)
        for k in range(0, self.K, 512):                       # in blocks of sources: less memory for large N
            B = self.C[:, k:k + 512]
            A += B @ B.conj().T
        if self.J:
            A -= self.S @ self.S.conj().T
        self.A = (A + A.conj().T) / 2                         # N x N, Hermitian
        n = np.arange(self.N, dtype=float)
        self.x0 = np.exp(1j * np.pi * n * n / self.N)

    def objective(self, x):
        x = np.asarray(x, dtype=complex).ravel()
        return float(np.real(np.vdot(x, self.A @ x))) / self.N

    def violation(self, x):
        x = np.asarray(x)
        if x.shape != (self.N,) or not np.all(np.isfinite(x)):
            return np.inf
        return float(np.max(np.abs(np.abs(x) - 1.0)))


def load(path):
    """The data of one instance (`param`)."""
    return Instance(*load_npz(path))


load_instance = load


def objective(x, param):
    """The objective (1/N) sum_i x^H A_i x = x^H A x / N."""
    return param.objective(x)


def project(x, param):
    """The projection onto |x_n| = 1: every entry keeps its phase (an entry equal to 0 becomes 1)."""
    x = np.array(x, dtype=complex)
    if x.shape != (param.N,) or not np.all(np.isfinite(x)):
        raise ValueError(f"x must be a finite complex vector of length {param.N}")
    r = np.abs(x)
    return np.where(r > 0, x / np.where(r > 0, r, 1.0), 1.0 + 0j)
