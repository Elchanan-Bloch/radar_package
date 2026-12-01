import json
import os
import numpy as np


def generate_instance(out_path, kind, N, K, J, seed, weighted_chirps=False):
    rng = np.random.default_rng(seed)

    meta = json.dumps({
        "topic": "waveform",
        "kind": kind,
        "N": int(N),
        "K": int(K),
        "J": int(J),
    })

    # K interference sources (clutter / jammers)
    freq = rng.uniform(-0.45, 0.45, size=K).astype(np.float64)
    tau = rng.uniform(0.0, float(N - 1), size=K).astype(np.float64)
    width = rng.uniform(max(2.0, 0.05 * N), max(8.0, 0.95 * N), size=K).astype(np.float64)
    # Mix stationary tones (chirp=0) and swept-frequency jammers
    chirp = np.where(
        rng.random(size=K) < 0.5,
        0.0,
        rng.uniform(-0.005, 0.005, size=K),
    ).astype(np.float64)
    amp = rng.uniform(0.05, 0.60, size=K).astype(np.float64)

    # J desired signals (wanted chirps)
    if J > 0:
        s_freq = rng.uniform(-0.40, 0.40, size=J).astype(np.float64)
        s_chirp = rng.uniform(-0.004, 0.004, size=J).astype(np.float64)
        if weighted_chirps:
            s_amp = rng.uniform(0.10, 0.50, size=J).astype(np.float64)
        else:
            s_amp = np.full(J, 0.25, dtype=np.float64)
    else:
        s_freq = np.empty(0, dtype=np.float64)
        s_chirp = np.empty(0, dtype=np.float64)
        s_amp = np.empty(0, dtype=np.float64)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    np.savez(
        out_path,
        freq=freq,
        tau=tau,
        width=width,
        chirp=chirp,
        amp=amp,
        s_freq=s_freq,
        s_chirp=s_chirp,
        s_amp=s_amp,
        meta=np.array(meta),
    )
    print(f"Generated {out_path}: N={N}, K={K}, J={J}")


def main():
    specs = [
        ("generated/G1_N4096_J8.npz",           "G1", 4096, 3500,  8, 101, False),
        ("generated/G2_N4096_J24.npz",          "G2", 4096, 3500, 24, 102, False),
        ("generated/G3_N4096_J16_weighted.npz", "G3", 4096, 3200, 16, 103, True),
        ("generated/G4_N2048_J32.npz",          "G4", 2048, 1800, 32, 104, False),
        ("generated/G5_N2048_J64.npz",          "G5", 2048, 1800, 64, 105, False),
        ("generated/G6_N1024_K900_J12.npz",     "G6", 1024,  900, 12, 106, False),
        ("generated/G7_N6144_K5000_J0.npz",     "G7", 6144, 5000,  0, 107, False),
        ("generated/G8_N6144_K5000_J16.npz",    "G8", 6144, 5000, 16, 108, True),
    ]
    for args in specs:
        generate_instance(*args)


if __name__ == "__main__":
    main()