"""
Load hardness feature cache from binary .bin format.
Format: 8B n_samples (uint64) + 8B n_features (uint64) + features (float32) + targets (float32) + recalls (float32).
"""

import numpy as np


def load_hardness_bin(path: str):
    """
    Load features, targets (g(q)), and recalls from a .bin cache file.

    Args:
        path: Path to the .bin file.

    Returns:
        tuple: (features, targets, recalls)
            - features: (n_samples, n_features) float32
            - targets: (n_samples,) float32, g(q)
            - recalls: (n_samples,) float32, R_ef(q)
    """
    with open(path, "rb") as f:
        n_samples = int(np.frombuffer(f.read(8), dtype=np.uint64)[0])
        n_features = int(np.frombuffer(f.read(8), dtype=np.uint64)[0])

        features = np.frombuffer(
            f.read(n_samples * n_features * 4), dtype=np.float32
        )
        features = features.reshape(n_samples, n_features)

        targets = np.frombuffer(f.read(n_samples * 4), dtype=np.float32)
        recalls = np.frombuffer(f.read(n_samples * 4), dtype=np.float32)

    return features, targets, recalls

if __name__ == "__main__":
    features, targets, recalls = load_hardness_bin("/workspace/OOD-ANNS/data/Text2Image10M/hardness_features_2000q.bin")
    print_idx = 0
    for i in range(len(features)):
        if recalls[i] < 0.9:
            print(f"recalls[i] < 0.9: {recalls[i]}")
            print(f"features[i]: {features[i]}")
            print(f"targets[i]: {targets[i]}")
            print_idx += 1
        if print_idx >= 5:
            break