"""The same network in plain Python and in NumPy, for the profile of the processor (experiments/ps_profile.py runs this file with the Python of an ARM system).

    python3 ps/profile/python_versions.py loops N               # N outputs of a 3 x 3 window over 16 channels, in nested loops
    python3 ps/profile/python_versions.py numpy model.npz N       # N random pictures through y8mix/integers.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def loops(n):
    """What one multiply-accumulate costs in the interpreter: lists, no NumPy."""
    c = 16
    w = [[[(7 * i + 3 * j + k) % 255 - 127 for i in range(c)] for j in range(3)] for k in range(3)]
    x = [[[(13 * i + j + k) % 256 for i in range(c)] for j in range(3)] for k in range(3)]
    table, y = [i // 4 for i in range(1024)], []
    for _ in range(n):
        a = 0
        for k in range(3):
            for j in range(3):
                f, p = w[k][j], x[k][j]
                for i in range(c):
                    a += f[i] * p[i]
        t = ((a + 1234) * 70000) >> 20
        y.append(table[0 if t < 0 else 1023 if t > 1023 else t])
    return y


if __name__ == "__main__":
    if sys.argv[1] == "loops":
        loops(int(sys.argv[2]))
    else:
        import numpy as np

        from y8mix.integers import Network, classify, run

        net = Network.load(Path(sys.argv[2]))
        x = np.random.default_rng(0).integers(0, 256, (1, net.size, net.size, net.net.colours)).astype(np.uint8)
        for _ in range(int(sys.argv[3])):
            classify(net, run(net, x))
