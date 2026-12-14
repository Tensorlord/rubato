"""Regenerate `cvsd_reference_vector.json`: Bluetooth CVSD written straight from the equations in exact rationals.

Source: Bluetooth Core Specification 5.4, Vol 2 Part B, section 9.2 (Equations 14 to 19, Table 9.2). It shares no
code and no arithmetic with `dsb/cvsd_codec.py`, which the vector tests. The specification holds no test vector and
leaves two choices open, fixed here: the initial state (y = 0, delta = delta_min, alpha = 0 until K bits exist) and
the decoder output instant (x^(k) = h y(k) after bit k).

Run from the repository root (writes the file next to this script, or to the path given):

    python -B tool/dataset_batch/tests/fixtures/regenerate_cvsd_reference_vector.py [output.json]
"""
from fractions import Fraction
import json
import math
from pathlib import Path
import sys

H = Fraction(31, 32)
BETA = Fraction(1023, 1024)
J = K = 4
DELTA_MIN = 10
DELTA_MAX = 1280
Y_MIN = -(2 ** 15)
Y_MAX = 2 ** 15 - 1
# The samples (k = 1 is the first) at which x^(k) is recorded; the last sample is recorded as well.
CHECKPOINTS = (1, 2, 3, 4, 5, 6, 8, 16, 32, 64, 128, 300, 400)

# Inputs in 16-bit units, one sample per 64 kHz clock.
INPUTS = {
    "step": [5000] * 48 + [-5000] * 48,
    "sine": [round(8000 * math.sin(2 * math.pi * k / 64)) for k in range(128)],  # 1 kHz, two periods
    "saturation": [32767] * 300 + [-32768] * 300,
    "idle": [0] * 64,
}


def encode(samples):
    """The wire bits (negative b(k) is 1) and x^(k) = h y(k) after each bit, exact."""
    y, delta = Fraction(0), Fraction(DELTA_MIN)
    history, bits, tracked = [], [], []
    for x in samples:
        predicted = H * y
        b = 1 if x - predicted >= 0 else -1
        history.append(b)
        window = history[-K:]
        alpha = len(window) == K and max(window.count(1), window.count(-1)) >= J
        delta = min(delta + DELTA_MIN, DELTA_MAX) if alpha else max(BETA * delta, DELTA_MIN)
        y_hat = predicted + b * delta
        y = min(y_hat, Y_MAX) if y_hat >= 0 else max(y_hat, Y_MIN)
        bits.append("0" if b == 1 else "1")
        tracked.append(H * y)
    return "".join(bits), tracked


def vector(name, samples):
    bits, tracked = encode(samples)
    padded = bits + "0" * (-len(bits) % 8)
    points = sorted({k for k in CHECKPOINTS if k <= len(samples)} | {len(samples)})
    return {
        "name": name,
        "input": samples,
        # First generated bit first, most significant bit first in each byte; zero padded to whole bytes.
        "bits_hex": "".join(f"{int(padded[i:i + 8], 2):02x}" for i in range(0, len(padded), 8)),
        "x_hat": {str(k): float(tracked[k - 1]) for k in points},
    }


def main(argv):
    target = Path(argv[1]) if len(argv) > 1 else Path(__file__).with_name("cvsd_reference_vector.json")
    document = {
        "version": 1,
        "source": "Bluetooth Core Specification 5.4, Vol 2 Part B, 9.2 (Equations 14 to 19, Table 9.2)",
        "regenerate": "python -B tool/dataset_batch/tests/fixtures/regenerate_cvsd_reference_vector.py",
        "vectors": [],
    }
    vectors = ",\n".join("  " + json.dumps(vector(name, samples)) for name, samples in INPUTS.items())
    text = json.dumps(document, indent=1).replace('"vectors": []', '"vectors": [\n' + vectors + "\n ]")
    target.write_text(text + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main(sys.argv)
