"""
KernelLab CPU reference verification.
Tests CPU implementations against known outputs without GPU.
"""

import struct
import math
import unittest


def f16_to_f32(h: int) -> float:
    """Convert IEEE 754 half-precision to float."""
    sign = (h >> 15) & 1
    exp = (h >> 10) & 0x1F
    mant = h & 0x3FF
    if exp == 0:
        val = mant / 1024.0 * 2.0 ** -14
    elif exp == 31:
        val = float("inf") if mant == 0 else float("nan")
    else:
        val = (1.0 + mant / 1024.0) * 2.0 ** (exp - 15)
    return -val if sign else val


def f32_to_f16(f: float) -> int:
    """Convert float to IEEE 754 half-precision."""
    if not math.isfinite(f):
        if math.isinf(f):
            return 0x7C00 if f > 0 else 0xFC00
        return 0x7E00

    import struct
    bits = struct.unpack(">I", struct.pack(">f", f))[0]
    sign = (bits >> 16) & 0x8000
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF

    if exp == 0:
        return sign

    e = exp - 127 + 15
    if e >= 31:
        return sign | 0x7C00
    if e <= 0:
        if e > -10:
            mant = (mant | 0x800000) >> (1 - e)
            mant += (mant & 1) and ((mant >> 1) & 1)
            mant >>= 1
            return sign | mant
        return sign

    mant += 0x1000
    if mant & 0x80000000:
        mant = 0
        e += 1
    return sign | (e << 10) | ((mant >> 13) & 0x3FF)


def cpu_rmsnorm(x: list[float], weight: list[float], eps: float = 1e-5) -> list[float]:
    n = len(x)
    ss = sum(v * v for v in x)
    inv_rms = 1.0 / math.sqrt(ss / n + eps)
    return [x[i] * inv_rms * (weight[i] if weight else 1.0) for i in range(n)]


def cpu_softmax(x: list[float]) -> list[float]:
    max_val = max(x)
    exp_vals = [math.exp(v - max_val) for v in x]
    total = sum(exp_vals)
    return [e / total for e in exp_vals]


def cpu_silu(x: list[float]) -> list[float]:
    return [v / (1.0 + math.exp(-v)) for v in x]


class TestCPUReference(unittest.TestCase):
    def test_rmsnorm_unity(self):
        x = [1.0] * 16
        w = [1.0] * 16
        out = cpu_rmsnorm(x, w)
        self.assertTrue(all(abs(v - 1.0) < 1e-3 for v in out))

    def test_rmsnorm_zero_mean(self):
        x = [1.0, -1.0] * 8
        w = [1.0] * 16
        out = cpu_rmsnorm(x, w)
        self.assertEqual(len(out), 16)

    def test_softmax_sum_to_one(self):
        x = [1.0, 2.0, 3.0, 4.0]
        out = cpu_softmax(x)
        self.assertAlmostEqual(sum(out), 1.0, places=5)

    def test_softmax_all_equal(self):
        x = [0.0, 0.0, 0.0, 0.0]
        out = cpu_softmax(x)
        for v in out:
            self.assertAlmostEqual(v, 0.25, places=5)

    def test_silu_positive(self):
        x = [2.0]
        out = cpu_silu(x)
        expected = 2.0 / (1.0 + math.exp(-2.0))
        self.assertAlmostEqual(out[0], expected, places=5)

    def test_silu_zero(self):
        x = [0.0]
        out = cpu_silu(x)
        self.assertAlmostEqual(out[0], 0.0, places=5)

    def test_f16_roundtrip(self):
        for f in [0.0, 1.0, -1.0, 0.5, -0.5, 2.0, 100.0]:
            h = f32_to_f16(f)
            back = f16_to_f32(h)
            self.assertAlmostEqual(f, back, places=3, msg=f"f16 roundtrip: {f}")


class TestModelMath(unittest.TestCase):
    """Test that kernel operations compose correctly for a mini LLM block."""

    def test_rmsnorm_rope_softmax_pipeline(self):
        x = [0.1, 0.2, 0.1, 0.2, -0.1, 0.3, -0.1, 0.0] * 2
        w = [1.0] * len(x)

        normed = cpu_rmsnorm(x, w)
        self.assertEqual(len(normed), len(x))

        scores = normed[:4] + normed[4:]
        probs = cpu_softmax(scores)
        self.assertAlmostEqual(sum(probs), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
