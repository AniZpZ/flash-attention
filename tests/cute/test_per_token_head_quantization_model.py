"""CPU numerical invariants for the PTH algorithm; not a CUDA kernel test.

Run directly with Python, or with pytest. Uses only the standard library.
"""

import ast
import math
from pathlib import Path
from types import SimpleNamespace
import unittest


def fp8(x):
    """Round nonnegative finite values to E4M3FN, nearest with ties to even."""
    values = [
        (
            code,
            (code % 8) * 2**-9
            if code < 8
            else (1 + code % 8 / 8) * 2 ** (code // 8 - 7),
        )
        for code in range(127)
    ]
    return min(values, key=lambda pair: (abs(pair[1] - x), pair[0] % 2))[1]


class Fragment(list):
    """Scalar CPU stand-in for just the register operations used by the helper."""

    def load(self):
        return self

    def store(self, values):
        self[:] = values

    def __mul__(self, scalar):
        return Fragment(x * scalar for x in self)


def _production_value_scale():
    # Execute the actual helper's arithmetic without importing CUDA dependencies.
    # This checks source mutations (e.g. omitting O correction), but does not
    # validate DSL lowering, layouts, synchronization, or FP32 hardware rounding.
    source = Path(__file__).resolve().parents[2] / "flash_attn/cute/softmax.py"
    tree = ast.parse(source.read_text())
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SoftmaxSm100"
    )
    method = next(
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "apply_value_scale"
    )
    method.decorator_list = []
    method.returns = None
    for arg in method.args.args:
        arg.annotation = None
    namespace = {
        "Float32": float,
        "cutlass": SimpleNamespace(range_constexpr=range),
        "cute": SimpleNamespace(
            size=len, arch=SimpleNamespace(rcp_approx=lambda x: 1 / x)
        ),
    }
    exec(
        compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"),
        namespace,
    )
    return namespace["apply_value_scale"]


APPLY_VALUE_SCALE = _production_value_scale()


def online(blocks, *, quantize=True, raw_scale_base=False, omit_correction=False):
    """Tokens are (logit after masking, V scale, selected V8 coordinate)."""
    row_max, row_sum, base, acc = -math.inf, 0.0, 0.0, 0.0
    for block in reversed(blocks):
        new_max = max(row_max, max(t[0] for t in block))
        safe_max = new_max if new_max != -math.inf else 0.0
        alpha = math.exp(row_max - safe_max)
        if (row_max - safe_max) / math.log(2) >= -0.75:
            new_max, safe_max, alpha = row_max, row_max, 1.0
        exps = [math.exp(t[0] - safe_max) for t in block]
        weighted = [e * t[1] for e, t in zip(exps, block)]
        new_base = (
            max(base, max(t[1] for t in block))
            if raw_scale_base
            else max(base * alpha, *weighted)
        )
        safe_base = new_base if new_base > 0 else 1.0
        correction = alpha * base / safe_base
        probabilities = [256 * w / safe_base for w in weighted]
        if not raw_scale_base:
            state = SimpleNamespace(
                max_offset=8,
                v_scale_base=[base],
                _compute_row_max=lambda xs, init_val: max(init_val, *xs),
            )
            probabilities = Fragment(e * 256 for e in exps)
            correction = APPLY_VALUE_SCALE(
                state,
                probabilities,
                [t[1] for t in block],
                [(0, i) for i in range(len(block))],
                alpha,
                len(block),
            )
            new_base = state.v_scale_base[0]
        acc *= alpha if omit_correction else correction
        for p, t in zip(probabilities, block):
            acc += (fp8(p) if quantize else p) * t[2]
        row_sum = row_sum * alpha + 256 * sum(exps)
        row_max, base = new_max, new_base
    return (
        (acc * base / row_sum, row_max + math.log(row_sum / 256))
        if row_sum
        else (0.0, -math.inf)
    )


def reference(blocks):
    tokens = [t for block in blocks for t in block]
    m = max(t[0] for t in tokens)
    return sum(math.exp(x - m) * s * v for x, s, v in tokens) / sum(
        math.exp(x - m) for x, _, _ in tokens
    )


def combine(partials):
    m = max(lse for _, lse in partials)
    weights = [math.exp(lse - m) for _, lse in partials]
    return sum(out * w for (out, _), w in zip(partials, weights)) / sum(weights)


class PerTokenHeadQuantizationModelTest(unittest.TestCase):
    def test_low_attention_outlier_and_split_order(self):
        blocks = [
            [(0.0, 0.01, 0.0)] + [(-7.0, 0.01, 448.0)] * 127,
            [(-20.0, 2.56, 0.0)] * 128,
        ]
        ref = reference(blocks)
        self.assertEqual(online(blocks, raw_scale_base=True)[0], 0.0)
        outputs = [
            online(blocks)[0],
            online(blocks[::-1])[0],
            combine([online([b]) for b in blocks]),
        ]
        for out in outputs:
            self.assertAlmostEqual(out, ref, delta=0.005)
        self.assertLess(max(outputs) - min(outputs), 0.005)
        self.assertAlmostEqual(online(blocks, quantize=False)[0], ref, places=12)

    def test_growth_detects_missing_correction(self):
        blocks = [[(0.0, 2.56, 0.0)] * 128, [(0.0, 0.01, 448.0)] * 128]
        self.assertAlmostEqual(online(blocks)[0], 2.24, places=12)
        self.assertGreater(abs(online(blocks, omit_correction=True)[0] - 2.24), 500)

    def test_masked_outlier_and_initially_empty_row(self):
        blocks = [[(0.0, 0.01, 448.0)] * 128, [(-math.inf, 2.56, 448.0)] * 128]
        self.assertAlmostEqual(online(blocks)[0], 4.48, places=12)
        self.assertEqual(online([blocks[1]]), (0.0, -math.inf))
        self.assertAlmostEqual(combine([online([b]) for b in blocks]), 4.48, places=12)

    def test_real_arithmetic_invariant_with_changing_row_max(self):
        blocks = [
            [(2.0, 0.03, -12.0), (-8.0, 10.0, 32.0)],
            [(1.8, 0.2, 16.0)],
            [(-20.0, 8.0, 448.0)],
        ]
        for order in (blocks, blocks[::-1]):
            self.assertAlmostEqual(
                online(order, quantize=False)[0], reference(blocks), places=12
            )

    def test_invalid_scale_does_not_enter_base(self):
        state = SimpleNamespace(
            max_offset=8,
            v_scale_base=[0.0],
            _compute_row_max=lambda xs, init_val: max(init_val, *xs),
        )
        probs = Fragment([256.0, 0.0])
        APPLY_VALUE_SCALE(state, probs, [0.01, math.nan], [(0, 0), (0, 1)], 0.0, 1)
        self.assertEqual(probs, [256.0, 0.0])
        self.assertEqual(state.v_scale_base, [0.01])

    def test_e4m3_midpoint(self):
        self.assertEqual(fp8(2**-10), 0.0)
        self.assertEqual(fp8(2**-9), 2**-9)
        self.assertEqual(fp8(256.0), 256.0)


if __name__ == "__main__":
    unittest.main()
