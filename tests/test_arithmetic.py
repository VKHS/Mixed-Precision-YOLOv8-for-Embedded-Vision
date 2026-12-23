"""The integer arithmetic against real numbers, and its limits."""
import numpy as np
import pytest

import vectors
from y8mix import data
from y8mix.integers import POSITIONS, SHIFT_MAX, SHIFT_MIN, STEEPEST, Constants, classify, convolve, fold, maximum, requantise, run, silu, table
from y8mix.nets import TASKS, Net


@pytest.mark.parametrize("bits", [2, 4, 8])
def test_table_is_silu_and_rounding(bits):
    top = 2 ** bits - 1
    step = 6.0 / top
    zero = round(0.27846 / step)
    codes, first, width = table(step, zero, bits)
    v = first + width * np.arange(POSITIONS)
    assert (codes == np.clip(np.rint(silu(v) / step) + zero, 0, top)).all()
    assert codes[-1] == top and (np.diff(codes.astype(int)) <= 1).all()          # the last code is reached, none is left out


def test_fold_rounds_to_the_nearest_position():
    g = np.random.default_rng(0)
    scale, offset = 10 ** g.uniform(-3.5, 1.0, 200), g.uniform(-20000, 20000, 200)
    b, m, s = fold(scale, offset)
    assert (m < 1 << 17).all() and (s >= SHIFT_MIN).all() and (s <= SHIFT_MAX).all()
    a = g.integers(-50000, 50000, (500, 200))
    y = (a + b) * m.astype(np.int64) >> s
    want = scale * (a + offset)
    inside = np.abs(want) < 2000
    assert np.abs(y - want)[inside].max() < 0.5 + 2000 * 2.0 ** -13 + scale.max() / 2       # half a position, the bits of m, the rounding of b


def test_fold_refuses_what_the_shifter_cannot_do():
    fold([STEEPEST], [0.0])
    with pytest.raises(AssertionError):
        fold([STEEPEST * 1.01], [0.0])


def test_convolution_by_hand():
    g = np.random.default_rng(1)
    x, w = g.integers(0, 256, (1, 6, 6, 4)), g.integers(-127, 128, (3, 4, 3, 3))
    for stride in (1, 2):
        a = convolve(x, w, stride, 9)
        p = np.pad(x[0], ((1, 1), (1, 1), (0, 0)), constant_values=9)
        for (y, z, o), v in np.ndenumerate(a[0]):
            assert v == (p[stride * y:stride * y + 3, stride * z:stride * z + 3].transpose(2, 0, 1) * w[o]).sum()


def test_folded_first_layer_is_the_same_convolution():
    """3 x 3 with stride 2 over the picture equals 2 x 2 with stride 1 over its squares of 2 x 2 pixels."""
    g = np.random.default_rng(2)
    x, w = g.integers(0, 256, (1, 8, 8, 3)), g.integers(-7, 8, (2, 3, 3, 3))
    small = np.zeros((2, 12, 2, 2), int)
    for i in range(3):
        for j in range(3):
            small[:, 3 * (2 * ((i + 1) % 2) + (j + 1) % 2):][:, :3, (i + 1) // 2, (j + 1) // 2] = w[:, :, i, j]
    assert (convolve(x, w, 2, 0) == convolve(data.fold(x), small, 1, 0)).all()


def test_maximum_and_addition():
    x = np.random.default_rng(3).integers(0, 16, (1, 7, 7, 2)).astype(np.uint8)
    m = maximum(x)
    for (_, y, z, c), v in np.ndenumerate(m):
        assert v == x[0, max(0, y - 2):y + 3, max(0, z - 2):z + 3, c].max()


@pytest.mark.parametrize("task", TASKS)
def test_random_networks_never_overflow(task):
    for text in ("8/8", "4/4", "2/8"):
        assert vectors.network(task, text, seed=4).check() < 1 << 24


def test_precision_text():
    n = Net("cifar10")
    assert n.precision("4/8") == [(4, 8)] * 5
    assert n.precision("8/8 4/8 4/4 4/4 8/8")[1] == (4, 8)
    with pytest.raises(ValueError):
        n.precision("8/8 4/4")


def test_area_average_is_exact():
    x = np.random.default_rng(5).integers(0, 256, (1, 12, 12, 3)).astype(np.uint8)
    y = data.resize(x, 4)
    assert (y[0, 1, 2] == (x[0, 3:6, 6:9].astype(int).sum((0, 1)) + 4) // 9).all()
    assert (data.resize(x, 12) == x).all()
