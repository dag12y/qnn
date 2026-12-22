"""Hand-calculated updates, optimizer state transitions and failure recovery."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from qnn.learning import Adam, GradientDescent, Momentum

OPTIMIZERS = [GradientDescent, Momentum, Adam]


def test_gradient_descent_exact_update() -> None:
    opt = GradientDescent(0.25)
    result = opt.step([[1, 2], [3, 4]], [[4, 0], [-2, 1]])
    assert_allclose(result, [[0, 2], [3.5, 3.75]], atol=1e-14, rtol=0)
    assert opt.steps == 1


def test_momentum_uses_unscaled_gradient_and_persists() -> None:
    opt = Momentum(0.1, beta=0.5)
    assert opt.velocity is None
    first = opt.step([1, 2], [2, -4])
    assert_allclose(first, [0.8, 2.4], atol=1e-14, rtol=0)
    assert_allclose(opt.velocity, [2, -4], atol=1e-14)
    second = opt.step(first, [3, 1])
    assert_allclose(opt.velocity, [4, -1], atol=1e-14)
    assert_allclose(second, [0.4, 2.5], atol=1e-14)
    assert_allclose(opt.step(second, [0, 0]), [0.2, 2.55], atol=1e-14)
    assert opt.steps == 3


def test_adam_default_first_step_bias_correction() -> None:
    opt = Adam()
    result = opt.step([1.0, -2.0], [2.0, -3.0])
    expected = [1 - 0.001 * 2 / (2 + 1e-8), -2 + 0.001 * 3 / (3 + 1e-8)]
    assert_allclose(result, expected, atol=1e-14, rtol=0)
    assert_allclose(opt.first_moment, [0.2, -0.3], atol=1e-14, rtol=0)
    assert_allclose(opt.second_moment, [0.004, 0.009], atol=1e-14, rtol=0)
    assert opt.steps == 1


def test_adam_second_step_bias_correction_and_epsilon_placement() -> None:
    opt = Adam(learning_rate=0.2, beta1=0.5, beta2=0.75, epsilon=0.1)
    first = opt.step(1.0, 2.0)
    assert first.shape == ()
    assert_allclose(first, 1 - 0.4 / 2.1, atol=1e-14, rtol=0)
    assert_allclose(opt.first_moment, 1.0, atol=1e-14)
    assert_allclose(opt.second_moment, 1.0, atol=1e-14)
    # m2 = 1/2 - 3/2 = -1 and v2 = 3/4 + 9/4 = 3.
    # Corrected moments at t=2 are -4/3 and 48/7.
    second = opt.step(first, -3.0)
    expected = first + 0.2 * (4 / 3) / (np.sqrt(48 / 7) + 0.1)
    assert_allclose(second, expected, atol=1e-14, rtol=0)
    assert_allclose(opt.first_moment, -1.0, atol=1e-14)
    assert_allclose(opt.second_moment, 3.0, atol=1e-14)
    assert opt.steps == 2


@pytest.mark.parametrize("factory", OPTIMIZERS)
def test_tensor_preservation_and_reset(factory) -> None:
    params = np.arange(12.0).reshape(2, 2, 3)
    grads = np.linspace(-1, 1, 12).reshape(params.shape)
    originals = params.copy(), grads.copy()
    params.flags.writeable = grads.flags.writeable = False
    opt = factory(0.1)
    unchanged = opt.step(params, np.zeros_like(params))
    assert_allclose(unchanged, params, atol=1e-14)
    assert not np.shares_memory(unchanged, params)
    assert opt.step(params, grads).shape == params.shape
    assert_array_equal(params, originals[0])
    assert_array_equal(grads, originals[1])
    opt.reset()
    assert opt.steps == 0
    fresh = factory(0.1)
    assert_allclose(opt.step([1], [0.8]), fresh.step([1], [0.8]), atol=1e-14, rtol=0)


@pytest.mark.parametrize("factory", [Momentum, Adam])
def test_shape_change_needs_explicit_reset(factory) -> None:
    opt = factory(0.1)
    opt.step([1, 2], [0.1, 0.2])
    with pytest.raises(ValueError, match="state shape"):
        opt.step([[1, 2]], [[0.3, 0.4]])
    assert opt.steps == 1
    opt.reset()
    assert opt.step([[1, 2]], [[0.3, 0.4]]).shape == (1, 2)


@pytest.mark.parametrize("factory", OPTIMIZERS)
def test_invalid_inputs_preserve_state(factory) -> None:
    opt, reference = factory(0.1), factory(0.1)
    opt.step([1], [0.5])
    reference.step([1], [0.5])
    for params, gradient in [([1], [[1]]), ([], []), ([np.nan], [0]), ([0], [np.inf])]:
        with pytest.raises(ValueError):
            opt.step(params, gradient)
    assert opt.steps == 1
    assert_allclose(
        opt.step([1], [0.2]), reference.step([1], [0.2]), atol=1e-14, rtol=0
    )


@pytest.mark.parametrize("factory", OPTIMIZERS)
def test_overflow_in_final_parameters_does_not_commit(factory) -> None:
    opt = factory(1.5e308)
    opt.step([0], [0])
    with pytest.raises(ValueError, match="finite"):
        opt.step([-1.6e308], [1])
    assert opt.steps == 1
    assert_allclose(opt.step([0], [0]), [0], atol=1e-14)


def test_adam_overflow_in_second_moment_is_atomic() -> None:
    opt = Adam()
    opt.step([0.0], [0.3])
    first, second = opt.first_moment, opt.second_moment
    with pytest.raises(ValueError, match="finite"):
        opt.step([0.0], [1e200])
    assert opt.steps == 1
    assert_array_equal(opt.first_moment, first)
    assert_array_equal(opt.second_moment, second)
    # Returning snapshots prevents callers from corrupting optimizer state.
    first.fill(np.nan)
    second.fill(np.nan)
    assert np.isfinite(opt.step([0.0], [0.2])).all()


@pytest.mark.parametrize("factory", OPTIMIZERS)
def test_bad_learning_rates(factory) -> None:
    for bad in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError, match="learning_rate"):
            factory(bad)
    for bad in (True, 1j, [0.01]):
        with pytest.raises(TypeError, match="learning_rate"):
            factory(bad)


@pytest.mark.parametrize("bad", [-0.1, 1, 1.2, np.nan, np.inf])
def test_invalid_moment_coefficients(bad) -> None:
    with pytest.raises(ValueError, match="beta"):
        Momentum(0.1, beta=bad)
    for name in ("beta1", "beta2"):
        with pytest.raises(ValueError, match=name):
            Adam(**{name: bad})


def test_zero_coefficients_and_bad_epsilon() -> None:
    assert_allclose(Momentum(0.1, beta=0).step(2, 3), 1.7, atol=1e-14)
    assert_allclose(
        Adam(0.1, beta1=0, beta2=0, epsilon=1).step(2, 3), 1.925, atol=1e-14
    )
    for bad in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError, match="epsilon"):
            Adam(epsilon=bad)


@pytest.mark.parametrize(
    "opt", [GradientDescent(0.1), Momentum(0.1, beta=0.7), Adam(0.12)]
)
def test_quadratic_convergence(opt) -> None:
    # f(x) = 0.5 (x0 - 1)² + 2 (x1 + 2)² has a unique minimum at (1, -2).
    params = np.array([4.0, 1.0])
    for _ in range(250):
        params = opt.step(params, [params[0] - 1, 4 * (params[1] + 2)])
    assert_allclose(params, [1, -2], atol=1e-4, rtol=0)
    assert opt.steps == 250
