"""Stateful NumPy optimizers. Each step returns a fresh parameter array."""

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import ArrayLike

from qnn._numeric import FloatArray, real_array, scalar

type State = tuple[FloatArray, ...]


def _positive(value: float, name: str) -> float:
    value = scalar(value, name)
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _coefficient(value: float, name: str) -> float:
    value = scalar(value, name)
    if not 0 <= value < 1:
        raise ValueError(f"{name} must lie in [0, 1)")
    return value


class Optimizer(ABC):
    """Validate each proposed update before committing the state and step count."""

    def __init__(self, learning_rate: float) -> None:
        self.learning_rate = _positive(learning_rate, "learning_rate")
        self.reset()

    def reset(self) -> None:
        """Forget accumulated statistics and start the next step at t=1."""
        self._state: State = ()
        self._steps = 0

    @property
    def steps(self) -> int:
        """Number of successful parameter updates since reset."""
        return self._steps

    state_names: tuple[str, ...] = ()

    def snapshot(self) -> tuple[int, State]:
        """Copy the counter and accumulated arrays for a later restoration."""
        return self.steps, tuple(value.copy() for value in self._state)

    def restore(self, steps: int, state: State, shape: tuple[int, ...]) -> None:
        """Validate the entire snapshot before replacing any optimizer state."""
        if type(steps) is not int or steps < 0:
            raise ValueError("invalid optimizer step count")
        if len(state) != (len(self.state_names) if steps else 0):
            raise ValueError("incorrect number of optimizer arrays")
        arrays = tuple(real_array(value, "optimizer state").copy() for value in state)
        if any(a.shape != shape for a in arrays):
            raise ValueError("optimizer state shape mismatch")
        if isinstance(self, Adam) and arrays and np.any(arrays[1] < 0):
            raise ValueError("negative second moment")
        self._steps, self._state = steps, arrays

    @abstractmethod
    def _propose(self, gradient: FloatArray) -> tuple[FloatArray, State]:
        """Compute a descent direction and candidate state without side effects."""

    def step(self, parameters: ArrayLike, gradient: ArrayLike) -> FloatArray:
        """Apply a single update without modifying parameters or gradient."""
        params = real_array(parameters, "parameters")
        g = real_array(gradient, "gradient")
        if params.shape != g.shape:
            raise ValueError("parameter and gradient shapes must match")
        if any(s.shape != params.shape for s in self._state):
            raise ValueError("optimizer state shape differs, call reset() before reuse")

        # Never assign the new moments until every candidate value is finite.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            direction, state = self._propose(g)
            delta = self.learning_rate * direction
            updated = params - delta
        for value in state:
            real_array(value, "optimizer state")
        real_array(delta, "parameter update")
        result = real_array(updated, "updated parameters")
        self._state = state
        self._steps += 1
        return result


class GradientDescent(Optimizer):
    """Subtract learning_rate * gradient. SGD uses this same operation."""

    def _propose(self, gradient: FloatArray) -> tuple[FloatArray, State]:
        return gradient, ()


class Momentum(Optimizer):
    """Accumulate velocity as beta * previous_velocity + gradient."""

    state_names = ("velocity",)

    def __init__(self, learning_rate: float, beta: float = 0.9) -> None:
        super().__init__(learning_rate)
        self.beta = _coefficient(beta, "beta")

    @property
    def velocity(self) -> FloatArray | None:
        """Snapshot of the velocity, or None before the first successful step."""
        return self._state[0].copy() if self._state else None

    def _propose(self, gradient: FloatArray) -> tuple[FloatArray, State]:
        previous = self._state[0] if self._state else np.zeros_like(gradient)
        velocity = np.asarray(self.beta * previous + gradient)
        return velocity, (velocity,)


class Adam(Optimizer):
    """Adam with bias-corrected moments and epsilon outside the square root."""

    state_names = ("first_moment", "second_moment")

    def __init__(
        self,
        learning_rate: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
    ) -> None:
        super().__init__(learning_rate)
        self.beta1 = _coefficient(beta1, "beta1")
        self.beta2 = _coefficient(beta2, "beta2")
        self.epsilon = _positive(epsilon, "epsilon")

    @property
    def first_moment(self) -> FloatArray | None:
        """Snapshot of the uncorrected first moment, or None after reset."""
        return self._state[0].copy() if self._state else None

    @property
    def second_moment(self) -> FloatArray | None:
        """Snapshot of the uncorrected second moment, or None after reset."""
        return self._state[1].copy() if self._state else None

    def _propose(self, gradient: FloatArray) -> tuple[FloatArray, State]:
        m, v = self._state or (np.zeros_like(gradient), np.zeros_like(gradient))
        m_next = np.asarray(self.beta1 * m + (1 - self.beta1) * gradient)
        v_next = np.asarray(self.beta2 * v + (1 - self.beta2) * gradient**2)
        t = self.steps + 1
        m_hat = m_next / (1 - self.beta1**t)
        v_hat = v_next / (1 - self.beta2**t)
        direction = m_hat / (np.sqrt(v_hat) + self.epsilon)
        return np.asarray(direction), (m_next, v_next)
