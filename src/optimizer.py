"""Compare first- and second-order updates on f(x, y) = x² + a y²."""

from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


COLORS = {
    "Vanilla GD": "#255A96",
    "Momentum": "#C05A19",
    "Adam": "#207C62",
    "Newton": "#704A97",
}


class VanillaGD:
    """Gradient descent with a constant, positive learning rate."""

    def __init__(self, lr=0.1):
        """Set the step size α in p_next = p − α ∇f(p)."""
        if lr <= 0:
            raise ValueError("lr must be positive")
        self.lr = lr

    def step(self, point, grad):
        """Return one gradient update without modifying the input point."""
        return point - self.lr * grad


class Momentum(VanillaGD):
    """Heavy-ball momentum with zero initial velocity, for one trajectory."""

    def __init__(self, lr=0.1, beta=0.9):
        """Store the step size and the fraction of the previous update retained."""
        super().__init__(lr)
        if not 0 <= beta < 1:
            raise ValueError("beta must be in [0, 1)")
        self.beta = beta
        self.velocity = 0.0

    def step(self, point, grad):
        """Apply v_t = β v_(t−1) − α g_t and p_t = p_(t−1) + v_t."""
        self.velocity = self.beta * self.velocity - self.lr * grad
        return point + self.velocity


class Adam(VanillaGD):
    """Adaptive moment estimation with bias correction, for one trajectory."""

    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        """Initialize the gradient and squared-gradient moving averages at zero."""
        super().__init__(lr)
        if not (0 <= beta1 < 1 and 0 <= beta2 < 1 and epsilon > 0):
            raise ValueError("betas must be in [0, 1) and epsilon must be positive")
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.first = 0.0
        self.second = 0.0
        self.t = 0

    def step(self, point, grad):
        """Apply p_t = p_(t−1) − α m_hat / (sqrt(v_hat) + ε) coordinatewise."""
        self.t += 1
        self.first = self.beta1 * self.first + (1 - self.beta1) * grad
        self.second = self.beta2 * self.second + (1 - self.beta2) * grad**2
        first_hat = self.first / (1 - self.beta1**self.t)
        second_hat = self.second / (1 - self.beta2**self.t)
        return point - self.lr * first_hat / (np.sqrt(second_hat) + self.epsilon)


class Newton:
    """Full Newton step. Positive-definite H makes −H⁻¹g a descent direction."""

    def __init__(self, hessian):
        """Accept a callable returning the analytical Hessian at a point."""
        self.hessian = hessian

    def step(self, point, grad):
        """Solve H(p) d = ∇f(p) for d, then return p − d."""
        direction = np.linalg.solve(self.hessian(point), grad)
        return point - direction


def quadratic(points, y_weight=1.0):
    """Evaluate f(x,y) = x² + a y² for points whose last axis holds (x,y)."""
    points = np.asarray(points)
    return points[..., 0] ** 2 + y_weight * points[..., 1] ** 2


def quadratic_gradient(point, y_weight=1.0):
    """Return the analytical gradient (2x, 2ay) at the given point."""
    return np.asarray(point) * np.array([2.0, 2.0 * y_weight])


def quadratic_hessian(point, y_weight=1.0):
    """Return H = diag(2, 2a), which is constant at every point."""
    return np.diag([2.0, 2.0 * y_weight])


def optimize(optimizer, gradient, initial, steps):
    """Run a fresh optimizer and return the initial point and every subsequent iterate."""
    point = np.array(initial, dtype=float, copy=True)
    path = [point]
    for _ in range(steps):
        point = optimizer.step(point, gradient(point))
        path.append(point)
    return np.stack(path)


def settling_step(losses, threshold):
    """Return the first index from which all recorded losses are finite and ≤ threshold."""
    losses = np.asarray(losses)
    within_threshold = np.isfinite(losses) & (losses <= threshold)
    violations = np.flatnonzero(~within_threshold)
    index = int(violations[-1] + 1) if violations.size else 0
    return index if index < len(losses) else None


def _contours(ax, weight, limit):
    """Draw equally scaled axes and label contours in objective-value units."""
    axis = np.linspace(-limit, limit, 220)
    xx, yy = np.meshgrid(axis, axis)
    levels = np.array([1, 4, 12, 32, 75, 160, 320, 640, 1200])
    heights = quadratic(np.stack((xx, yy), axis=-1), weight)
    contours = ax.contour(xx, yy, heights, levels=levels[levels < heights.max()],
                          colors="#A7B0B8", linewidths=0.8)
    ax.clabel(contours, fmt="%g", fontsize=7)
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), xlabel="x", ylabel="y")
    ax.set_aspect("equal")


def plot_convergence_paths(ax, paths, y_weight=1.0):
    """Overlay GD and Momentum paths on contours of the quadratic objective."""
    largest = max(np.abs(path).max() for path in paths.values())
    _contours(ax, y_weight, 1.15 * largest)
    # On the circular objective both methods stay on y=x. Different markers and
    # widths keep their shared segment visible, while the history shows timing.
    for name, marker, width in [("Vanilla GD", "o", 2.7), ("Momentum", "x", 1.2)]:
        path = paths[name]
        ax.plot(*path.T, linestyle=":", marker=marker, markevery=slice(1, 6),
                ms=4, lw=width, color=COLORS[name], label=name)
    start = paths["Vanilla GD"][0]
    ax.scatter(*start, s=52, marker="s", facecolor="white", edgecolor="#273746",
               zorder=4, label="Start")
    ax.scatter(0, 0, s=65, marker="*", c="#20232A", zorder=5, label="Minimum")
    ax.legend(loc="lower left", fontsize=8, framealpha=0.94)


def _save_paths(output_dir, circle, ellipse):
    """Pair each spatial comparison with its objective history to show timing."""
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.4), constrained_layout=True)
    for row, (weight, rate, paths) in enumerate([(1, 0.1, circle), (10, 0.099, ellipse)]):
        ax_path, ax_loss = axes[row]
        plot_convergence_paths(ax_path, paths, weight)
        formula = r"$x^2+y^2$" if weight == 1 else r"$x^2+10y^2$"
        ax_path.set_title(f"{formula}   |   learning rate {rate:g}", fontsize=12)
        for name, path in paths.items():
            ax_loss.semilogy(quadratic(path, weight), color=COLORS[name], label=name)
        ax_loss.set(title="Objective after each update", xlabel="Updates",
                    ylabel="Objective value (log scale)")
        ax_loss.grid(True, alpha=0.25)
        ax_loss.legend()
    fig.suptitle("Gradient descent and momentum from (5, 5)   |   momentum β = 0.9",
                 fontsize=15)
    fig.savefig(output_dir / "optimizer_paths.png", dpi=155)
    plt.close(fig)


def _save_learning_rates(output_dir, initial):
    """Verify the exact GD recurrence and illustrate its divergent spatial path."""
    fig, (ax_x, ax_path) = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
    steps = np.arange(11)
    experiments = [(0.1, "contracts"), (0.5, "one step"), (0.75, "alternates, contracts"),
                   (1.0, "period two"), (1.1, "alternates, diverges")]
    palette = ["#255A96", "#207C62", "#A85617", "#704A97", "#B03542"]
    for (rate, behavior), color in zip(experiments, palette):
        path = optimize(VanillaGD(rate), quadratic_gradient, initial, int(steps[-1]))
        expected = (1 - 2 * rate) ** steps[:, None] * initial
        np.testing.assert_allclose(path, expected, rtol=1e-12, atol=1e-12)
        ax_x.plot(steps, path[:, 0], marker=".", color=color, label=f"{rate:g}  {behavior}")
    ax_x.set(title="Signed coordinate after each update", xlabel="Updates",
             ylabel="x  (y follows the same sequence)", xticks=steps)
    ax_x.legend(loc="upper left", fontsize=8)
    ax_x.grid(True, alpha=0.25)
    diverging = optimize(VanillaGD(1.1), quadratic_gradient, initial, 6)
    _contours(ax_path, 1.0, np.abs(diverging).max() * 1.2)
    ax_path.plot(*diverging.T, color=palette[-1], linestyle=":", marker="o", ms=4)
    for t, point in enumerate(diverging):
        ax_path.annotate(str(t), point, xytext=(3, -11), textcoords="offset points",
                         color="#8A2431", fontsize=8)
    ax_path.set_title("Divergence at 1.1   |   labels show update number")
    fig.suptitle(r"Learning rate on $x^2+y^2$   |   $p_{t+1}=(1-2\alpha)p_t$", fontsize=15)
    fig.savefig(output_dir / "optimizer_learning_rates.png", dpi=155)
    plt.close(fig)


def _ellipse_paths(initial, rate, steps):
    """Run the four methods on the same ellipse with fresh optimizer states."""
    optimizers = {"Vanilla GD": VanillaGD(rate), "Momentum": Momentum(rate),
                  "Adam": Adam(rate), "Newton": Newton(partial(quadratic_hessian, y_weight=10))}
    gradient = partial(quadratic_gradient, y_weight=10)
    return {name: optimize(opt, gradient, initial, steps) for name, opt in optimizers.items()}


def _save_speed(output_dir, cases, threshold):
    """Plot actual losses, including zero, and report threshold settling steps."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), constrained_layout=True, sharey=True)
    results = {}
    for ax, (rate, paths) in zip(axes, cases.items()):
        results[rate] = {}
        for name, path in paths.items():
            losses = quadratic(path, 10)
            step = settling_step(losses, threshold)
            results[rate][name] = step
            ax.plot(losses, color=COLORS[name], label=f"{name}  ({step})")
        ax.axhline(threshold, ls=":", lw=1, color="#31343A")
        ax.set_yscale("symlog", linthresh=threshold / 10)
        ax.set(title=f"First-order learning rate {rate:g}", xlabel="Updates", xlim=(-4, 500))
        ax.legend(title="Updates to settle", fontsize=8)
        ax.grid(True, alpha=0.22)
    axes[0].set_ylabel("Objective value  (linear below 0.00001)")
    fig.suptitle(r"Speed on $x^2+10y^2$ from (5, 5)   |   settle = stay at or below $10^{-4}$ through update 500",
                 fontsize=13)
    fig.savefig(output_dir / "optimizer_speed.png", dpi=155)
    plt.close(fig)
    return results


def run(output_dir):
    """Save three figures, verify the required checks, and return measured values."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    initial = np.array([5.0, 5.0])
    circle = {name: optimize(opt, quadratic_gradient, initial, 100)
              for name, opt in [("Vanilla GD", VanillaGD(0.1)), ("Momentum", Momentum(0.1))]}
    radius = np.linalg.norm(circle["Vanilla GD"][-1])
    np.testing.assert_allclose(circle["Vanilla GD"][-1], initial * 0.8**100, atol=1e-18)
    assert radius < 0.1
    print(f"원형 GD | lr=0.1, 100회 좌표 {circle['Vanilla GD'][-1]}, 반경 {radius:.6g} < 0.1")
    _save_learning_rates(output_dir, initial)
    print("원형 GD의 좌표 배율은 1−2α이다. 0<α<1이면 수렴하며 α=0.5에서는 한 번에 "
          "원점에 도달한다. α=0.75이면 교대 수렴, α=1이면 두 점을 왕복하고 "
          "α>1이면 교대 발산한다(예: α=1.1).")

    cases = {rate: _ellipse_paths(initial, rate, 500) for rate in (0.05, 0.099)}
    for paths in cases.values():
        np.testing.assert_array_equal(paths["Newton"][1], [0.0, 0.0])
    ellipse = {name: cases[0.099][name][:101] for name in circle}
    _save_paths(output_dir, circle, ellipse)
    results = _save_speed(output_dir, cases, threshold=1e-4)
    for rate, counts in results.items():
        print(f"타원형 | lr={rate}, f≤1e-4를 500회까지 유지한 최초 회차 | {counts}")
    print("타원에서 α=0.099인 GD는 y 방향에서 매번 −0.98배가 되어 진동이 오래간다. "
          "Momentum은 이 조건에서 더 빨리 안정화된다. α=0.05에서는 GD가 더 빠르다.")
    print("Adam은 좌표별 기울기의 제곱 평균으로 보폭을 조정한다. 초기 기울기 (10, 100)에서도 "
          "첫 보폭은 두 좌표 모두 약 α다. Newton은 H=diag(2,20)으로 곡률을 보정해 "
          "한 번에 도달하지만 각 단계에 Hessian과 선형계 풀이가 필요하다.")
    return {"circle_radius_100": float(radius), "ellipse_settling_steps": results}
