"""중심차분으로 미분하고 기울기와 등고선의 관계를 확인한다."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def central_difference(function, x, h=1e-5):
    """스칼라 함수의 미분을 [f(x+h) - f(x-h)] / (2h)로 근사한다."""
    if not np.isfinite(h) or h <= 0:
        raise ValueError("h must be finite and positive")
    return (function(x + h) - function(x - h)) / (2 * h)


def numerical_gradient(function, point, h=1e-5):
    """각 좌표만 h만큼 움직여 벡터 입력 함수의 편미분을 계산한다."""
    point = np.asarray(point, dtype=float)
    if point.ndim != 1:
        raise ValueError("point must be a coordinate vector")
    gradient = np.empty_like(point)
    for axis, direction in enumerate(np.eye(point.size)):
        gradient[axis] = central_difference(
            lambda step: function(point + step * direction), 0.0, h
        )
    return gradient


def squared_radius(point):
    """2차 함수 f(x,y) = x² + y²의 값을 점 또는 격자에서 계산한다."""
    x, y = point
    return x**2 + y**2


def plot_gradient(output_path):
    """등고선 위의 중심차분 기울기를 그리고 접선과의 내적 오차를 반환한다."""
    axis_values = np.linspace(-3, 3, 241)
    x, y = np.meshgrid(axis_values, axis_values)
    angles = np.arange(8) * np.pi / 4
    unit_vectors = np.column_stack((np.cos(angles), np.sin(angles)))
    points = np.concatenate((unit_vectors, 2 * unit_vectors))
    gradients = np.array([numerical_gradient(squared_radius, p) for p in points])
    np.testing.assert_allclose(gradients, 2 * points, rtol=0, atol=1e-8)

    # 원의 접선 (-y, x)와 반지름 방향 (2x, 2y)의 내적은 0이다.
    tangents = np.column_stack((-points[:, 1], points[:, 0]))
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
    max_dot = np.max(np.abs(np.sum(gradients * tangents, axis=1)))
    np.testing.assert_allclose(max_dot, 0, rtol=0, atol=1e-8)

    fig, ax = plt.subplots(figsize=(6, 5.6), constrained_layout=True)
    contours = ax.contour(
        x, y, squared_radius((x, y)), levels=[0.25, 1, 2.25, 4, 6.25, 9],
        colors="#7C8D9E", linewidths=1,
    )
    ax.clabel(contours, fmt="%g", fontsize=9, manual=[
        (0.2, 0.46), (0.38, 0.92), (0.57, 1.39), (0.77, 1.85),
        (0.96, 2.31), (1.15, 2.77),
    ])
    ax.scatter(*points.T, s=14, color="#0A756B")
    ax.quiver(
        *points.T, *gradients.T, angles="xy", scale_units="xy", scale=5,
        width=0.006, color="#0A756B", zorder=3,
    )
    ax.set(xlabel="x", ylabel="y", xlim=(-3, 3), ylim=(-3, 3), aspect="equal")
    ax.set_title("Gradients cross contours at right angles", loc="left", pad=12)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return float(max_dot)


def run(output_dir):
    """과제의 미분 오차 기준을 검증하고 기울기 그림을 저장한다."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    derivative = central_difference(lambda x: x**2, 3.0)
    np.testing.assert_allclose(derivative, 6, rtol=0, atol=1e-4)
    max_dot = plot_gradient(output_dir / "gradient_contours.png")
    print(f"f'(3) = {derivative:.10f}, 절대 오차 = {abs(derivative - 6):.2e}")
    print(f"기울기와 단위 접선의 최대 |내적| = {max_dot:.2e}")
