"""행렬식의 면적 해석, Power Iteration, 사진의 저랭크 SVD 근사를 실험한다."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def polygon_area(points):
    """꼭짓점이 열인 (2, n) 다각형의 면적을 신발끈 공식으로 구한다."""
    x, y = points
    return 0.5 * abs(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))


def plot_transformations(output_path):
    """단위 원과 기준 반지름을 변환하고, 세 행렬의 행렬식과 측정 면적비를 반환한다."""
    theta = np.linspace(0, 2 * np.pi, 100, endpoint=False)
    circle = np.array([np.cos(theta), np.sin(theta)])
    closed_circle = np.column_stack((circle, circle[:, 0]))
    # (1, 0)은 x 전단 아래에서 고정되므로 세 변환에 모두 반응하는 점을 고른다.
    reference = np.array([np.cos(np.pi / 4), np.sin(np.pi / 4)])
    angle = np.deg2rad(45)
    transforms = {
        "Rotation (45°)": np.array([[np.cos(angle), -np.sin(angle)],
                                    [np.sin(angle), np.cos(angle)]]),
        "Scaling (2, 0.5)": np.diag([2.0, 0.5]),
        "Shear (k = 1)": np.array([[1.0, 1.0], [0.0, 1.0]]),
    }

    original_area = polygon_area(circle)
    before, after = "#245598", "#bc452d"
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.25))
    measurements = {}
    for ax, (name, matrix) in zip(axes, transforms.items()):
        transformed = matrix @ closed_circle
        det = float(np.linalg.det(matrix))
        ratio = polygon_area(transformed[:, :-1]) / original_area
        measurements[name] = (det, ratio)

        ax.plot(*transformed, color=after, linewidth=2.8, label="Transformed")
        ax.plot(*closed_circle, color=before, linestyle="--", linewidth=1.7,
                label="Original")
        for endpoint, color in [(reference, before), (matrix @ reference, after)]:
            ax.annotate("", xy=endpoint, xytext=(0, 0),
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=2.2,
                                        shrinkA=0, shrinkB=0))
        ax.set_aspect("equal")
        ax.set(xlim=(-2.22, 2.22), ylim=(-2.22, 2.22), xticks=range(-2, 3),
               yticks=range(-2, 3), title=name,
               xlabel=f"det(A) = {det:.3f}     area ratio = {ratio:.3f}")
        ax.set_axisbelow(True)
        ax.grid(alpha=0.22)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Linear maps of the unit circle", fontsize=16)
    fig.legend(handles[::-1], labels[::-1], loc="upper center",
               bbox_to_anchor=(0.5, 0.917), frameon=False, ncol=2)
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.14, top=0.75, wspace=0.23)
    fig.savefig(output_path, dpi=160, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return measurements


def power_iteration(matrix, tol=1e-10, max_iter=1000, seed=42):
    """절댓값이 가장 큰 실수 고유값, 단위 고유벡터, 반복 횟수를 반환한다.

    지배 고유값의 절댓값이 단독 최대이고 초기 벡터에 그 방향의 성분이 있어야 한다.
    Rayleigh 몫 λ = vᵀAv를 계산하고 잔차 ‖Av − λv‖를 기준으로 종료한다.
    """
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not matrix.size:
        raise ValueError("A nonempty square matrix is required.")
    if tol <= 0 or max_iter < 1:
        raise ValueError("tol and max_iter must be positive.")
    vector = np.random.default_rng(seed).normal(size=matrix.shape[0])
    vector /= np.linalg.norm(vector)
    scale = np.linalg.norm(matrix)
    if scale == 0:
        return 0.0, vector, 0

    product = matrix @ vector
    for step in range(1, max_iter + 1):
        norm = np.linalg.norm(product)
        if norm == 0:
            raise ValueError("The starting direction reached the null space.")
        vector = product / norm
        product = matrix @ vector
        eigenvalue = float(vector @ product)
        if np.linalg.norm(product - eigenvalue * vector) <= tol * scale:
            # v와 -v는 같은 고유방향이다. 주성분의 부호를 통일해 결과를 읽기 쉽게 한다.
            if vector[np.argmax(np.abs(vector))] < 0:
                vector = -vector
            return eigenvalue, vector, step
    raise RuntimeError("Power iteration did not converge within max_iter.")


def compress_image(image, k):
    """상위 min(k, m, n)개 특잇값에 해당하는 U, s, Vᵀ만 보관한다."""
    image = np.asarray(image, dtype=float)
    if image.ndim != 2 or not image.size:
        raise ValueError("A nonempty two-dimensional grayscale image is required.")
    if not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("k must be a positive integer.")
    u, singular_values, vt = np.linalg.svd(image, full_matrices=False)
    used = min(k, len(singular_values))
    return u[:, :used].copy(), singular_values[:used].copy(), vt[:used].copy()


def restore_image(u, singular_values, vt):
    """절단 SVD에서 A_k = U_k diag(s_k) V_kᵀ로 실수 픽셀값을 복원한다."""
    return (u * singular_values) @ vt


def plot_svd(image, output_path, ranks=(10, 50, 100)):
    """동일한 밝기 범위에서 원본과 각 근사를 그린 뒤 실제 k, RMSE, 계수 수를 반환한다."""
    fig, axes = plt.subplots(1, len(ranks) + 1, figsize=(3 * (len(ranks) + 1), 3.8),
                             squeeze=False)
    axes = axes[0]
    display = dict(cmap="gray", interpolation="nearest", vmin=0, vmax=1)
    axes[0].imshow(image, **display)
    axes[0].set_title("Original")
    axes[0].set_xlabel(f"{image.shape[1]} × {image.shape[0]} pixels")
    measurements = {}
    for ax, k in zip(axes[1:], ranks):
        u, s, vt = compress_image(image, k)
        restored = restore_image(u, s, vt)
        rmse = float(np.sqrt(np.mean((image - restored) ** 2)))
        measurements[k] = (len(s), rmse, u.size + s.size + vt.size)
        ax.imshow(restored, **display)
        ax.set_title(f"k = {k}" if k == len(s) else f"k = {k}  ({len(s)} available)")
        ax.set_xlabel(f"RMSE = {rmse:.4f}")
    for ax in axes:
        ax.set(xticks=[], yticks=[])
    fig.suptitle("Restoring a portrait with truncated SVD", fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output_path, dpi=160, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return measurements


def run(output_dir):
    """그림 두 장을 저장하고 면적비·지배 고유쌍·SVD 복원 오차를 검증한다."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    maps = plot_transformations(output_dir / "linear_transformations.png")
    for name, (det, ratio) in maps.items():
        error = abs(ratio - abs(det)) / abs(det)
        print(f"{name}: det={det:.6f}, area ratio={ratio:.6f}, error={100*error:.3g}%")
        assert error <= 0.01, name

    matrix = np.array([[4.0, 1.0], [1.0, 3.0]])
    value, vector, steps = power_iteration(matrix)
    # np.linalg.eig는 독립 검증에만 사용한다.
    values_ref, vectors_ref = np.linalg.eig(matrix)
    dominant = np.argmax(np.abs(values_ref))
    value_ref = float(values_ref[dominant].real)
    relative_error = abs(value - value_ref) / abs(value_ref)
    alignment = abs(vector @ vectors_ref[:, dominant])
    print(f"Power iteration: λ={value:.9f}, v={vector}, steps={steps}")
    print(f"NumPy eig: λ={value_ref:.9f}, relative error={100*relative_error:.3g}%, "
          f"|v·v_ref|={alignment:.9f}")
    assert relative_error <= 0.05 and np.isclose(alignment, 1)

    path = Path(__file__).resolve().parents[1] / "data" / "grace_hopper_64.png"
    image = np.asarray(plt.imread(path), dtype=float)
    assert image.shape == (64, 64)
    svd = plot_svd(image, output_dir / "svd_compression.png")
    errors = []
    for k, (used, rmse, coefficients) in svd.items():
        print(f"SVD k={k}: used={used}, RMSE={rmse:.8g}, "
              f"stored coefficients={coefficients}/{image.size}")
        errors.append(rmse)
    assert np.all(np.diff(errors) <= 0) and errors[-1] < 1e-12


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[1] / "outputs")
