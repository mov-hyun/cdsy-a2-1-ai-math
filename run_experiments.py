"""저장소 루트에서 수학 실험과 두 노트북을 순서대로 다시 실행한다."""

from pathlib import Path

import matplotlib
import nbformat
import numpy as np
from nbclient import NotebookClient

matplotlib.use("Agg")

from src import calculus, linear_algebra, optimizer


ROOT = Path(__file__).resolve().parent


def execute_notebook(path):
    """새 Python 커널에서 모든 셀을 실행한 뒤 검증된 결과를 저장한다."""
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(
        notebook,
        kernel_name="python3",
        timeout=120,
        record_timing=False,
        resources={"metadata": {"path": str(path.parent)}},
    )
    client.execute()
    nbformat.validate(notebook)
    nbformat.write(notebook, path)
    print(f"노트북 검증 완료 | {path.name}", flush=True)


def main():
    """모듈 검산, PNG 생성, 노트북 재실행을 한 번에 수행한다."""
    np.random.seed(42)
    output_dir = ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)
    for module in (linear_algebra, calculus, optimizer):
        print(f"\n[{module.__name__}]", flush=True)
        module.run(output_dir)
    for filename in ("backprop_derivation.ipynb", "probability_loss.ipynb"):
        execute_notebook(ROOT / "notebooks" / filename)


if __name__ == "__main__":
    main()
