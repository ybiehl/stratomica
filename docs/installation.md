# Installation

Stratomica requires Python 3.10 or newer and runs on Linux, macOS and Windows.

## Install with pip

```bash
pip install git+https://github.com/ybiehl/stratomica.git
```

This installs the library together with its dependencies: NumPy, SciPy,
pandas, scikit-learn, PyTorch (used by the SIB solver), Numba (used by the
SUBSTRA samplers) and joblib.

## Requirements and notes

- **PyTorch** is the largest dependency (a few hundred megabytes). The CPU
  build that pip selects by default is sufficient; no GPU is used.
- **Numba** compiles the SUBSTRA samplers the first time they run in a Python
  session, which adds a few seconds to the first `train` call. Later calls in
  the same session are not affected.
- **Parallel fits** (`tune`, `train_consensus`) use separate processes. On
  macOS and Windows, call these functions from inside an
  `if __name__ == "__main__":` block when running a script.

## Verifying the installation

```python
import sib_py_fast, substra_py, substra_py_gaussian
print(sib_py_fast.__version__)
```

The {doc}`quickstart` shows a complete fit-and-predict example for each
algorithm.
