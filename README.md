# Mini-Qiskit with Tensor Networks

> **Project status: FROZEN / UNMAINTAINED**
>
> This educational reference is no longer actively maintained. Issues and pull requests may not receive a response.

Explore a small Qiskit-like circuit simulator implemented with TensorNetwork and TensorKrowch. The circuit classes are defined in the notebooks. The Python files provide helper functions.

## Installation

Install Git and Python 3.12. The pinned requirements include a CUDA 12.6 build of PyTorch and use the PyTorch CUDA package index. Downloading it can take significant time and disk space.

### Windows PowerShell

```powershell
git clone --branch notebook https://github.com/DOKOS-TAYOS/Mini-Qiskit_with_Tensor_Networks.git
Set-Location Mini-Qiskit_with_Tensor_Networks
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install notebook
python -m ipykernel install --user --name mini-qiskit --display-name "Python (Mini-Qiskit)"
python -m notebook
```

### Linux Bash

```bash
git clone --branch notebook https://github.com/DOKOS-TAYOS/Mini-Qiskit_with_Tensor_Networks.git
cd Mini-Qiskit_with_Tensor_Networks
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install notebook
python -m ipykernel install --user --name mini-qiskit --display-name "Python (Mini-Qiskit)"
python -m notebook
```

Select **Python (Mini-Qiskit)** in Jupyter. Activate the environment again when opening a new terminal. Stop Jupyter with Ctrl+C.

### CPU and GPU

The notebooks select CUDA when PyTorch reports it available and otherwise use CPU. CPU execution needs no quantum hardware or GPU. The pinned PyTorch package is a CUDA build even when running on CPU. GPU execution requires a compatible NVIDIA GPU and driver. A CPU-only PyTorch installation requires a separate environment and compatible dependency choices because the pinned CUDA version will not match a CPU wheel.

## Notebooks and execution order

1. Open `tensornetwork_introduction.ipynb` or `tensorkrowch_introduction.ipynb` for the corresponding introduction. Run cells from top to bottom.
2. Open `qiskit_from_scratch.ipynb` for TensorNetwork or `qiskit_from_scratch_tensorkrowch.ipynb` for TensorKrowch.
3. In the chosen circuit notebook, run the definition cells in order. With zero-based cell indices these are 3, 5, 7, 9, 11, 13 and 15. They define imports, helpers, `TNCircuit`, `QuantumRegister` and `QuantumCircuit`.
4. Run the examples below those definitions. After restarting the kernel, rerun the definitions first.

Do not import `QuantumCircuit` from `qiskit_from_scratch`. That name refers to a notebook, not an importable Python module. The helper modules are `auxiliary_functions` and `auxiliary_functions_tensorkrowch`.

## Bell state

After running the definitions in either circuit notebook, add a cell with

```python
qc = QuantumCircuit(2)
qc.h(0)
qc.cx(0, 1)
print(qc.state_vector())
```

The expected amplitudes in computational basis order are approximately `[0.70710678, 0, 0, 0.70710678]`, possibly displayed as complex numbers. This represents (|00⟩ + |11⟩)/√2.

## Representations

- `qc.contract(scheme="time", representation="statevector", eps=0)` contracts the full state. Its size grows exponentially with the number of qubits.
- `qc.contract(scheme="time", representation="MPS", eps=0.01)` uses a matrix product state with compression tolerance. Memory depends on bond dimensions and entanglement. Compression can introduce approximation error.
- The `space` scheme is available for dense statevectors. MPS spatial contraction is not implemented.

The simulator supports a limited gate set and does not implement measurement, classical registers or noise models.

## License

This independent educational project is licensed under the [MIT License](LICENSE). It is not affiliated with IBM or Qiskit. See [NOTICE](NOTICE) for third-party notices.
