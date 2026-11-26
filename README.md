# Optimization via Gradient Flows and Continuous Dynamical Systems

Source code and numerical results supporting the undergraduate thesis **Estudo comparativo de métodos de otimização via fluxos gradientes e sistemas dinâmicos contínuos** (*A Comparative Study of Optimization Methods via Gradient Flows and Continuous Dynamical Systems*).

This project examines gradient and Newton flows, their discretizations, and the connections among stability, stiffness, sensitivity, robustness, and computational cost.

> **Language note:** This documentation is in English. **Comments in the source code and captions, legends, axis labels, and other text within the generated figures are in Brazilian Portuguese (pt-BR).** The figures were kept in their original language to match those used in the thesis.

**[Full reproduction instructions](REPRODUCAO.md)** · [GitHub repository](https://github.com/bealucia/optimization-via-gradient-flows)

## Quick start

**Python 3.12** is recommended (the archived results were generated with Python 3.12.10). Run the following commands from the **repository root**:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest -q
```

Generate the results of all four thesis experiments:

```bash
python -m src.experiments.exp1_quadratic
python -m src.experiments.exp2_robustness_sensitivity --analise principais
python -m src.experiments.exp3_performance
python -m src.experiments.exp4_newton_saddle
```

> **Caution:** These commands write to `results/` and may overwrite existing output files. Back up that directory before rerunning the experiments if you want to preserve the archived results.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/problems/` | Objective functions, gradients, and Hessians |
| `src/methods/` | Forward Euler (FE), backward Euler (BE), Newton methods, and implicit solvers |
| `src/analysis/` | Sensitivity calculations and perturbation bounds |
| `src/experiments/` | Executable modules for the four experiments |
| `tests/` | Automated tests (`pytest`) |
| `results/exp*/figures/` | Generated PNG figures |
| `results/exp*/tables/` | CSV data and comparison tables |
| `results/exp*/logs/` | Configurations, parameters, and metadata |

## Experiments

| Experiment | Module | Main focus |
| --- | --- | --- |
| 1 | `exp1_quadratic` | Spectral stability, trajectory geometry, temporal error, and stiffness |
| 2 | `exp2_robustness_sensitivity` | Contraction, perturbations, coordinate coupling, and sensitivity |
| 3 | `exp3_performance` | Conditioning and computational cost of FE and BE in least-squares problems |
| 4 | `exp4_newton_saddle` | Flows near saddle points, the hybrid strategy, and fully implicit Newton |

The archived PNG figures and CSV files allow readers to inspect the reported results without rerunning the experiments. See **[REPRODUCAO.md](REPRODUCAO.md)** for detailed commands, verification guidance, and a list of the exact figures included in the thesis.

**Benchmark note:** Execution times and the selection of the fastest linear solver depend on the hardware, numerical libraries, and system workload. Archived timing values are not universal properties of the algorithms.
