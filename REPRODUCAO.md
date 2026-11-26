# Reproducing the Thesis Experiments

This guide explains **how to run the code included in this repository** and locate the outputs used in the undergraduate thesis. Run all commands from the **repository root**, which contains `requirements.txt`, `src/`, `tests/`, and `results/`.

Repository: <https://github.com/bealucia/optimization-via-gradient-flows>.

> **Language note:** This guide is in English, but **source-code comments and the captions, legends, axis labels, and other text embedded in the PNG figures are in Brazilian Portuguese (pt-BR)**. The original figure text is intentionally unchanged so that the outputs match the thesis. Filenames, command-line arguments, and output paths also retain their original names, some of which are Portuguese.

## 1. Environment and installation

The experiments use **Python 3.12**, NumPy, SciPy, and Matplotlib; automated tests use `pytest`. The versions specified in `requirements.txt` are minimum requirements, **not a fully pinned dependency lockfile**.

```bash
# Clone the repository if it is not already available locally:
git clone https://github.com/bealucia/optimization-via-gradient-flows.git
cd optimization-via-gradient-flows

# Create an isolated Python environment:
python -m venv .venv
```

Activate the environment using the command appropriate for your operating system:

```bash
# Linux / macOS
source .venv/bin/activate

# Windows PowerShell (use this instead of the previous command)
.\.venv\Scripts\Activate.ps1
```

Install dependencies and run the initial checks:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest -q
```

If `python` selects a different version, use `python3.12` when creating the virtual environment on Linux/macOS, or `py -3.12` on Windows when available. To work from a downloaded ZIP, extract it and open a terminal in the directory containing `src/`.

**Environment recorded in the original run:** `results/exp3_performance/logs/config.json` reports Python **3.12.10**, NumPy **2.4.4**, SciPy **1.18.1**, and Matplotlib **3.11.2** on **Windows 11**. This is a record of the collection environment, not a guarantee that the exact same versions will be available on every platform.

## 2. Running all four experiments

```bash
python -m src.experiments.exp1_quadratic
python -m src.experiments.exp2_robustness_sensitivity --analise principais
python -m src.experiments.exp3_performance
python -m src.experiments.exp4_newton_saddle
```

These commands generate the main analyses reported in the thesis. No notebooks or manual file copying are needed. The modules configure Matplotlib to render figures without requiring a graphical interface.

**Protect archived outputs:** Rerunning the experiments may overwrite CSV, PNG, and configuration files with the same names. Back up `results/` before reproducing the experiments if you wish to preserve the original data. Benchmark timings are machine-dependent; do not expect the measured milliseconds to match the thesis exactly.

### Experiment 1 — Stability and stiffness

**Run:**

```bash
python -m src.experiments.exp1_quadratic
```

**Output directory:** `results/exp1_quadratic/{figures,tables,logs}/`.

The experiment examines FE and BE amplification factors for a positive-definite quadratic objective, zigzag trajectories, integration error over a fixed time horizon, and iteration counts for stiff problems. To generate additional figures not included among the main thesis figures, run:

```bash
python -m src.experiments.exp1_quadratic --auxiliares
```

The file `logs/metodologia.txt` records step sizes, time horizons, tolerances, and estimated orders. The iteration-count comparison uses different step sizes for FE (`1.8/kappa`) and BE (`1`): it measures the work **required to reach a gradient tolerance**, not integration error at the same physical time.

### Experiment 2 — Contraction, robustness, and sensitivity

**Run the main analyses:**

```bash
python -m src.experiments.exp2_robustness_sensitivity --analise principais
```

**Output directory:** `results/exp2_robustness_sensitivity/{figures,tables,logs}/`.

The main mode generates cross-sensitivity, additive forcing, objective-function perturbation, and discrete-sensitivity experiments. Each analysis has configuration files in `logs/`, including `04_forcamento_config.json` and `06_sensibilidade_discreta_config.json`.

To include all optional analyses, use `--analise todos`. To run a single analysis, use, for example, `--analise forcamento` or `--analise sensibilidade_discreta`. The `--piloto` flag reduces **only** the extensive separable-objective tests; it does not provide a general fast mode for all analyses.

**Interpreting `05_variacao_funcao.png`:** Panel (a) compares two `epsilon` values of the coupled nonquadratic objective. Panel (b) instead compares the quadratic objective `q(x) = (x_1^2 + 2*x_2^2)/2` with its linearly perturbed version `q(x) - 0.14*x_1`. The two panels therefore use different baseline objectives.

**Interpreting `06_sensibilidade_discreta.png`:** The error reported in panel (b) is the norm of the error in the **entire first column** of the sensitivity matrix, not merely the entry `S_21`.

### Experiment 3 — Computational cost of FE and BE

**Full experimental grid:**

```bash
python -m src.experiments.exp3_performance
```

**Quick functional check (changes the experimental grid):**

```bash
python -m src.experiments.exp3_performance --piloto
```

**Output directory:** `results/exp3_performance/{figures,tables,logs}/`.

The full run uses two initial conditions, dimensions `n = 20, 60, 120`, condition numbers `kappa = 10, 100, 1000`, five timing measurements per configuration, gradient tolerance `||grad f(x)|| <= 1e-6`, a limit of 100,000 iterations, `h_FE = 1.8/kappa`, and `h_BE = 1`. Synthetic data are generated with random seed **2026**.

First, the experiment compares BE linear solvers (Cholesky, LU, QR, and SVD) over 18 configurations. Subject to accuracy checks, the selection is based on the geometric mean of each solver's median-time ratio relative to the fastest solver in each configuration. The script then compares **FE-direct**, **FE-Gram**, and the selected BE solver. Historical solver rankings may differ from those obtained on another computer.

Configurable arguments include `--dimensoes`, `--kappas`, `--repeticoes`, `--max-passos`, `--passo-eb`, and `--cenario`. For example:

```bash
python -m src.experiments.exp3_performance --dimensoes 20 --kappas 10 --repeticoes 2 --cenario extremos
```

**Important:** `--piloto` or changes to the experimental grid **do not reproduce the complete thesis benchmark conditions**. Timing measurements include method setup and execution loops but exclude synthetic-data generation, figure rendering, and output-file writing. The file `results/exp3_performance/logs/config.json` records the environment and solver selection.

**Provenance limitation:** The historical table `tables/04_equivalencia_backends.csv` is included in the original archive, but it **is not regenerated by the `main()` function in `exp3_performance.py`**, and the included modules do not provide a generator associated with that filename. It should not be described as an automatically reproducible output of the above commands.

### Experiment 4 — Newton flow and saddle points

**Full run:**

```bash
python -m src.experiments.exp4_newton_saddle
```

**Quick check:**

```bash
python -m src.experiments.exp4_newton_saddle --piloto
```

**Output directory:** `results/exp4_newton_saddle/{figures,tables,logs}/`.

To run one analysis at a time, use `--analise sela`, `--analise harder`, `--analise local`, `--analise sela_nq`, or `--analise tempo`. The default mode is `--analise todos`.

The **fully implicit Newton** routine solves `H(y)(y-x) + grad f(x) = 0` at every outer iteration and checks the numerical residual. The **hybrid strategy** uses a derivative threshold `|g'(s_k)| < 0.5`, checked at every outer iteration, to decide when to apply ten inner fixed-point iterations; otherwise, it takes a classical Newton step. For `sin(s)=0`, starting at `s_0=1.6`, the approximate implicit procedure is triggered only at the first outer step. This neither guarantees selection of a globally preferred root nor makes the switching rule invariant under rescaling of `g`.

The local slopes shown in Figure 4 are estimated using initial errors `<= 0.12`. Timing measurements are illustrative and may vary with hardware and numerical libraries.

## 3. Figures included in the thesis

The filenames below are relative to the `figures/` directory of the corresponding experiment. The original PNG outputs are included in the repository. **The titles, legends, axis labels, and other text in these figures remain in Portuguese.**

| Experiment | PNG used in the thesis |
| --- | --- |
| 1 | `01_estabilidade.png` |
| 1 | `02_geometria.png` |
| 1 | `04_rigidez_iteracoes.png` |
| 2 | `03_acoplada_sensibilidade.png` |
| 2 | `04_acoplada_forcamento.png` |
| 2 | `05_variacao_funcao.png` |
| 2 | `06_sensibilidade_discreta.png` |
| 3 | `01_condicionamento_iteracoes.png` |
| 3 | `03_razao_tempos_ef_eb.png` |
| 4 | `01_sela_fluxos_e_discretizacoes.png` |
| 4 | `03_newton_implicito_harder.png` |
| 4 | `04_convergencia_quadratica_local.png` |
| 4 | `05_sela_nao_quadratica.png` |

Other figures and tables under `results/` are supporting analyses or additional run outputs. Preserve the original results if you need to verify the values reported in the thesis.

## 4. Verification criteria and reproducibility limits

1. **Run the tests first:** `python -m pytest -q`. An earlier audit of the supplied ZIP passed **110 tests**, but this does not replace running them on your system.
2. **Inspect CSV and JSON files, not just PNGs.** Iteration counts, tolerances, residuals, and fitted convergence orders are more reliable checks than visual similarity alone.
3. **Allow for floating-point differences.** Changes in NumPy, SciPy, or BLAS/LAPACK implementations may affect the last few decimal places.
4. **Do not expect identical timing measurements.** Millisecond medians, solver rankings, and the number of fastest-solver wins depend on the CPU, operating system, BLAS library, thread count, and machine load.
5. **Keep evaluation metrics distinct.** Temporal-accuracy experiments compare solutions at a common physical time; cost experiments compare the computational effort required to reach a gradient tolerance, even when FE and BE use different step sizes.
6. **Record your environment.** When comparing a new run with the archived results, record Python, NumPy, SciPy, and Matplotlib versions, the operating system, BLAS configuration, and the JSON configuration files written by the experiments.

On machines using multithreaded BLAS, it can be useful to run a **separate benchmark series** with `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, and `OMP_NUM_THREADS=1`, all set **before launching Python**. This is an alternative experimental setup: its timings should not be mixed directly with timings collected under different settings.

The repository provides the implementations, recorded parameters, and archived outputs. **Mathematical reproducibility** (the same behavior within appropriate numerical tolerances) is different from **bit-for-bit reproducibility** of figures and timing measurements.
