# MSH Tensor Network Methods

Tensor-network (MPO/MPS) calculations for magnet–superconductor hybrid (MSH) systems and the Kitaev chain, built with
TensorBinding.jl on top of ITensors. Every tensor-network result is checked
against a dense reference: exact diagonalization or exact time evolution of the same model, in Julia or in the
Python/kwant notebooks.

## Notebooks

| Notebook | Language | What it does |
| --- | --- | --- |
| `msh_chain_tn.ipynb` | Julia | Single MSH chain as an MPO. LDOS by exact diagonalization and by TensorBinding's KPM at four snapshots of the spin ramp (fully topological → fully trivial), Majorana zero modes and the fermion mode (DMRG), charge difference ΔQ between the logical states and the time-dependent spin ramp (TDVP). Saves its results to `msh_chain_tn_results.npz`. |
| `msh_chain_python_ed.ipynb` | Python | Dense NumPy reference for `msh_chain_tn.ipynb`: same model, same ramp snapshots and protocols. Writes `msh_compare_python.npz`. |
| `msh_chain_compare.ipynb` | Python | Number-by-number comparison of the two MSH chain notebooks: loads `msh_chain_tn_results.npz` and `msh_compare_python.npz`, prints one ✓/✗ row per quantity (dense against dense to round-off, tensor networks against dense to their truncation error) and plots the overlays. |
| `msh_tjunctions_tn.ipynb` | Julia | Three-T-junction MSH array, with MPO/MPS methods only: MPO Hamiltonian (checked against the dense lattice matrix), subgap LDOS and Majoranas from DMRG, and the Z and X gates with partial-fusion readout (leakage of each mode, ΔQ, δn(x, t)) from TDVP. Ends with the cost of the tensor-network route and its scaling with system size. |
| `tjunctions_python_ed.ipynb` | Python | kwant/exact-diagonalization reference for `msh_tjunctions_tn.ipynb`: same geometry and protocols. Checks that kwant builds the same Hamiltonian as the TensorBinding MPO (`tb_reference/`), then the subgap LDOS, and the Z and X gates with partial fusion in the construction of the CZ, QFT and period-finding notebooks (`individual_MZMs`, `fix_unitary`, logical-state masks, full-basis Gauss–Legendre evolution): leakage, ΔQ and δn(x, t), and the cost of the dense route. Writes `tjunctions_python_ed_data/`. |
| `tjunctions_compare.ipynb` | Python | Number-by-number comparison of the two T-junction notebooks: LDOS, MPS/TDVP δn(x, t) and ΔQ(t), and the leakage and fusion quantities against the dense Python results (one ✓/✗ row each), plus the runtimes and the scaling of both methods with system size. |
| `msh_substrate/msh_substrate_tn.ipynb` | Julia | MSH chain on a 2D superconducting substrate, as an MPO in a 2D quantics encoding: zero modes, fermion mode and ΔQ by penalized DMRG, and their cost (time, memory, bond dimensions) as the substrate grows to 2048 × 2048 sites, at two parameter points (zero modes confined to the chain, and leaking into the substrate). |
| `msh_substrate/msh_substrate_python.ipynb` | Python | Dense and sparse reference for the substrate: dense `eigh`, and shift-invert Lanczos with SuperLU and with MUMPS; MUMPS memory and flop estimates; mask method vs single-mode charge difference; the μ × J × Δ scan that picks the second parameter point. |
| `msh_substrate/msh_substrate_scaling.ipynb` | Python | Cost of the tensor network against dense and sparse methods with system size: time, memory, accuracy, bond dimensions, fitted scaling and the crossover, at both parameter points. |
| `msh_substrate/msh_substrate_td_python.ipynb` | Python | Fusion ramp of the chain spins on the substrate, exact and sparse-matrix reference evolution (`expm_multiply`, midpoint rule): dense check, time step, leak and final-pair weights, Majorana matrix, and the cost of the sparse reference from 16 × 4 to 2048 × 2048 sites (MUMPS for the pairs). |
| `msh_substrate/msh_substrate_ldos_python.ipynb` | Python | LDOS of the chain on the substrate, dense and sparse reference: zero-bias LDOS from the zero modes, energy-resolved LDOS from dense diagonalization (small sizes) and from all subgap states by MUMPS shift-invert (256² to 1024²), per-site Chebyshev moments, and the figures comparing TN and sparse. |
| `msh_substrate/msh_substrate_ldos_tn.ipynb` | Julia | LDOS with tensor networks: zero-bias cuts read off the TN zero mode, the bond dimension of the Chebyshev MPOs (whole-map KPM), per-site KPM with Chebyshev MPSs, and all subgap levels by penalized DMRG on (H − σ)² + η², 256² to 2048². |
| `msh_substrate/msh_substrate_td_tn.ipynb` | Julia | The same ramp with two-site TDVP on the quantics MPO: against the exact evolution at small sizes, then 256 × 256 to 2048 × 2048 sites with SVD-cutoff and bond-dimension-cap scans, fidelity against the sparse reference and idle-machine step times. |
| `logical_gates_tn.ipynb` | Julia | Logical gates (√Z, Z, √X, X) of the T-junction array by the reduced method: the 4×4 Majorana matrix M from the TDVP overlaps cached by `msh_tjunctions_tn.ipynb`, and its spin representation on the zero-mode Fock space (signs and relative phases). No new time evolution. Writes `logical_gates_tn.csv`. |
| `logical_gates_python_ed.ipynb` | Python | Dense reference for the logical gates: the full-frame many-body amplitudes from a Pfaffian (generalized Wick theorem, as in the CZ and period-finding notebooks), including the probability that the bulk stays unexcited, against the reduced method from the same evolution, and against the tensor-network gates of `logical_gates_tn.csv`. |
| `kitaev_charge_difference.ipynb` | Julia | Kitaev chain: fermion mode from the DMRG Majorana doublet, KPM LDOS, McWeeny bulk projector with ϵF = −(E_mode + E_gap)/2, ΔQ versus topological length, and a time-dependent smoothstep ramp that fuses the Majoranas (TDVP, with TDVP and McWeeny bulk densities). |

## Documentation

Function references (PDF) in `docs/`. Each describes every function in its notebooks: method, inputs and outputs, numerical
settings, and the printed results and figures.

| File | Covers |
| --- | --- |
| `docs/kitaev_charge_difference_function_reference.pdf` | `kitaev_charge_difference.ipynb` |
| `docs/msh_chain_function_reference.pdf` | `msh_chain_tn.ipynb`, `msh_chain_python_ed.ipynb`, `msh_chain_compare.ipynb`, and the TensorBinding routines they use |
| `docs/msh_tjunctions_function_reference.pdf` | `msh_tjunctions_tn.ipynb`, `tjunctions_python_ed.ipynb`, `tjunctions_compare.ipynb` |
| `docs/msh_substrate_function_reference.pdf` | the seven notebooks in `msh_substrate/` and `msh_substrate/substrate_model.py`, `.jl` |
| `docs/msh_logical_gates_function_reference.pdf` | `logical_gates_tn.ipynb`, `logical_gates_python_ed.ipynb`, `tjunctions_model.py` |

`tjunctions_model.py` holds the Python model of the T-junction array (geometry, kwant system, protocols, Hamiltonian, zero-mode
construction and the Gauss–Legendre step), imported by `tjunctions_python_ed.ipynb` and `logical_gates_python_ed.ipynb`.

The LaTeX sources are in `docs/src/`; `docs/src/build.sh` rebuilds the PDFs from them and the notebook outputs (see
`docs/src/README.md`).

## Data files

Committed CSVs (small results that other notebooks read):

| File | Written by | Read by |
| --- | --- | --- |
| `msh_array_ldos_tn.csv` | `msh_tjunctions_tn.ipynb` | `tjunctions_compare.ipynb` |
| `msh_gate_density_tdvp_{Z,X}.csv`, `msh_gate_dQ_tdvp_{Z,X}.csv` | `msh_tjunctions_tn.ipynb` (TDVP, section 6) | `tjunctions_compare.ipynb` |
| `msh_tjunctions_tn_gates.csv`, `msh_tjunctions_tn_timing.csv` | `msh_tjunctions_tn.ipynb` (sections 8 and 9) | `tjunctions_compare.ipynb` |
| `msh_substrate/tn_zero_modes.csv`, `msh_substrate/tn_candidate.csv` | `msh_substrate_tn.ipynb` (sections 7, 8) | `msh_substrate_scaling.ipynb` |
| `msh_substrate/py_zero_modes.csv`, `py_mumps_estimates.csv`, `py_candidate.csv`, `py_mu_scan.csv` | `msh_substrate_python.ipynb` (sections 5, 6, 8) | `msh_substrate_scaling.ipynb` (all but the scan) |
| `msh_substrate/td_py_runs.csv`, `td_py_dQ.csv`, `td_py_dense.csv`, `td_py_dt.csv`, `td_py_large.csv`, `td_py_large_dQ.csv`, `td_py_step2048.csv`, `td_py_step_idle.csv` | `msh_substrate_td_python.ipynb` | itself, `msh_substrate_td_tn.ipynb` |
| `msh_substrate/td_tn_runs.csv`, `td_tn_dQ.csv`, `td_tn_large.csv`, `td_tn_large_series.csv`, `td_tn_step_idle.csv` | `msh_substrate_td_tn.ipynb` | itself |
| `msh_substrate/ldos_py_zerobias.csv`, `ldos_py_dense.csv`, `ldos_py_subgap.csv` | `msh_substrate_ldos_python.ipynb` | itself |
| `msh_substrate/ldos_tn_zerobias.csv`, `ldos_tn_chi_Tn.csv`, `ldos_tn_levels.csv`, `ldos_kpm_site.csv` | `msh_substrate_ldos_tn.ipynb` (and the sparse rows of `ldos_kpm_site.csv` from the Python notebook) | both LDOS notebooks |
| `logical_gates_tn.csv` | `logical_gates_tn.ipynb` | `logical_gates_python_ed.ipynb` |

Also committed, so that the two compare notebooks run from a fresh clone without rerunning anything:

| File | Written by | Read by |
| --- | --- | --- |
| `msh_chain_tn_results.npz` | `msh_chain_tn.ipynb` (last section) | `msh_chain_compare.ipynb` |
| `msh_compare_python.npz` | `msh_chain_python_ed.ipynb` | `msh_chain_compare.ipynb` |
| `tjunctions_python_ed_data/*.npz` | `tjunctions_python_ed.ipynb` | `tjunctions_compare.ipynb` |

Other caches and large outputs (`*.jls`, other `*.npz`, `*.npy`, `*.h5`, the figures in `*_data/`, `tb_reference/`) are not committed
(see `.gitignore`). The notebooks write them next to themselves on the first run and load them afterwards:

- `msh_chain_tn.ipynb`: `msh_chain_ldos_kpm_ramp.jls` (KPM LDOS, ~30 min), `msh_chain_charge.jls` (~10 min),
  `msh_chain_ramp.jls` (~4 min). Set the matching `RUN_*` flag to `true` to recompute. Its last section writes
  `msh_chain_tn_results.npz`.
- `msh_chain_python_ed.ipynb`: `msh_compare_python.npz`.
- `msh_tjunctions_tn.ipynb`: `msh_tjunctions_tdvp_{Z,X,F}.jls` (TDVP results, ~2.5 h with 6 threads; `RUN_TDVP = true` to recompute),
  `tdvp_progress.log` and `tdvp_status.txt` (progress of a TDVP run), `tb_reference/` (dense form of the MPO at four protocol points,
  ~21 MB, read by `tjunctions_python_ed.ipynb`), figures `nb_*.png`.
- `tjunctions_python_ed.ipynb`: `tjunctions_python_ed_data/` (LDOS, δn, gate results and timings as `.npz`, and figures).
- `logical_gates_python_ed.ipynb`: `logical_gates_python_ed_data/frames.npz` (the evolved full frames after one and two exchanges,
  ~30 min; `RUN_EVOLUTION = True` to recompute).

## Running

1. **Julia notebooks.** Julia 1.13. `Project.toml` and `Manifest.toml` pin the exact package versions (TensorBinding 0.3.0
   from the General registry, ITensors 0.9, ITensorMPS 0.3, Plots, NPZ, IJulia). The saved outputs of the
   Julia notebooks were produced with TensorBinding 0.3.0 (`msh_substrate/msh_substrate_ldos_tn.ipynb` was re-executed
   with 0.3.0 and reproduced its 0.2.0 outputs exactly). Long runs that the notebooks load from cache files (the T-junction
   Z/X TDVP, the substrate candidate scan, TDVP and LDOS runs in `msh_substrate/data/`) were computed with 0.2.0; one
   run of each kind was recomputed with 0.3.0 and agreed to the last bit (see "TensorBinding 0.3" below). From this
   directory:
   ```bash
   julia --project=. -e 'using Pkg; Pkg.instantiate()'
   julia --project=. -e 'using IJulia; installkernel("Julia MSH", "--project=@.")'
   ```
   The second line installs a Jupyter kernel that uses this project when a notebook is opened here. Select it in Jupyter
   (the notebooks' saved kernel name, `julia-1.13`, is only that of the machine they were run on).
2. **Python notebooks.** `environment.yml` (conda-forge) pins the versions used: Python 3.13, NumPy 2.3.5, SciPy 1.16.3,
   Matplotlib 3.10.6, kwant 1.5.0, python-mumps 0.0.4 (MUMPS 5.8, for `msh_substrate/`), numba, ipywidgets, tqdm and JupyterLab.
   ```bash
   conda env create -f environment.yml
   conda activate msh-tn
   ```
3. **MSH chain comparison.** `msh_chain_compare.ipynb` runs immediately on the committed `.npz` files and prints a ✓/✗
   table. To regenerate them, run `msh_chain_python_ed.ipynb` (about 4 minutes) and `msh_chain_tn.ipynb` (a few minutes
   with its caches), in either order, in this directory.
4. **T-junction array.** Run `msh_tjunctions_tn.ipynb` first; it writes `tb_reference/`. Its first run does the TDVP of section 6, about
   2.5 hours with six threads (start Jupyter with `JULIA_NUM_THREADS=6`; follow `tdvp_status.txt`); later runs load the cached results
   and take about 10 minutes (DMRG). Then run `tjunctions_python_ed.ipynb` (about 35 minutes) in the same directory, and finally
   `tjunctions_compare.ipynb`. The compare notebook alone runs immediately on the committed CSV and `.npz` files.
5. **Logical gates.** `logical_gates_tn.ipynb` needs the TDVP caches of `msh_tjunctions_tn.ipynb` (`msh_tjunctions_tdvp_{Z,X}.jls`) and runs
   in seconds; `logical_gates_python_ed.ipynb` evolves the full frame once (about 30 minutes, then cached) and reads `logical_gates_tn.csv`.
6. **Substrate scaling** (`msh_substrate/`). `msh_substrate_scaling.ipynb` runs immediately on the committed CSVs. To regenerate them,
   run `msh_substrate_tn.ipynb` first (it writes the check matrices in `msh_substrate/data/` that the Python notebook reads; about 3 hours,
   mostly the second parameter point), then `msh_substrate_python.ipynb` (about 20 minutes plus the large sparse runs; the MUMPS run at
   1024 × 1024 needs about 30 GB). Both resume from their CSVs when interrupted.
7. **Substrate time evolution** (`msh_substrate/`). Both notebooks run in minutes on the committed CSVs (all run flags are off). To
   regenerate, run `msh_substrate_td_python.ipynb` first (its saved states in `msh_substrate/data/` are the reference the TN notebook
   compares with; the large sparse runs take hours and up to 30 GB each), then `msh_substrate_td_tn.ipynb` with its run flags on (the
   small sizes take about half a day on 8 workers; the large-substrate runs were made one per process and take up to 16 hours each).
8. **Substrate LDOS** (`msh_substrate/`). Both notebooks run in about a minute on the committed CSVs, but their figures read the cuts and
   levels in `msh_substrate/data/ldos/`, which are not committed. To regenerate: `msh_substrate_ldos_python.ipynb` sections 2–5 (section 2
   needs the zero modes of the time-dependent Python notebook; the 1024² subgap runs need up to 46 GB), then `msh_substrate_ldos_tn.ipynb`
   (the subgap levels take 20 min to 2.3 h per size), then the Python notebook's section 6.

## Conventions

- **Model.** MSH chain: hopping t = 1, μ = −7, Rashba α = 0.9, s-wave Δ = 2.4, exchange J = 5.8. The phase is set by the
  spin texture θ = (−1)^(x+y)(π/2)f: f = 0 is ferromagnetic along ẑ (topological), f = 1 is the in-plane antiferromagnet
  (trivial).
- **Nambu basis.** The Julia/TensorBinding notebooks use (c↑, c↓, c†↑, c†↓) with MPO sites `[nambu; spin; pos₁ … pos_L]`.
  The Python/kwant notebooks use (c↑, c↓, c†↓, −c†↑). Spectra, LDOS, ΔQ and densities don't depend on the basis.
- **TDVP.** TensorBinding's `evolve_with_tdvp_timedep` needs `reverse_step = true` (the default since 0.3.0; the
  notebooks pass it explicitly).
- **TensorBinding 0.3.** Its builders default to `layout = :auto`, which in 1D puts the Nambu and spin sites after the
  position bits. The notebooks read `H.sites` as `[nambu; spin; pos…]`, so every `get_Hamiltonian` call passes
  `layout = :binary` (the 0.2 order). The T-junction and substrate MPOs are bitwise identical to 0.2.0, the chain MPOs
  agree to rounding (~1e-15; 0.3 sums the builders' terms exactly). The new default `product = :densitymatrix` of the
  KPM Chebyshev recursion moves the Kitaev gap estimate by 1.4e-4 (far below the KPM resolution) and changes the
  `get_ldos_spatial` error of `msh_chain_tn.ipynb` from 3.4e-6–3.4e-5 to 2.0e-6–7.4e-6, at about 0.6 times the run
  time of the 0.2 zip-up products (`product = :zipup`). McWeeny now stops at its truncation floor and warns
  (Kitaev notebook: 1.3e-8 against tol 1e-8). ΔQ, Majorana profiles, leakages and gate results agree to their
  printed digits; only quantities at round-off or truncation level (e.g. Kitaev ΔQ below 1e-8) change.
  For the T-junction and substrate systems the MPOs are bitwise identical in both versions, so cached 0.2.0 runs stand:
  recomputed with 0.3.0, the T-junction F TDVP, the substrate zero-mode benchmark (64 to 2048² sites), three substrate
  TDVP runs (16×4, 128×2, 1024²) and the 256² subgap levels reproduced their cache files exactly, apart from wall times.
