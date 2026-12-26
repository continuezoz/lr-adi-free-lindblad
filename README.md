# LR-ADI-FREE: Reproducible MATLAB Implementation

MATLAB implementation of the **LR-ADI-FREE** low-rank $\mathrm{LDL}^\dagger$--ADI exponential Euler integrator for large-scale Gorini--Kossakowski--Sudarshan--Lindblad (GKSL) master equations, accompanying the manuscript:

> **A Low-Rank $\mathrm{LDL}^\dagger$--ADI Exponential Euler Integrator for Large-Scale Lindblad Master Equations**  
> Yunlan Wei, Jiaqi Qu, and Ze Zhang

## Requirements

- **MATLAB R2026b** (base MATLAB only; no external toolboxes required).
- Uses built-in `lu` (UMFPACK sparse LU), `sylvester`, `qr`, `eig`, `svd`, `expm`, `svds`, and `exportgraphics`.

## Directory Layout

- **Core algorithms:**
  - `adi_ldlh_continue.m` — Algorithm 1: complex Hermitian $\mathrm{LDL}^\dagger$--ADI with continuation and QR-based residual monitoring.
  - `solve_lr_adi_free.m` — Algorithm 2: `LR-ADI-FREE` with Hermitian indefinite pre-compression and adaptive inner-tolerance refinement.
  - `precompress_hermitian.m` — exact Schatten-1 Hermitian indefinite pre-compression.
  - `compress_psd_factor.m` — economy QR + SVD PSD core compression with trace normalization.
  - `compute_adi_shifts_and_lus.m` — Penzl minimax / Arnoldi–Ritz complex shifts and cached UMFPACK sparse LU factors.
  - `expmv_action.m` — Al-Mohy & Higham (2011) scaling-and-squaring action $e^{t A} B$.
- **Baselines & utilities:** `solve_free.m`, `solve_lree_variant.m` (`LREE`, `LREE-Trap`, `LREE-Mid`, `LREE-GL2`), `schatten1_norm.m`, `lr_schatten1_err.m`, `estimate_c12.m`, `verify_liouvillian_convention.m`, `compute_exact_reference.m`.
- **Benchmark models:** `build_thermal_cavity.m`, `build_1d_dissipative_chain.m`, `build_jaynes_cummings.m`, `build_fast_reset_jc.m`, `build_ising_chain.m`.
- **Drivers & outputs:** `run_all_benchmarks.m`, `plot_all_figures.m`, `results/*.json`.

## Reproducing All Experiments and Figures

From MATLAB in this directory:

```matlab
run_all_benchmarks;    % runs unit checks + Experiments 1-5, saves results/*.json
plot_all_figures;      % exports all 5 vector PDF + 300-dpi PNG figures to ../figures/
```

To run a subset of experiments:

```matlab
run_all_benchmarks({'exp1', 'exp5'});
```

## License

Released under the [MIT License](LICENSE).
