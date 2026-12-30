# LR-ADI-FREE: Reproducible MATLAB Implementation

MATLAB implementation of the **LR-ADI-FREE** low-rank $\mathrm{LDL}^\dagger$--ADI exponential Euler integrator for large-scale Gorini--Kossakowski--Sudarshan--Lindblad (GKSL) master equations, accompanying the manuscript:

> **A Low-Rank $\mathrm{LDL}^\dagger$--ADI Exponential Euler Integrator for Large-Scale Lindblad Master Equations**  
> Yunlan Wei, Jiaqi Qu, and Ze Zhang

## Requirements

- **MATLAB R2026b** (base MATLAB only; no external toolboxes required).
- Uses built-in `lu` (UMFPACK sparse LU), `sylvester`, `qr`, `eig`, `svd`, `expm`, `svds`, and `exportgraphics`.

## Repository Layout

```text
├── LICENSE
├── README.md
├── setup_paths.m                    # Adds scripts/ and src/{solvers,models,utils}/ to MATLAB path
├── scripts/
│   ├── run_all_benchmarks.m         # Runs unit checks + Experiments 1–5, saves results/*.json
│   └── plot_all_figures.m           # Exports all 5 vector PDF + 300-dpi PNG figures
├── src/
│   ├── solvers/
│   │   ├── adi_ldlh_continue.m      # Algorithm 1: complex Hermitian LDL†-ADI with continuation
│   │   ├── solve_lr_adi_free.m      # Algorithm 2: LR-ADI-FREE with pre-compression & adaptive refinement
│   │   ├── compute_adi_shifts_and_lus.m  # Penzl minimax / Arnoldi–Ritz shifts & cached UMFPACK LUs
│   │   ├── precompress_hermitian.m  # Exact Schatten-1 Hermitian indefinite pre-compression
│   │   ├── compress_psd_factor.m    # Economy QR + SVD PSD core compression with trace normalization
│   │   ├── expmv_action.m           # Al-Mohy & Higham (2011) scaling-and-squaring action exp(tA)*B
│   │   ├── compute_free_schur_cache.m # One-time offline Schur factorization for time-independent FREE
│   │   ├── solve_free.m             # Dense cached-Schur Bartels–Stewart FREE baseline
│   │   ├── solve_lree_variant.m     # LREE, LREE-Trap, LREE-Mid, and LREE-GL2 baselines
│   │   └── solve_lrem.m             # Second-order low-rank exponential midpoint (LREM) baseline
│   ├── models/
│   │   ├── build_thermal_cavity.m   # Driven-dissipative thermal bosonic cavity
│   │   ├── build_1d_dissipative_chain.m  # 1D dissipative tight-binding open quantum chain
│   │   ├── build_jaynes_cummings.m  # Driven-dissipative Jaynes–Cummings cavity–qubit model
│   │   ├── build_fast_reset_jc.m    # Two-timescale fast-reset Jaynes–Cummings model
│   │   └── build_ising_chain.m      # K-qudit X–X Ising chain (dephasing / amplitude damping)
│   └── utils/
│       ├── schatten1_norm.m         # Trace (Schatten-1) norm
│       ├── lr_schatten1_err.m       # Low-rank factor Schatten-1 error ||Z1*Z1' - Z2*Z2'||_1
│       ├── estimate_c12.m           # Spectral-norm dissipation constant C_{1,2}
│       ├── verify_liouvillian_convention.m  # Kronecker Liouvillian consistency check
│       ├── compute_exact_reference.m  # Vectorized exact matrix-exponential reference
│       └── compute_exact_trajectory.m # Exact vectorized observable trajectory reference
└── results/
    ├── metadata.json                # Environment metadata & expmv unit-check errors
    ├── exp1_identities_ablation.json
    ├── exp2a_cavity.json
    ├── exp2b_chain1d.json
    ├── exp3_jc_longtime.json
    ├── exp4_ising_regimes.json
    └── exp5_fast_reset_jc.json
```

## Reproducing All Experiments and Figures

From MATLAB in the repository root:

```matlab
setup_paths;
run_all_benchmarks;    % runs unit checks + Experiments 1-5, saves results/*.json
plot_all_figures;      % exports all 5 vector PDF + 300-dpi PNG figures to figures/
```

To write figures to a custom directory (for example, the manuscript `figures/` folder):

```matlab
plot_all_figures('../figures');
```

To run a subset of experiments:

```matlab
setup_paths;
run_all_benchmarks({'exp1', 'exp5'});
```

## License

Released under the [MIT License](LICENSE).
