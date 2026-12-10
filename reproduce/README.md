# EnclosedVoids — Static PDE & Exact Adjoint Verification Example

Minimal, zero-dependency Julia reference implementation for the linear PDE-constrained enclosed-void indicator and its exact discrete adjoint sensitivity from:

> **Eliminating enclosed voids in topology optimization using a linear PDE-constrained framework**  
> Ziwen Hu, Alex Ferrer, David Herrero-Perez, Juan Carlos Álvarez-Hostos, and Javier Principe  
> *Structural and Multidisciplinary Optimization*

## Quick Start

Requires only **Julia 1.9+ standard libraries** (`LinearAlgebra`, `SparseArrays`, `Statistics`, `Printf`):

```bash
julia reproduce/run_static_benchmarks.jl
```

## Included Files

- `reproduce/void_detector_core.jl` — Reference implementation of the Helmholtz density filter, smoothed Heaviside projection, gradient-aligned anisotropic diffusion tensor $\mathbf{K}(\tilde{\rho}, \nabla\tilde{\rho})$, zero-parameter Gauss–Lobatto nodal reaction lumping, enclosed-void volume functional $V_{ev}/V$, exact discrete adjoint sensitivity (including $\partial\mathbf{K}/\partial\tilde{\rho}$, reaction, and boundary-lift derivatives), static 2D VTM (Liu et al., 2015) and 1-DOF reduced VDM (Yang et al., 2026) reference forward solvers, and independent 4-connected Flood-fill cavity verification.
- `reproduce/run_static_benchmarks.jl` — Verifies the exact discrete adjoint sensitivity against central finite differences across $\varepsilon_1 \in \{1, 10^{-2}, 10^{-6}\}$ (relative error $< 10^{-7}$), and reproduces the static square enclosed void, thin open channel ($w/h \in \{2, 4, 8\}$, $L = 40h$), Liu et al. (2015) Case 10 labyrinth, and direct static Proposed vs. VTM vs. VDM comparisons (Sections 4 & 6).
