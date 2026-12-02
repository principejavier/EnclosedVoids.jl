# EnclosedVoids.jl

This repository contains reference Julia implementations to reproduce the static benchmark and exact sensitivity verification results of the paper:

> **"Eliminating enclosed voids in topology optimization using a linear PDE-constrained framework"**  
> Ziwen Hu, Alex Ferrer, David Herrero-Perez, Juan Carlos Álvarez-Hostos, and Javier Principe  
> *Structural and Multidisciplinary Optimization*

## 1. Gridap Package (`src/EnclosedVoids.jl`)

Clone the repository and instantiate the Julia 1.11+ Gridap environment:

```julia
using Pkg
Pkg.activate(".")
Pkg.instantiate()
using EnclosedVoids
```

### Single-method enclosed-void detection (`reproduce`)

Run the proposed linear PDE-constrained indicator on canonical cavities (`:fig4` square void, `:fig5` circular void), the Liu et al. (2015) Case 10 bent labyrinth (`:fig7`), the straight thin-channel benchmark (`:thin_channel` / `:fig8`, $L = 40h$), or the 2D sensitivity decomposition (`:fig10`):

```julia
# Canonical square void (Fig. 4)
reproduce(domain_case=:fig4)

# Liu et al. (2015) Case 10 bent labyrinth (Fig. 7) under strong anisotropy
reproduce(domain_case=:fig7, ε=4e-4, ε1=1e-6, q=1, β=64.0, lobatto=true)

# Straight thin-channel benchmark (Fig. 8, L = 40h, w/h = 4) with Gauss-Lobatto lumping
reproduce(domain_case=:thin_channel, w_over_h=4.0, ε=4e-4, ε1=1e-6, q=1, β=64.0, lobatto=true)
```

### Multi-method static comparison (`compare_methods`, `solve_vtm`, `solve_vdm`)

Compare the proposed anisotropic PDE against static implementations of the Virtual Temperature Method (VTM, Liu et al. 2015) and the Virtual Displacement Method (VDM, Yang et al. 2026; 1-DOF reduced or full 2-DOF) on the identical Gridap mesh and projected density field:

```julia
# Straight thin-channel benchmark (w/h = 8, L = 40h; set w_over_h = 0.0 for sealed control)
compare_methods(domain_case=:thin_channel, w_over_h=8.0, write_vtk=true, vtk_prefix="thin_ch_wh8")

# Liu et al. (2015) Case 10 bent labyrinth (Fig. 7)
compare_methods(domain_case=:fig7, write_vtk=true, vtk_prefix="case10_compare")

# Full 2-DOF VDM comparison on thin channel (w/h = 4)
compare_methods(domain_case=:thin_channel, w_over_h=4.0, full2d_vdm=true)
```

## 2. Standalone Zero-Dependency Verification (`reproduce/`)

For quick, zero-dependency verification (requiring only Julia 1.9+ standard libraries) of the **exact discrete adjoint sensitivity** against central finite differences across $\varepsilon_1 \in \{1, 10^{-2}, 10^{-6}\}$ (relative error $< 10^{-7}$), thin-channel sweeps ($w/h \in \{2, 4, 8\}$), Case 10 labyrinth, and Proposed vs. VTM vs. VDM comparisons, run:

```bash
julia reproduce/run_static_benchmarks.jl
```

See [`reproduce/README.md`](reproduce/README.md) for details.
