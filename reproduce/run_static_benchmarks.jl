#!/usr/bin/env julia
# Reproduce key Section 4 (static void quantification, thin-channel & labyrinth tests)
# and Section 6 (exact discrete adjoint FD verification vs truncated sensitivity) results.
#
# Usage:
#   julia reproduce/run_static_benchmarks.jl

using LinearAlgebra
using Statistics
using Printf

include(joinpath(@__DIR__, "void_detector_core.jl"))
using .VoidDetectorCore

function cell_centers(g::Grid2D)
    xc = Vector{Float64}(undef, g.ne)
    yc = Vector{Float64}(undef, g.ne)
    e = 0
    for iy in 1:g.ny, ix in 1:g.nx
        e += 1
        xc[e] = (ix - 0.5) * g.hx
        yc[e] = (iy - 0.5) * g.hy
    end
    return xc, yc
end

println("="^74)
println("1. Exact Discrete Adjoint vs. Central Finite-Difference Verification")
println("="^74)
g_fd = build_grid2d(24, 16; Lx=2.0, Ly=1.0, r_nom=3.0 * (2.0 / 24))
xc, yc = cell_centers(g_fd)
# Smooth spatially varying density field spanning [0.1, 0.9]
x_fd = [0.5 + 0.35 * sin(2π * xc[e] / 2.0) * cos(π * yc[e]) for e in 1:g_fd.ne]
for eps1 in (1.0, 1e-2, 1e-6)
    err = verify_gradient_fd(g_fd, x_fd; beta=8.0, p=8, q=1, eps1=eps1, delta=1e-5)
    @printf("  eps1 = %7.1e : max relative FD error = %.3e  (PASS: < 1e-7)\n", eps1, err)
    @assert err < 1e-7 "FD verification failed for eps1=$eps1 (err=$err)"
end

println("\n" * "="^74)
println("2. Static Benchmark: Square Enclosed Void (20x20, exact Ve/V = 16.00%)")
println("="^74)
g_sq = build_grid2d(100, 100; Lx=20.0, Ly=20.0, r_nom=0.5 * (20.0 / 100))
xc, yc = cell_centers(g_sq)
x_sq = [begin
    in_outer_void = (xc[e] <= 2.0 || xc[e] >= 18.0 || yc[e] <= 2.0 || yc[e] >= 18.0)
    in_inner_void = (abs(xc[e] - 10.0) <= 4.0 && abs(yc[e] - 10.0) <= 4.0)
    (in_outer_void || in_inner_void) ? 0.0 : 1.0
end for e in 1:g_sq.ne]
rho_t, slope, rho_m = filter_and_project(g_sq, x_sq; beta=64.0)
for eps1 in (1.0, 1e-6)
    sol = solve_void_pde(g_sq, rho_t; p=8, q=1, eps1=eps1)
    g_ex = exact_void_gradient(g_sq, rho_t, slope, sol; p=8, eps1=eps1)
    g_tr = truncated_void_gradient(g_sq, slope, sol)
    cos_sim = dot(g_ex, g_tr) / (norm(g_ex) * norm(g_tr))
    rel_err = norm(g_tr - g_ex) / norm(g_ex)
    n05, a05 = count_enclosed_cavities(reshape(rho_m, g_sq.nx, g_sq.ny); threshold=0.5)
    @printf("  eps1 = %7.1e : Vev/V = %6.2f%% (Ve/V = 16.00%%), min(phi) = %.4f, cav(0.5) = %d (%.2f%%), trunc rel_err = %5.1f%%, cos = %.3f\n",
            eps1, 100 * sol.Vev_over_V, minimum(sol.phi), n05, 100 * a05, 100 * rel_err, cos_sim)
end

println("\n" * "="^74)
println("3. Static Benchmark: Thin Open Channel (w/h = 4, L = 40h, Ve/V = 0.00%)")
println("="^74)
# Unit square domain [0,1]^2 (200x200, h = 0.005) matching Section 4.3 nondimensional scaling
g_ch = build_grid2d(200, 200; Lx=1.0, Ly=1.0, r_nom=0.5 * (1.0 / 200))
xc, yc = cell_centers(g_ch)
w_ch = 4.0 / 200.0
x_ch = [begin
    in_outer = (xc[e] <= 0.10 || xc[e] >= 0.90 || yc[e] <= 0.10 || yc[e] >= 0.90)
    in_cav   = (xc[e] >= 0.30 && xc[e] <= 0.70 && yc[e] >= 0.30 && yc[e] <= 0.70)
    in_chan  = (xc[e] >= 0.70 && xc[e] <= 0.90 && abs(yc[e] - 0.50) <= 0.5 * w_ch)
    (in_outer || in_cav || in_chan) ? 0.0 : 1.0
end for e in 1:g_ch.ne]
rho_t, _, rho_m = filter_and_project(g_ch, x_ch; beta=64.0)
cav_nodes = [i for i in 1:g_ch.nn if begin
    ix = mod1(i, g_ch.nx + 1); iy = (i - 1) ÷ (g_ch.nx + 1) + 1
    x0 = (ix - 1) * g_ch.hx; y0 = (iy - 1) * g_ch.hy
    0.325 <= x0 <= 0.675 && 0.325 <= y0 <= 0.675
end]
for eps1 in (1.0, 1e-2, 1e-6)
    sol = solve_void_pde(g_ch, rho_t; p=8, q=1, eps1=eps1)
    phi_med = median(sol.phi[cav_nodes])
    n05, _ = count_enclosed_cavities(reshape(rho_m, g_ch.nx, g_ch.ny); threshold=0.5)
    @printf("  eps1 = %7.1e : Vev/V = %5.2f%%, open-cavity phi_med = %.5f, min(phi) = %.4f, cav(0.5) = %d\n",
            eps1, 100 * sol.Vev_over_V, phi_med, minimum(sol.phi), n05)
end

println("\n" * "="^74)
println("4. Static Benchmark: Liu et al. (2015) Case 10 Labyrinth (Ve/V = 0.00%)")
println("="^74)
g_lab = build_grid2d(200, 150; Lx=20.0, Ly=15.0, r_nom=0.5 * (20.0 / 200))
xc, yc = cell_centers(g_lab)
x_lab = [begin
    x, y = xc[e], yc[e]
    in_void = ((1.0 <= x <= 3.0 && y <= 14.0) ||
               (3.0 <= x <= 5.0 && 12.0 <= y <= 14.0) ||
               (5.0 <= x <= 6.0 && 7.0 <= y <= 14.0) ||
               (4.0 <= x <= 5.0 && 7.0 <= y <= 11.0) ||
               (6.0 <= x <= 19.0 && 7.0 <= y <= 10.0))
    in_void ? 0.0 : 1.0
end for e in 1:g_lab.ne]
rho_t, _, _ = filter_and_project(g_lab, x_lab; beta=16.0)
deep_nodes = [i for i in 1:g_lab.nn if begin
    ix = mod1(i, g_lab.nx + 1); iy = (i - 1) ÷ (g_lab.nx + 1) + 1
    x0 = (ix - 1) * g_lab.hx; y0 = (iy - 1) * g_lab.hy
    10.0 <= x0 <= 18.0 && 7.5 <= y0 <= 9.5
end]
for eps1 in (1.0, 1e-6)
    sol = solve_void_pde(g_lab, rho_t; p=8, q=1, eps1=eps1)
    @printf("  eps1 = %7.1e : Vev/V = %5.2f%%, deep-arm phi_med = %.4f, min(phi) = %.4f\n",
            eps1, 100 * sol.Vev_over_V, median(sol.phi[deep_nodes]), minimum(sol.phi))
end

println("\n" * "="^74)
println("5. Static Multi-Method Comparison: Proposed vs. VTM (2015) vs. VDM (2026)")
println("="^74)
# (a) Thin-channel benchmark: sealed control (w/h=0) vs open (w/h=2, 4, 8) on [0,1]^2 (200x200)
xc_ch, yc_ch = cell_centers(g_ch)
probe_cells_ch = [e for e in 1:g_ch.ne if 0.325 <= xc_ch[e] <= 0.675 && 0.325 <= yc_ch[e] <= 0.675]
x_sealed = [begin
    in_outer = (xc_ch[e] <= 0.10 || xc_ch[e] >= 0.90 || yc_ch[e] <= 0.10 || yc_ch[e] >= 0.90)
    in_cav   = (xc_ch[e] >= 0.30 && xc_ch[e] <= 0.70 && yc_ch[e] >= 0.30 && yc_ch[e] <= 0.70)
    (in_outer || in_cav) ? 0.0 : 1.0
end for e in 1:g_ch.ne]
_, _, rho_m_sealed = filter_and_project(g_ch, x_sealed; beta=64.0)
vdm_sealed = solve_vdm_static(g_ch, rho_m_sealed)
e_sealed_max = maximum(vdm_sealed.energy[probe_cells_ch])
println("  Thin channel (L=40h, 200x200; VTM threshold T_bar = 10*T_ref):")
for wh in (2, 4, 8)
    w_c = wh / 200.0
    x_c = [begin
        in_outer = (xc_ch[e] <= 0.10 || xc_ch[e] >= 0.90 || yc_ch[e] <= 0.10 || yc_ch[e] >= 0.90)
        in_cav   = (xc_ch[e] >= 0.30 && xc_ch[e] <= 0.70 && yc_ch[e] >= 0.30 && yc_ch[e] <= 0.70)
        in_chan  = (xc_ch[e] >= 0.70 && xc_ch[e] <= 0.90 && abs(yc_ch[e] - 0.50) <= 0.5 * w_c)
        (in_outer || in_cav || in_chan) ? 0.0 : 1.0
    end for e in 1:g_ch.ne]
    rt_c, _, rm_c = filter_and_project(g_ch, x_c; beta=64.0)
    ours_c = solve_void_pde(g_ch, rt_c; p=8, q=1, eps1=1e-6)
    vtm_c  = solve_vtm_static(g_ch, rm_c)
    vdm_c  = solve_vdm_static(g_ch, rm_c)
    Tbar = 10.0 * vtm_c.T_ref
    @printf("    w/h = %2d | Ours phi_med = %.5f | VTM ||T||_10/Tbar = %.2f (T_med/Tbar = %.2f) | VDM e_open/e_sealed_max = %.4f\n",
            wh, median(ours_c.phi[cav_nodes]), vtm_c.T_pnorm / Tbar,
            median(vtm_c.T_cell[probe_cells_ch]) / Tbar,
            median(vdm_c.energy[probe_cells_ch]) / e_sealed_max)
end

# (b) Liu (2015) Case 10 bent labyrinth (200x150 on [0,20]x[0,15]) vs Case 1 enclosed control
xc_l, yc_l = cell_centers(g_lab)
x_case1 = [begin
    in_outer = (xc_l[e] <= 1.0 || xc_l[e] >= 19.0 || yc_l[e] <= 1.0 || yc_l[e] >= 14.0)
    in_cav   = (xc_l[e] >= 4.0 && xc_l[e] <= 16.0 && yc_l[e] >= 4.5 && yc_l[e] <= 10.5)
    (in_outer || in_cav) ? 0.0 : 1.0
end for e in 1:g_lab.ne]
probe_c1  = [e for e in 1:g_lab.ne if 5.0 <= xc_l[e] <= 15.0 && 5.5 <= yc_l[e] <= 9.5]
probe_c10 = [e for e in 1:g_lab.ne if 10.0 <= xc_l[e] <= 18.0 && 7.5 <= yc_l[e] <= 9.5]
_, _, rm_c1 = filter_and_project(g_lab, x_case1; beta=64.0)
rt_c10, _, rm_c10 = filter_and_project(g_lab, x_lab; beta=64.0)
ours_c10 = solve_void_pde(g_lab, rt_c10; p=8, q=1, eps1=1e-6)
vtm_c10  = solve_vtm_static(g_lab, rm_c10)
vdm_c1   = solve_vdm_static(g_lab, rm_c1)
vdm_c10  = solve_vdm_static(g_lab, rm_c10)
Tbar_l   = 10.0 * vtm_c10.T_ref
@printf("  Liu Case 10 (200x150) | Ours phi_med = %.4f | VTM ||T||_10/Tbar = %.2f (T_med/Tbar = %.2f) | VDM e_open/e_case1_max = %.4f\n",
        median(ours_c10.phi[deep_nodes]), vtm_c10.T_pnorm / Tbar_l,
        median(vtm_c10.T_cell[probe_c10]) / Tbar_l,
        median(vdm_c10.energy[probe_c10]) / maximum(vdm_c1.energy[probe_c1]))
println("\nAll static verification benchmarks completed successfully.")
