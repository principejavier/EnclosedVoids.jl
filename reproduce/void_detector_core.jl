# Self-contained reference implementation of the linear PDE-constrained
# enclosed-void indicator, zero-parameter Gauss-Lobatto nodal reaction lumping,
# exact discrete adjoint sensitivity, and discrete Flood-fill verification.
#
# Dependencies: Julia standard library only (LinearAlgebra, SparseArrays, Statistics).
# Manuscript: "Eliminating enclosed voids in topology optimization using a linear
#              PDE-constrained framework" (Structural and Multidisciplinary Optimization).

module VoidDetectorCore

using LinearAlgebra
using SparseArrays
using Statistics

export Grid2D, build_grid2d, filter_and_project, solve_void_pde,
       exact_void_gradient, truncated_void_gradient, solve_vtm_static,
       solve_vdm_static, count_enclosed_cavities, verify_gradient_fd

struct QuadPt2D
    N::Vector{Float64}       # 4 Q1 shape function values
    G::Matrix{Float64}       # 2 x 4 shape function gradients
    w::Float64               # quadrature weight * cell area
end

struct Grid2D
    nx::Int
    ny::Int
    Lx::Float64
    Ly::Float64
    hx::Float64
    hy::Float64
    ve::Float64
    volume::Float64
    nn::Int
    ne::Int
    cells::Matrix{Int}       # 4 x ne nodal connectivity
    boundary::Vector{Int}
    interior::Vector{Int}
    quad::Vector{QuadPt2D}
    B::SparseMatrixCSC{Float64,Int}
    HF::Factorization{Float64}
    r_filter::Float64
end

function gauss_legendre_01(n::Int)
    J = SymTridiagonal(zeros(n), [i / sqrt(4 * i^2 - 1) for i in 1:n-1])
    F = eigen(J)
    return (F.values .+ 1.0) ./ 2.0, F.vectors[1, :] .^ 2
end

function make_quad2d(hx::Float64, hy::Float64, order::Int=3)
    pts, wts = gauss_legendre_01(order)
    # Local corner ordering: (0,0), (1,0), (0,1), (1,1)
    corners = ((0, 0), (1, 0), (0, 1), (1, 1))
    qpts = QuadPt2D[]
    for j in 1:order, i in 1:order
        ξ, η = pts[i], pts[j]
        w = wts[i] * wts[j] * hx * hy
        N = [((cx == 0 ? 1.0 - ξ : ξ) * (cy == 0 ? 1.0 - η : η)) for (cx, cy) in corners]
        G = zeros(2, 4)
        for a in 1:4
            cx, cy = corners[a]
            G[1, a] = (cx == 0 ? -1.0 : 1.0) * (cy == 0 ? 1.0 - η : η) / hx
            G[2, a] = (cx == 0 ? 1.0 - ξ : ξ) * (cy == 0 ? -1.0 : 1.0) / hy
        end
        push!(qpts, QuadPt2D(N, G, w))
    end
    return qpts
end

"""
    build_grid2d(nx, ny; Lx=2.0, Ly=1.0, r_nom=3.0*(Lx/nx))

Construct a structured Q1/Q0 Cartesian mesh and pre-factor the Helmholtz PDE
density filter with length scale `r_f = r_nom / (2*sqrt(3))`.
"""
function build_grid2d(nx::Int, ny::Int; Lx::Float64=2.0, Ly::Float64=1.0,
                      r_nom::Float64=3.0 * (Lx / nx))
    hx = Lx / nx
    hy = Ly / ny
    ve = hx * hy
    volume = Lx * Ly
    nnx, nny = nx + 1, ny + 1
    nn = nnx * nny
    ne = nx * ny
    nid(ix, iy) = (iy - 1) * nnx + ix

    cells = Matrix{Int}(undef, 4, ne)
    e = 0
    for iy in 1:ny, ix in 1:nx
        e += 1
        cells[1, e] = nid(ix,     iy)
        cells[2, e] = nid(ix + 1, iy)
        cells[3, e] = nid(ix,     iy + 1)
        cells[4, e] = nid(ix + 1, iy + 1)
    end

    boundary = Int[]
    for iy in 1:nny, ix in 1:nnx
        if ix == 1 || ix == nnx || iy == 1 || iy == nny
            push!(boundary, nid(ix, iy))
        end
    end
    interior = setdiff(collect(1:nn), boundary)

    quad = make_quad2d(hx, hy, 3)
    Me = sum(q.w * (q.N * q.N') for q in quad)
    Le = sum(q.w * (q.G' * q.G) for q in quad)

    # Cell-to-node integration operator B (nn x ne)
    BI = vec(cells)
    BJ = repeat(1:ne, inner=4)
    BV = fill(ve / 4.0, 4 * ne)
    B = sparse(BI, BJ, BV, nn, ne)

    # Helmholtz filter matrix: M + r_f^2 L
    r_f = r_nom / (2.0 * sqrt(3.0))
    He = Me + (r_f^2) * Le
    HI = vec(repeat(cells, outer=(4, 1)))
    HJ = vec(repeat(cells, inner=(4, 1)))
    HV = vec(repeat(He, 1, 1, ne))
    H = sparse(HI, HJ, HV, nn, nn)
    HF = cholesky(Symmetric(H))

    return Grid2D(nx, ny, Lx, Ly, hx, hy, ve, volume, nn, ne, cells, boundary, interior, quad, B, HF, r_f)
end

"""
    filter_and_project(g::Grid2D, x::Vector{Float64}; beta=16.0, eta=0.5)

Apply Helmholtz PDE filter and smoothed Heaviside projection.
Returns `(rho_t, slope, rho_mean)` where `rho_t` is the nodal Q1 physical density,
`slope = d(rho_t)/d(rho_f)`, and `rho_mean` is the cell-average density.
"""
function filter_and_project(g::Grid2D, x::Vector{Float64}; beta::Float64=16.0, eta::Float64=0.5)
    rho_f = g.HF \ (g.B * x)
    scale = tanh(beta * eta) + tanh(beta * (1.0 - eta))
    t = tanh.(beta .* (rho_f .- eta))
    rho_t = (tanh(beta * eta) .+ t) ./ scale
    slope = beta .* (1.0 .- t .^ 2) ./ scale
    rho_mean = (g.B' * rho_t) ./ g.ve
    return rho_t, slope, rho_mean
end

"""
    assemble_void_system(g::Grid2D, rho_t; p=8, eps1=1e-6, eps2=1e-8, epsk=4e-4)

Assemble the linear anisotropic diffusion-reaction matrix `A` and RHS `rhs` using:
  - gradient-aligned anisotropic diffusivity K(rho_t, grad(rho_t)),
  - zero-parameter Gauss-Lobatto nodal reaction lumping (diagonal weight ve/4 * rho_t_i^p).
"""
function assemble_void_system(g::Grid2D, rho_t::Vector{Float64};
                              p::Int=8, eps1::Float64=1e-6, eps2::Float64=1e-8, epsk::Float64=4e-4)
    ne, nn = g.ne, g.nn
    I_idx = Vector{Int}(undef, 16 * ne)
    J_idx = Vector{Int}(undef, 16 * ne)
    V_val = Vector{Float64}(undef, 16 * ne)
    rhs = zeros(nn)
    Ke = zeros(4, 4)
    re = zeros(4)
    ptr = 0
    w_gl = g.ve / 4.0  # exact 2x2 Gauss-Lobatto nodal weight

    @inbounds for e in 1:ne
        fill!(Ke, 0.0)
        for a in 1:4
            re[a] = rho_t[g.cells[a, e]]
        end
        # Anisotropic diffusion (3x3 Gauss quadrature)
        for q in g.quad
            rq = q.N[1]*re[1] + q.N[2]*re[2] + q.N[3]*re[3] + q.N[4]*re[4]
            kq = (1.0 - epsk) * (1.0 - rq)^p + epsk
            gx = q.G[1,1]*re[1] + q.G[1,2]*re[2] + q.G[1,3]*re[3] + q.G[1,4]*re[4]
            gy = q.G[2,1]*re[1] + q.G[2,2]*re[2] + q.G[2,3]*re[3] + q.G[2,4]*re[4]
            gn2 = gx*gx + gy*gy
            denom = eps2 + gn2
            c_aniso = (1.0 - eps1) / denom
            # Tensor K = kq * [I - c_aniso * (g g^T)]
            k11 = kq * (1.0 - c_aniso * gx * gx)
            k12 = kq * (-c_aniso * gx * gy)
            k22 = kq * (1.0 - c_aniso * gy * gy)
            w = q.w
            for b in 1:4
                gbx, gby = q.G[1, b], q.G[2, b]
                kgx = k11 * gbx + k12 * gby
                kgy = k12 * gbx + k22 * gby
                for a in 1:4
                    Ke[a, b] += w * (q.G[1, a] * kgx + q.G[2, a] * kgy)
                end
            end
        end
        # Zero-parameter Gauss-Lobatto nodal reaction lumping
        for a in 1:4
            ma = w_gl * (re[a]^p)
            Ke[a, a] += ma
            rhs[g.cells[a, e]] += ma
        end
        for b in 1:4, a in 1:4
            ptr += 1
            I_idx[ptr] = g.cells[a, e]
            J_idx[ptr] = g.cells[b, e]
            V_val[ptr] = Ke[a, b]
        end
    end
    A = sparse(I_idx, J_idx, V_val, nn, nn)
    return A, rhs
end

"""
    solve_void_pde(g::Grid2D, rho_t; p=8, q=1, eps1=1e-6, eps2=1e-8, epsk=4e-4)

Solve the auxiliary enclosed-void PDE with Dirichlet condition `phi|_Gamma = rho_t|_Gamma`
and evaluate the normalized enclosed-void indicator `Vev_over_V`.
"""
function solve_void_pde(g::Grid2D, rho_t::Vector{Float64};
                        p::Int=8, q::Int=1, eps1::Float64=1e-6, eps2::Float64=1e-8, epsk::Float64=4e-4)
    A, rhs = assemble_void_system(g, rho_t; p=p, eps1=eps1, eps2=eps2, epsk=epsk)
    I, B = g.interior, g.boundary
    A_II = A[I, I]
    A_IB = A[I, B]
    F_II = cholesky(Symmetric(A_II))

    phi = copy(rho_t)  # imposes phi_B = rho_t_B on Gamma
    phi[I] = F_II \ (rhs[I] - A_IB * rho_t[B])

    # Evaluate enclosed-void volume fraction Vev / V = (1/V) * int (1 - rho_t)^q * phi dOmega
    Vev = 0.0
    dVev_dphi = zeros(g.nn)
    dVev_drho_exp = zeros(g.nn)
    re = zeros(4)
    pe = zeros(4)
    @inbounds for e in 1:g.ne
        for a in 1:4
            idx = g.cells[a, e]
            re[a] = rho_t[idx]
            pe[a] = phi[idx]
        end
        for qp in g.quad
            rq = qp.N[1]*re[1] + qp.N[2]*re[2] + qp.N[3]*re[3] + qp.N[4]*re[4]
            pq = qp.N[1]*pe[1] + qp.N[2]*pe[2] + qp.N[3]*pe[3] + qp.N[4]*pe[4]
            omr = 1.0 - rq
            Vev += qp.w * (omr^q) * pq
            c_phi = qp.w * (omr^q) / g.volume
            c_rho = qp.w * (-q * (omr^(q - 1)) * pq) / g.volume
            for a in 1:4
                idx = g.cells[a, e]
                dVev_dphi[idx] += c_phi * qp.N[a]
                dVev_drho_exp[idx] += c_rho * qp.N[a]
            end
        end
    end
    return (; phi, Vev_over_V = Vev / g.volume, A_II, A_IB, F_II, dVev_dphi, dVev_drho_exp)
end

"""
    exact_void_gradient(g::Grid2D, rho_t, slope, sol; p=8, eps1=1e-6, eps2=1e-8, epsk=4e-4)

Compute the exact discrete adjoint gradient of `Vev / V` with respect to cell design
variables `x`, including all diffusion (scalar + anisotropic gradient alignment),
Gauss-Lobatto reaction, and Dirichlet boundary-lift derivatives.
"""
function exact_void_gradient(g::Grid2D, rho_t::Vector{Float64}, slope::Vector{Float64}, sol;
                             p::Int=8, eps1::Float64=1e-6, eps2::Float64=1e-8, epsk::Float64=4e-4)
    I, B = g.interior, g.boundary
    # Adjoint solve reusing already-factored Cholesky F_II
    lam = zeros(g.nn)
    lam[I] = -(sol.F_II \ sol.dVev_dphi[I])

    # Start with explicit partial + boundary lift contribution on Gamma
    grad_rho = copy(sol.dVev_drho_exp)
    grad_rho[B] .+= sol.dVev_dphi[B] .+ (sol.A_IB' * lam[I])

    # Element-level assembly of lam^T (dA/drho * phi - drhs/drho)
    re = zeros(4); pe = zeros(4); le = zeros(4)
    w_gl = g.ve / 4.0
    @inbounds for e in 1:g.ne
        for a in 1:4
            idx = g.cells[a, e]
            re[a] = rho_t[idx]
            pe[a] = sol.phi[idx]
            le[a] = lam[idx]
        end
        for qp in g.quad
            rq = qp.N[1]*re[1] + qp.N[2]*re[2] + qp.N[3]*re[3] + qp.N[4]*re[4]
            kq = (1.0 - epsk) * (1.0 - rq)^p + epsk
            dkq = -p * (1.0 - epsk) * (1.0 - rq)^(p - 1)

            gx = qp.G[1,1]*re[1] + qp.G[1,2]*re[2] + qp.G[1,3]*re[3] + qp.G[1,4]*re[4]
            gy = qp.G[2,1]*re[1] + qp.G[2,2]*re[2] + qp.G[2,3]*re[3] + qp.G[2,4]*re[4]
            px = qp.G[1,1]*pe[1] + qp.G[1,2]*pe[2] + qp.G[1,3]*pe[3] + qp.G[1,4]*pe[4]
            py = qp.G[2,1]*pe[1] + qp.G[2,2]*pe[2] + qp.G[2,3]*pe[3] + qp.G[2,4]*pe[4]
            lx = qp.G[1,1]*le[1] + qp.G[1,2]*le[2] + qp.G[1,3]*le[3] + qp.G[1,4]*le[4]
            ly = qp.G[2,1]*le[1] + qp.G[2,2]*le[2] + qp.G[2,3]*le[3] + qp.G[2,4]*le[4]

            gn2 = gx*gx + gy*gy
            denom = eps2 + gn2
            c_aniso = (1.0 - eps1) / denom
            gp = gx*px + gy*py
            gl = gx*lx + gy*ly
            pl = px*lx + py*ly

            # Scalar diffusivity derivative: dk/drho * (grad_l . T . grad_p)
            quad_k = pl - c_aniso * gp * gl
            c_scalar = qp.w * dkq * quad_k

            # Anisotropic direction derivative w.r.t. g = (gx, gy):
            # d/dg [ -kq * (1-eps1) * (g.p)(g.l) / denom ]
            # = -kq * (1-eps1) / denom * [ (g.l)*p + (g.p)*l - 2*(g.p)(g.l)/denom * g ]
            fac = -qp.w * kq * c_aniso
            s_ratio = 2.0 * gp * gl / denom
            dgx = fac * (gl * px + gp * lx - s_ratio * gx)
            dgy = fac * (gl * py + gp * ly - s_ratio * gy)

            for a in 1:4
                idx = g.cells[a, e]
                grad_rho[idx] += c_scalar * qp.N[a] + dgx * qp.G[1, a] + dgy * qp.G[2, a]
            end
        end
        # Gauss-Lobatto nodal reaction derivative: d/drho_a [ w_gl * rho_a^p * (phi_a - 1) * lam_a ]
        for a in 1:4
            idx = g.cells[a, e]
            dma = w_gl * p * (re[a]^(p - 1))
            grad_rho[idx] += dma * (pe[a] - 1.0) * le[a]
        end
    end

    # Chain rule pullback through projection and Helmholtz filter
    return g.B' * (g.HF \ (slope .* grad_rho))
end

"""
    truncated_void_gradient(g::Grid2D, slope, sol)

Compute the truncated (adjoint-free) gradient retaining only the explicit term
`-int q*(1-rho_t)^(q-1)*phi dOmega` (for sensitivity comparison studies).
"""
function truncated_void_gradient(g::Grid2D, slope::Vector{Float64}, sol)
    return g.B' * (g.HF \ (slope .* sol.dVev_drho_exp))
end

"""
    count_enclosed_cavities(rho_mean_2d::AbstractMatrix{Float64}; threshold=0.5)

Independent 4-connected Flood-fill counter returning `(n_cavities, enclosed_area_frac)`.
"""
function count_enclosed_cavities(rho_mean_2d::AbstractMatrix{Float64}; threshold::Float64=0.5)
    nx, ny = size(rho_mean_2d)
    is_void = rho_mean_2d .< threshold
    visited = falses(nx, ny)
    queue = Vector{Tuple{Int,Int}}()
    n_cav = 0
    enc_cells = 0

    for j in 1:ny, i in 1:nx
        if is_void[i, j] && !visited[i, j]
            empty!(queue)
            push!(queue, (i, j))
            visited[i, j] = true
            touches_bdy = false
            cnt = 0
            head = 1
            while head <= length(queue)
                ci, cj = queue[head]; head += 1
                cnt += 1
                if ci == 1 || ci == nx || cj == 1 || cj == ny
                    touches_bdy = true
                end
                for (di, dj) in ((-1, 0), (1, 0), (0, -1), (0, 1))
                    ni, nj = ci + di, cj + dj
                    if 1 <= ni <= nx && 1 <= nj <= ny && is_void[ni, nj] && !visited[ni, nj]
                        visited[ni, nj] = true
                        push!(queue, (ni, nj))
                    end
                end
            end
            if !touches_bdy
                n_cav += 1
                enc_cells += cnt
            end
        end
    end
    return n_cav, enc_cells / (nx * ny)
end

"""
    verify_gradient_fd(g::Grid2D, x; beta=8.0, p=8, q=1, eps1=1e-6, eps2=1e-8, epsk=4e-4, delta=1e-6, n_dirs=6)

Verify exact discrete adjoint gradient against central finite differences along
random interior/boundary unit directions.
"""
function verify_gradient_fd(g::Grid2D, x::Vector{Float64};
                            beta::Float64=8.0, p::Int=8, q::Int=1,
                            eps1::Float64=1e-6, eps2::Float64=1e-8, epsk::Float64=4e-4,
                            delta::Float64=1e-6, indices::Vector{Int}=Int[])
    rho_t, slope, _ = filter_and_project(g, x; beta=beta)
    sol = solve_void_pde(g, rho_t; p=p, q=q, eps1=eps1, eps2=eps2, epsk=epsk)
    grad = exact_void_gradient(g, rho_t, slope, sol; p=p, eps1=eps1, eps2=eps2, epsk=epsk)
    if isempty(indices)
        # Sample cells across solid, interface, void, and domain boundary
        indices = unique(clamp.(round.(Int, range(1, g.ne, length=12)), 1, g.ne))
    end
    g_scale = max(norm(grad, Inf), 1e-12)
    max_rel = 0.0
    for idx in indices
        xp = copy(x); xp[idx] += delta
        xm = copy(x); xm[idx] -= delta
        rp, _, _ = filter_and_project(g, xp; beta=beta)
        rm, _, _ = filter_and_project(g, xm; beta=beta)
        fp = solve_void_pde(g, rp; p=p, q=q, eps1=eps1, eps2=eps2, epsk=epsk).Vev_over_V
        fm = solve_void_pde(g, rm; p=p, q=q, eps1=eps1, eps2=eps2, epsk=epsk).Vev_over_V
        fd = (fp - fm) / (2.0 * delta)
        rel = abs(grad[idx] - fd) / max(abs(fd), 0.05 * g_scale)
        max_rel = max(max_rel, rel)
    end
    return max_rel
end

function _vtm_proj(x::Float64, beta::Float64, eta::Float64)
    s = tanh(beta * eta) + tanh(beta * (1.0 - eta))
    return (tanh(beta * eta) + tanh(beta * (x - eta))) / s
end

"""
    solve_vtm_static(g::Grid2D, rho_mean; kmin=1e-5, pnorm=10)

Static Virtual Temperature Method (Liu et al., 2015) reference forward solver on `g`:
computes the baseline reference norm `T_ref` (all-void domain) and the temperature field `T`
with dual-threshold thermal phase interpolation (`eta_k=0.40`, `eta_Q=0.52`), returning
`(; T, T_ref, T_pnorm, T_cell)`.
"""
function _assemble_scalar(g::Grid2D, K0::Matrix{Float64}, coeffs::AbstractVector{Float64})
    I = Vector{Int}(undef, 16 * g.ne)
    J = Vector{Int}(undef, 16 * g.ne)
    V = Vector{Float64}(undef, 16 * g.ne)
    pos = 0
    @inbounds for e in 1:g.ne
        ce = coeffs[e]
        for b in 1:4, a in 1:4
            pos += 1
            I[pos] = g.cells[a, e]
            J[pos] = g.cells[b, e]
            V[pos] = ce * K0[a, b]
        end
    end
    return sparse(I, J, V, g.nn, g.nn)
end

function solve_vtm_static(g::Grid2D, rho_mean::Vector{Float64}; kmin::Float64=1e-5, pnorm::Int=10)
    K_lap = zeros(4, 4)
    for qp in g.quad
        K_lap .+= qp.w .* (qp.G' * qp.G)
    end
    I_int = g.interior

    # Reference temperature T_ref on all-void domain (k=1, Q=1)
    K_ref = _assemble_scalar(g, K_lap, ones(g.ne))
    Tref_vec = zeros(g.nn)
    Tref_vec[I_int] = cholesky(Symmetric(K_ref[I_int, I_int])) \ (g.B * ones(g.ne))[I_int]

    function pnorm_val(Tvec::Vector{Float64})
        peak = maximum(abs, Tvec)
        peak == 0.0 && return 0.0
        acc = 0.0
        @inbounds for e in 1:g.ne
            t1, t2, t3, t4 = Tvec[g.cells[1,e]], Tvec[g.cells[2,e]], Tvec[g.cells[3,e]], Tvec[g.cells[4,e]]
            for qp in g.quad
                tq = qp.N[1]*t1 + qp.N[2]*t2 + qp.N[3]*t3 + qp.N[4]*t4
                acc += qp.w * (tq / peak)^pnorm
            end
        end
        return peak * (acc / g.volume)^(1.0 / pnorm)
    end
    T_ref = pnorm_val(Tref_vec)

    # Actual thermal solve for rho_mean
    Q = Vector{Float64}(undef, g.ne)
    k_el = Vector{Float64}(undef, g.ne)
    @inbounds for e in 1:g.ne
        solid = _vtm_proj(rho_mean[e], 12.0, 0.40)
        hot   = _vtm_proj(rho_mean[e], 12.0, 0.52)
        a = 1.0 - hot
        z = a / 0.2
        Q[e] = a > 0.2 ? a : a * z^5 * (6.0 - 5.0 * z)
        k_el[e] = kmin + (1.0 - kmin) * (1.0 - solid)^3
    end
    K = _assemble_scalar(g, K_lap, k_el)
    T = zeros(g.nn)
    T[I_int] = cholesky(Symmetric(K[I_int, I_int])) \ (g.B * Q)[I_int]
    T_cell = [0.25 * (T[g.cells[1,e]] + T[g.cells[2,e]] + T[g.cells[3,e]] + T[g.cells[4,e]]) for e in 1:g.ne]
    return (; T, T_ref, T_pnorm = pnorm_val(T), T_cell)
end

"""
    solve_vdm_static(g::Grid2D, rho_mean; emin=1e-6, nu=0.3)

Static 1-DOF reduced Virtual Displacement Method (Yang et al., 2026, Fig. 16O) forward solver
on `g`: applies consistent Q1 virtual boundary tractions (`+1` on left/bottom/top, `-1` on right)
with the 4 corners pinned, returning `(; u, energy)` where `energy[e]` is the element virtual
strain energy `u_e' * K0_xx * u_e`.
"""
function solve_vdm_static(g::Grid2D, rho_mean::Vector{Float64}; emin::Float64=1e-6, nu::Float64=0.3)
    nnx, nny = g.nx + 1, g.ny + 1
    nid(ix, iy) = (iy - 1) * nnx + ix

    # Unit 1-DOF (x-component) plane-stress stiffness block K0_xx
    c11 = 1.0 / (1.0 - nu^2)
    c33 = 1.0 / (2.0 * (1.0 + nu))
    K0_xx = zeros(4, 4)
    for qp in g.quad, b in 1:4, a in 1:4
        K0_xx[a, b] += qp.w * (c11 * qp.G[1, a] * qp.G[1, b] + c33 * qp.G[2, a] * qp.G[2, b])
    end

    # Assemble global scalar x-stiffness with SIMP E(rho) = emin + (1-emin)*rho^3
    E_el = [emin + (1.0 - emin) * rho_mean[e]^3 for e in 1:g.ne]
    K = _assemble_scalar(g, K0_xx, E_el)

    # Consistent Q1 virtual boundary forces (Fig. 16O) and 4-corner pinning
    fvirt = zeros(g.nn)
    for (ix, sgn) in ((1, 1.0), (nnx, -1.0))
        w = [iy in (1, nny) ? 0.5 : 1.0 for iy in 1:nny]
        w ./= sum(w)
        for iy in 1:nny; fvirt[nid(ix, iy)] += sgn * w[iy]; end
    end
    for iy in (1, nny)
        w = [ix in (1, nnx) ? 0.5 : 1.0 for ix in 1:nnx]
        w ./= sum(w)
        for ix in 1:nnx; fvirt[nid(ix, iy)] += w[ix]; end
    end
    corners = Set((nid(1, 1), nid(nnx, 1), nid(1, nny), nid(nnx, nny)))
    keep = [n for n in 1:g.nn if !(n in corners)]

    u = zeros(g.nn)
    u[keep] = cholesky(Symmetric(K[keep, keep])) \ fvirt[keep]

    energy = zeros(g.ne)
    ue = zeros(4)
    @inbounds for e in 1:g.ne
        for a in 1:4; ue[a] = u[g.cells[a, e]]; end
        energy[e] = dot(ue, K0_xx * ue)
    end
    return (; u, energy)
end

end # module
