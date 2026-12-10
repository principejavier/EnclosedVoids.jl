"""
Module with functions to reproduce static benchmark results of the paper:

    "Eliminating enclosed voids in topology optimization using a linear PDE-constrained framework"

Main exported entry points:
  - `reproduce(...)`: runs the proposed linear PDE-constrained enclosed-void detector
    on `:fig4` (square void), `:fig5` (circular void), `:fig7` (Liu et al. 2015 Case 10
    bent labyrinth), `:thin_channel` (alias `:fig8`, straight narrow-throat cavity of
    length L = 40h and width w/h), and `:fig10` (2D sensitivity decomposition).
    Supports both row-sum reaction lumping (`lobatto=false`) and nodal Gauss-Lobatto
    reaction lumping (`lobatto=true`).
  - `solve_vtm(...)`: static 2D Virtual Temperature Method (Liu et al., 2015) reference solver.
  - `solve_vdm(...)`: static 2D Virtual Displacement Method (Yang et al., 2026) reference solver
    (1-DOF reduced and full 2-DOF variants).
  - `compare_methods(...)`: runs the proposed anisotropic PDE alongside VTM and VDM on the
    identical Gridap mesh and projected density field (`:thin_channel`, `:fig7`, `:fig4`, `:fig5`).
"""
module EnclosedVoids

using Gridap
using Gridap.CellData
using LinearAlgebra
using SparseArrays
using Statistics

export reproduce, solve_vtm, solve_vdm, compare_methods

# Auxiliary functions for row-sum lumping of the reaction mass matrix, see https://doi.org/10.1137/22M1488934
function lump!(A::AbstractArray{T,2}) where T
    for i in axes(A, 1)
        s = zero(T)
        for j in axes(A, 2)
            s += A[i, j]
            A[i, j] = zero(T)
        end
        A[i, i] = s
    end
end

function lump(a::DomainContribution)
    for array in values(a.dict)
        lazy_map(lump!, array)
    end
    return a
end

# Nodal 2x2 Gauss-Lobatto quadrature on reference Q1 quadrilaterals [0,1]^2
function gauss_lobatto_measure(Ω)
    coords = [Point(0.0, 0.0), Point(1.0, 0.0), Point(0.0, 1.0), Point(1.0, 1.0)]
    weights = [0.25, 0.25, 0.25, 0.25]
    q_lob = Gridap.ReferenceFEs.GenericQuadrature(coords, weights)
    return Measure(Ω, q_lob)
end

# Definition of the domain cases and their parameters
function unsupported_domain_case_error(domain_case::Symbol)
    error("Unsupported domain_case=$(domain_case). Use one of: :fig4, :fig5, :fig7, :thin_channel (:fig8), :fig10")
end

function default_nc(domain_case::Symbol)
    if domain_case == :fig7
        return (200, 150)
    elseif domain_case == :fig4 || domain_case == :fig5
        return (100, 100)
    elseif domain_case == :fig10 || domain_case == :thin_channel || domain_case == :fig8
        return (200, 200)
    else
        unsupported_domain_case_error(domain_case)
    end
end

function domain_spec(domain_case::Symbol, pars=nothing; nc=(200, 200), w_over_h::Float64=8.0)
    if domain_case in (:fig4, :fig10)
        @assert !isnothing(pars) "domain_case=$(domain_case) requires parameters, e.g. pars=[4.0, 10.0, 10.0]"
        p = pars
        L, H = 20.0, 20.0
        Ve = 4 * p[1]^2
        empty_region = x -> (((x[1] <= 2 || x[1] >= 18 || x[2] <= 2 || x[2] >= 18) ||
                              (abs(x[1] - p[2]) <= p[1] && abs(x[2] - p[3]) <= p[1])) ? 0.0 : 1.0)
        return (L=L, H=H, Ve=Ve, empty_region=empty_region)
    elseif domain_case == :fig5
        @assert !isnothing(pars) "domain_case=$(domain_case) requires parameters, e.g. pars=[4.0, 10.0, 10.0]"
        p = pars
        L, H = 20.0, 20.0
        Ve = π * p[1]^2
        empty_region = x -> (((x[1] <= 2 || x[1] >= 18 || x[2] <= 2 || x[2] >= 18) ||
                              ((x[1] - p[2])^2 + (x[2] - p[3])^2 <= p[1]^2)) ? 0.0 : 1.0)
        return (L=L, H=H, Ve=Ve, empty_region=empty_region)
    elseif domain_case == :fig7
        L, H = 20.0, 15.0
        Ve = 0.0
        empty_region = x -> (((1 <= x[1] <= 3 && x[2] <= 14) ||
                            (3 <= x[1] <= 5 && 12 <= x[2] <= 14) ||
                            (5 <= x[1] <= 6 && 7 <= x[2] <= 14) ||
                            (4 <= x[1] <= 5 && 7 <= x[2] <= 11) ||
                            (6 <= x[1] <= 19 && 7 <= x[2] <= 10)) ? 0.0 : 1.0)
        return (L=L, H=H, Ve=Ve, empty_region=empty_region)
    elseif domain_case == :thin_channel || domain_case == :fig8
        # Unit square [0,1]^2 with cavity [0.30,0.70]^2 (area 0.16) and straight throat
        # x in [0.70,0.90] (length L = 0.20 = 40h on 200x200) of width w = w_over_h * h.
        L, H = 1.0, 1.0
        h = L / nc[1]
        w = w_over_h * h
        Ve = w_over_h <= 0.0 ? 0.16 : 0.0
        empty_region = x -> begin
            in_outer = (x[1] <= 0.10 || x[1] >= 0.90 || x[2] <= 0.10 || x[2] >= 0.90)
            in_cav   = (x[1] >= 0.30 && x[1] <= 0.70 && x[2] >= 0.30 && x[2] <= 0.70)
            in_chan  = (w > 0.0) && (x[1] >= 0.70 && x[1] <= 0.90 && abs(x[2] - 0.50) <= 0.5 * w)
            (in_outer || in_cav || in_chan) ? 0.0 : 1.0
        end
        return (L=L, H=H, Ve=Ve, empty_region=empty_region)
    else
        unsupported_domain_case_error(domain_case)
    end
end

function set_tag_empty(model, empty_region::Function)
    function is_empty(coords)
        n = length(coords)
        x = (1 / n) * sum(coords)
        empty_region(x) == 0.0
    end

    labels = get_face_labeling(model)
    cell_entity = labels.d_to_dface_to_entity[end]
    empty_ = maximum(cell_entity) + 1
    solid_ = empty_ + 1

    grid = get_grid(model)
    cell_to_coords = get_cell_coordinates(grid)
    cell_to_is_empty = lazy_map(is_empty, cell_to_coords)
    cell_to_is_solid = lazy_map(!, cell_to_is_empty)
    empty = num_entities(labels) + 1
    solid = empty + 1
    cell_entity[Gridap.Arrays.collect1d(cell_to_is_empty)] .= empty
    cell_entity[Gridap.Arrays.collect1d(cell_to_is_solid)] .= solid
    add_tag!(labels, "empty", [empty])
    add_tag!(labels, "solid", [solid])

    return empty_, solid_
end

# Density function and its approximation (piecewise constant)
function set_density(model, Ω, empty_, solid_)
    function entity_to_ρ(entity)
        if entity == empty_
            ρ = 0.0
        elseif entity == solid_
            ρ = 1.0
        else
            ρ = -1.0
        end
        return ρ
    end

    ρ_reffe = ReferenceFE(lagrangian, Float64, 0)
    Q = TestFESpace(Ω, ρ_reffe, vector_type=Vector{Float64})
    P = Q
    labels = get_face_labeling(model)
    cell_entity = labels.d_to_dface_to_entity[end]
    ρ_dofs = map(entity_to_ρ, cell_entity)
    ρ_h = FEFunction(P, ρ_dofs)

    return ρ_h
end

function design_spaces(Ω)
    ρ_reffe = ReferenceFE(lagrangian, Float64, 0)
    P = TestFESpace(Ω, ρ_reffe, vector_type=Vector{Float64})

    ρf_reffe = ReferenceFE(lagrangian, Float64, 1)
    Qf = TestFESpace(Ω, ρf_reffe, vector_type=Vector{Float64})
    Pf = Qf
    return P, Pf, Qf
end

# Cell-averaged Q0 projection of a nodal Q1 FEFunction
function cell_average_q0(P, Ω, dΩ, fh)
    area_vec = assemble_vector(v -> ∫(v)dΩ, P)
    int_vec  = assemble_vector(v -> ∫(fh * v)dΩ, P)
    return FEFunction(P, int_vec ./ area_vec)
end

# PDE-based density filter see http://dx.doi.org/10.1002/nme.3072
struct Filter
    dΩ
    assem
    P
    Pf
    Qf
    ns
end

function (F::Filter)(ρ::AbstractVector{<:Real})
    ρh = FEFunction(F.P, ρ)
    b = assemble_vector(v -> ∫(v * ρh)F.dΩ, F.assem, F.Qf)
    ρfh = zero(F.Pf)
    x = get_free_dof_values(ρfh)
    solve!(x, F.ns, b)
    return x
end

function (F::Filter)(ρ_h)
    b = assemble_vector(v -> ∫(v * ρ_h)F.dΩ, F.assem, F.Qf)
    ρfh = zero(F.Pf)
    x = get_free_dof_values(ρfh)
    solve!(x, F.ns, b)
    xh = FEFunction(F.Pf, x)
    return xh
end

get_algebraic_operator(F::Filter) = F.ns

# Indicator function and its adjoint, section 3 of the paper
function set_indicator_function_spaces(Ω, ρh)
    φ_reffe = ReferenceFE(lagrangian, Float64, 1)
    Vφ = TestFESpace(Ω, φ_reffe, dirichlet_tags="boundary")
    dirichlet_values = get_free_dof_values(ρh)[Vφ.metadata.dirichlet_dof_to_node]
    Uφ = TrialFESpace(dirichlet_values, Vφ)
    return Vφ, Uφ
end

function set_adjoint_spaces(Ω)
    λφ_reffe = ReferenceFE(lagrangian, Float64, 1)
    Vλφ = TestFESpace(Ω, λφ_reffe, dirichlet_tags="boundary")
    Uλφ = TrialFESpace(Vλφ, 0.0)
    return Vλφ, Uλφ
end

function indicator_function(Vφ, Uφ, Ω, dΩ, ρh, p::Int, ε::Float64, ε1::Float64, ε2::Float64; lobatto::Bool=false)
    k(ρ) = (1 - ε) * (1.0 - ρ)^p + ε
    m(ρ) = ρ^p
    f(ρ) = m(ρ)

    a_diff(φ, ψ) = ∫(
        k ∘ (ρh) * (∇(ψ) ⋅ ∇(φ)) -
        k ∘ (ρh) * (1 - ε1) * (∇(ρh) ⋅ ∇(ψ)) ⋅ (∇(ρh) ⋅ ∇(φ)) / (ε2 + ∇(ρh) ⋅ ∇(ρh))
    )dΩ

    if lobatto
        dΩ_lob = gauss_lobatto_measure(Ω)
        aᵥ_lob(φ, ψ) = a_diff(φ, ψ) + ∫((m ∘ (ρh)) * (ψ * φ))dΩ_lob
        lᵥ_lob(ψ) = ∫(ψ * (f ∘ (ρh)))dΩ_lob
        op = AffineFEOperator(aᵥ_lob, lᵥ_lob, Uφ, Vφ)
        return solve(op)
    else
        aᵥ_rs(φ, ψ) = a_diff(φ, ψ) + lump(∫((m ∘ (ρh)) * (ψ * φ))dΩ)
        lᵥ_rs(ψ) = ∫(ψ * (f ∘ (ρh)))dΩ
        op = AffineFEOperator(aᵥ_rs, lᵥ_rs, Uφ, Vφ)
        return solve(op)
    end
end

# Backward-compatible 8-argument signature
indicator_function(Vφ, Uφ, dΩ, ρh, p::Int, ε::Float64, ε1::Float64, ε2::Float64) =
    indicator_function(Vφ, Uφ, get_triangulation(dΩ), dΩ, ρh, p, ε, ε1, ε2; lobatto=false)

# Here the adjoint variable λφ corresponds to \phi in the paper. We use this symbol because \phi and
# \varphi are not distinguishable in some editors. Note that the operator is self-adjoint, but
# boundary conditions (included in the space Uλφ) are different from those of φ (included in Uφ).
function adjoint(Vλφ, Uλφ, dΩ, ρh, p::Int, q::Int, ε::Float64, ε1::Float64, ε2::Float64)
    k(ρ) = (1 - ε) * (1.0 - ρ)^p + ε
    m(ρ) = ρ^p
    dF(ρ) = (-1) * q * (1 - ρ)^(q - 1)

    aᵥ(λφ, ψ) = ∫(
        k ∘ (ρh) * (∇(ψ) ⋅ ∇(λφ)) -
        k ∘ (ρh) * (1 - ε1) * (∇(ρh) ⋅ ∇(ψ)) ⋅ (∇(ρh) ⋅ ∇(λφ)) / (ε2 + ∇(ρh) ⋅ ∇(ρh))
    )dΩ + lump(∫((m ∘ (ρh)) * (ψ * λφ))dΩ)

    lᵥ(ψ) = ∫(ψ * (dF ∘ (ρh))) * dΩ

    op = AffineFEOperator(aᵥ, lᵥ, Uλφ, Vλφ)
    λφ = solve(op)
    return λφ
end

function sensitivity(P, Pf, Vλφ, Uλφ, ρh, ρth, dρth, φh, Ω, dΩ, Γ, dΓ, F, p::Int, q::Int, ε::Float64, ε1::Float64, ε2::Float64; write_vtk=false, vtk_prefix="test_sensitivity")
    k(ρ) = (1 - ε) * (1.0 - ρ)^p + ε
    dk(ρ) = -p * (1 - ε) * (1.0 - ρ)^(p - 1)
    m(ρ) = ρ^p
    dm(ρ) = p * ρ^(p - 1)
    dF(ρ) = (-1) * q * (1 - ρ)^(q - 1)

    λφ = adjoint(Vλφ, Uλφ, dΩ, ρh, p, q, ε, ε1, ε2)

    l1(v) = ∫(dF ∘ (ρth) * φh * v)dΩ
    l1_v = assemble_vector(l1, Pf)
    wv1 = similar(l1_v)
    solve!(wv1, get_algebraic_operator(F), l1_v)
    wh1 = FEFunction(Pf, wv1)
    term1(δρ) = ∫(wh1 * δρ)dΩ

    l2(v) = ∫(dk ∘ (ρth) * (∇(φh) ⋅ ∇(λφ)) * v * dρth)dΩ
    l2_v = assemble_vector(l2, Pf)
    wv2 = similar(l2_v)
    solve!(wv2, get_algebraic_operator(F), l2_v)
    wh2 = FEFunction(Pf, wv2)
    term2(δρ) = ∫(wh2 * δρ)dΩ

    l3(v) = ∫(dm ∘ (ρth) * φh * λφ * v * dρth)dΩ
    l3_v = assemble_vector(l3, Pf)
    wv3 = similar(l3_v)
    solve!(wv3, get_algebraic_operator(F), l3_v)
    wh3 = FEFunction(Pf, wv3)
    term3(δρ) = ∫(wh3 * δρ)dΩ

    l4(v) = ∫(dm ∘ (ρth) * λφ * v * dρth)dΩ
    l4_v = assemble_vector(l4, Pf)
    wv4 = similar(l4_v)
    solve!(wv4, get_algebraic_operator(F), l4_v)
    wh4 = FEFunction(Pf, wv4)
    term4(δρ) = ∫((-1) * wh4 * δρ)dΩ

    n = get_normal_vector(Γ)
    l5(v) = ∫((∇(λφ) ⋅ n) * v * dρth)dΓ
    l5_v = assemble_vector(l5, Pf)
    wv5 = similar(l5_v)
    solve!(wv5, get_algebraic_operator(F), l5_v)
    wh5 = FEFunction(Pf, wv5)
    term5(δρ) = ∫((-1) * wh5 * δρ)dΩ

    term1_v = assemble_vector(term1, P)
    term2_v = assemble_vector(term2, P)
    term3_v = assemble_vector(term3, P)
    term4_v = assemble_vector(term4, P)
    term5_v = assemble_vector(term5, P)
    DVδρ(δρ) = term1(δρ) + term2(δρ) + term3(δρ) + term4(δρ) + term5(δρ)
    DVδρ_v = assemble_vector(DVδρ, P)

    if write_vtk
        writevtk(
            Ω,
            vtk_prefix * "_sensitivity",
            cellfields=[
                "DVδρ" => FEFunction(P, DVδρ_v),
                "term1" => FEFunction(P, term1_v),
                "term2" => FEFunction(P, term2_v),
                "term3" => FEFunction(P, term3_v),
                "term4" => FEFunction(P, term4_v),
                "term5" => FEFunction(P, term5_v),
            ]
        )
    end

    return DVδρ_v
end

# ------------------------------------------------------------------------------
# Static Virtual Temperature Method (VTM, Liu et al. 2015) in Gridap
# ------------------------------------------------------------------------------
function _smooth_proj(x::Float64, β::Float64, η::Float64)
    s = tanh(β * η) + tanh(β * (1.0 - η))
    return (tanh(β * η) + tanh(β * (x - η))) / s
end

"""
    solve_vtm(model, Ω, dΩ, P, ρth; kmin=1e-5, pnorm=10)

Static 2D Virtual Temperature Method (Liu et al., 2015) reference forward solver on a
Gridap mesh using dual-threshold interpolation (η_k = 0.40, η_Q = 0.52, β = 12).
Returns `(Th, Te, T_pnorm, T_ref)`.
"""
function solve_vtm(model, Ω, dΩ, P, ρth; kmin::Float64=1e-5, pnorm::Int=10)
    ρe_h = cell_average_q0(P, Ω, dΩ, ρth)
    ρe = get_free_dof_values(ρe_h)

    k_dofs = similar(ρe)
    Q_dofs = similar(ρe)
    for i in eachindex(ρe)
        solid = _smooth_proj(ρe[i], 12.0, 0.40)
        hot   = _smooth_proj(ρe[i], 12.0, 0.52)
        a = 1.0 - hot
        z = a / 0.2
        Q_dofs[i] = a > 0.2 ? a : a * z^5 * (6.0 - 5.0 * z)
        k_dofs[i] = kmin + (1.0 - kmin) * (1.0 - solid)^3
    end
    kh = FEFunction(P, k_dofs)
    Qh = FEFunction(P, Q_dofs)

    reffe = ReferenceFE(lagrangian, Float64, 1)
    VT = TestFESpace(Ω, reffe, dirichlet_tags="boundary")
    UT = TrialFESpace(VT, 0.0)

    # Reference temperature T_ref for a fully void domain (k = 1, Q = 1)
    op_ref = AffineFEOperator((T, v) -> ∫(∇(T) ⋅ ∇(v))dΩ, v -> ∫(v)dΩ, UT, VT)
    Tref_h = solve(op_ref)

    op = AffineFEOperator((T, v) -> ∫(kh * (∇(T) ⋅ ∇(v)))dΩ, v -> ∫(Qh * v)dΩ, UT, VT)
    Th = solve(op)

    V_tot = sum(∫(1.0)dΩ)
    function _pnorm(fh)
        peak = maximum(abs, get_free_dof_values(fh))
        peak == 0.0 && return 0.0
        pfn(t) = (t / peak)^pnorm
        val = sum(∫(pfn ∘ fh)dΩ)
        return peak * (val / V_tot)^(1.0 / pnorm)
    end

    T_ref = _pnorm(Tref_h)
    T_pnorm = _pnorm(Th)
    Te = cell_average_q0(P, Ω, dΩ, Th)
    return (Th=Th, Te=Te, T_pnorm=T_pnorm, T_ref=T_ref)
end

# ------------------------------------------------------------------------------
# Static Virtual Displacement Method (VDM, Yang et al. 2026) in Gridap
# ------------------------------------------------------------------------------
"""
    solve_vdm(model, Ω, dΩ, P, ρth; full2d=false, E0=1.0, Emin=1e-6, ν=0.3)

Static 2D Virtual Displacement Method (Yang et al., 2026) reference forward solver on a
Gridap `CartesianDiscreteModel`. Fixes the four corner vertices (`tag_1..tag_4`) and
applies unit virtual boundary tractions on the four edges (`tag_5..tag_8`).
When `full2d=false`, solves the 1-DOF reduced x-displacement model (Fig. 16O);
when `full2d=true`, solves the full 2-DOF plane-stress virtual elasticity model.
Returns `(uh, evh)` where `evh` is the Q0 element virtual strain energy field.
"""
function solve_vdm(model, Ω, dΩ, P, ρth; full2d::Bool=false, E0::Float64=1.0, Emin::Float64=1e-6, ν::Float64=0.3)
    ρe_h = cell_average_q0(P, Ω, dΩ, ρth)
    ρe = get_free_dof_values(ρe_h)
    Eh = FEFunction(P, [Emin + (E0 - Emin) * r^3 for r in ρe])

    Γ_bot   = BoundaryTriangulation(model; tags="tag_5")
    Γ_top   = BoundaryTriangulation(model; tags="tag_6")
    Γ_left  = BoundaryTriangulation(model; tags="tag_7")
    Γ_right = BoundaryTriangulation(model; tags="tag_8")
    dΓ_bot   = Measure(Γ_bot, 2)
    dΓ_top   = Measure(Γ_top, 2)
    dΓ_left  = Measure(Γ_left, 2)
    dΓ_right = Measure(Γ_right, 2)

    L_edge = sum(∫(1.0)dΓ_bot)
    H_edge = sum(∫(1.0)dΓ_left)
    corners = ["tag_1", "tag_2", "tag_3", "tag_4"]

    if !full2d
        # 1-DOF reduced VDM (x-displacement with u_y = 0, plane stress)
        c_xx = 1.0 / (1.0 - ν^2)
        c_xy = 1.0 / (2.0 * (1.0 + ν))
        reffe = ReferenceFE(lagrangian, Float64, 1)
        Vu = TestFESpace(Ω, reffe, dirichlet_tags=corners)
        Uu = TrialFESpace(Vu, 0.0)

        a_u1(u, v) = ∫(Eh * (c_xx * (∇(u) ⋅ VectorValue(1.0, 0.0)) * (∇(v) ⋅ VectorValue(1.0, 0.0)) +
                             c_xy * (∇(u) ⋅ VectorValue(0.0, 1.0)) * (∇(v) ⋅ VectorValue(0.0, 1.0))))dΩ
        l_u1(v) = ∫((1.0 / H_edge) * v)dΓ_left + ∫((-1.0 / H_edge) * v)dΓ_right +
                  ∫((1.0 / L_edge) * v)dΓ_bot  + ∫((1.0 / L_edge) * v)dΓ_top

        uh = solve(AffineFEOperator(a_u1, l_u1, Uu, Vu))
        ev_density(g) = c_xx * g[1]^2 + c_xy * g[2]^2
        ev_vec = assemble_vector(v -> ∫((ev_density ∘ ∇(uh)) * v)dΩ, P)
        return (uh=uh, evh=FEFunction(P, ev_vec))
    else
        # Full 2-DOF plane-stress virtual elasticity with inward normal boundary tractions
        λ0 = ν / (1.0 - ν^2)
        μ0 = 1.0 / (2.0 * (1.0 + ν))
        I2 = TensorValue(1.0, 0.0, 0.0, 1.0)
        σ0(ε_u) = λ0 * tr(ε_u) * I2 + 2.0 * μ0 * ε_u

        reffe = ReferenceFE(lagrangian, VectorValue{2,Float64}, 1)
        Vu = TestFESpace(Ω, reffe, dirichlet_tags=corners)
        Uu = TrialFESpace(Vu, VectorValue(0.0, 0.0))

        a_u2(u, v) = ∫(Eh * (σ0(ε(u)) ⊙ ε(v)))dΩ
        l_u2(v) = ∫((VectorValue(1.0, 0.0) / H_edge) ⋅ v)dΓ_left  +
                  ∫((VectorValue(-1.0, 0.0) / H_edge) ⋅ v)dΓ_right +
                  ∫((VectorValue(0.0, 1.0) / L_edge) ⋅ v)dΓ_bot   +
                  ∫((VectorValue(0.0, -1.0) / L_edge) ⋅ v)dΓ_top

        uh = solve(AffineFEOperator(a_u2, l_u2, Uu, Vu))
        ev_vec = assemble_vector(v -> ∫((σ0(ε(uh)) ⊙ ε(uh)) * v)dΩ, P)
        return (uh=uh, evh=FEFunction(P, ev_vec))
    end
end

# Helper to build model, spaces, filter, and projected density for a domain_case
function _prepare_case(domain_case::Symbol, nc, order::Int, β::Float64, pars, r_coeff::Float64, w_over_h::Float64)
    nc_eff = isnothing(nc) ? default_nc(domain_case) : nc
    spec = domain_spec(domain_case, pars; nc=nc_eff, w_over_h=w_over_h)
    L, H, Ve = spec.L, spec.H, spec.Ve
    h = L / nc_eff[1]
    domain = (0, L, 0, H)

    model = CartesianDiscreteModel(domain, nc_eff)
    Ω = Interior(model)
    dΩ = Measure(Ω, 2 * order)
    Γ = BoundaryTriangulation(model)
    dΓ = Measure(Γ, 2 * order)

    empty_, solid_ = set_tag_empty(model, spec.empty_region)
    P, Pf, Qf = design_spaces(Ω)
    ρh = set_density(model, Ω, empty_, solid_)

    rh = r_coeff * h
    af(u, v) = ∫(((rh)^2) * (∇(v) ⋅ ∇(u)) + (v * u))dΩ
    Tm = SparseMatrixCSC{Float64, Int64}
    Tv = Vector{Float64}
    assem = SparseMatrixAssembler(Tm, Tv, Pf, Qf)
    Kf = assemble_matrix(af, assem, Pf, Qf)
    nsKf = numerical_setup(symbolic_setup(LUSolver(), Kf), Kf)
    F = Filter(dΩ, assem, P, Pf, Qf, nsKf)

    ρfh = F(ρh)
    ρf = get_free_dof_values(ρfh)

    η = 0.5
    T(ρ) = (tanh(β * η) + tanh(β * (ρ - η))) / (tanh(β * η) + tanh(β * (1.0 - η)))
    dT(ρ) = β * (1.0 - tanh(β * (ρ - η))^2) / (tanh(β * η) + tanh(β * (1.0 - η)))

    ρt = T.(ρf)
    ρth = FEFunction(Pf, ρt)
    dρth = (ρ -> dT(ρ)) ∘ ρfh

    return (model=model, Ω=Ω, dΩ=dΩ, Γ=Γ, dΓ=dΓ, P=P, Pf=Pf, Qf=Qf,
            F=F, ρh=ρh, ρth=ρth, dρth=dρth, nc_eff=nc_eff, L=L, H=H, Ve=Ve)
end

function reproduce(; domain_case=:fig4, nc=nothing, order=1, p=8, q=8, ε=1.0e-8, ε1=1.0, ε2=1.0e-8, β=4.0, pars=[4.0 10.0 10.0], r_coeff=0.5, w_over_h=8.0, lobatto=false, write_vtk=true, vtk_prefix="test")
    st = _prepare_case(domain_case, nc, order, Float64(β), pars, Float64(r_coeff), Float64(w_over_h))
    Vφ, Uφ = set_indicator_function_spaces(st.Ω, st.ρth)

    φh = indicator_function(Vφ, Uφ, st.Ω, st.dΩ, st.ρth, p, ε, ε1, ε2; lobatto=lobatto)
    g(ρ) = (1 - ρ)^q
    Vh = sum(∫((g ∘ (st.ρth)) * φh)st.dΩ)

    DVδρ_v = nothing

    if write_vtk
        if domain_case == :fig10
            Vλφ, Uλφ = set_adjoint_spaces(st.Ω)
            DVδρ_v = sensitivity(
                st.P, st.Pf, Vλφ, Uλφ, st.ρh, st.ρth, st.dρth, φh, st.Ω, st.dΩ, st.Γ, st.dΓ, st.F,
                p, q, ε, ε1, ε2;
                write_vtk=true,
                vtk_prefix=vtk_prefix
            )
        else
            vtk_fields = Any[
                "ρh" => st.ρh,
                "ρth" => st.ρth,
                "grad(ρth)" => ∇(st.ρth),
                "φh" => φh,
                "Vev" => ((g ∘ (st.ρth)) * φh),
            ]

            writevtk(
                st.Ω,
                vtk_prefix,
                cellfields=vtk_fields
            )
        end
    end

    println("=== Enclosed voids reproducer finished ===")
    println("nc = ", st.nc_eff)
    println("Vh = ", Vh)
    println("domain_case = ", domain_case)
    println("Ve(analytical) = ", st.Ve)
    if st.Ve > 0.0
        println("Vh/Ve = ", Vh / st.Ve)
    else
        println("Vh/V = ", Vh / (st.L * st.H))
    end
    if write_vtk
        println("vtk prefix = ", vtk_prefix)
    end
    return Vh, st.Ve, DVδρ_v
end

"""
    compare_methods(; domain_case=:thin_channel, w_over_h=8.0, nc=nothing,
                      p=8, q=1, ε=4.0e-4, ε1=1.0e-6, ε2=1.0e-8, β=64.0,
                      r_coeff=0.5, lobatto=true, full2d_vdm=false,
                      write_vtk=false, vtk_prefix="compare")

Runs the proposed PDE (both isotropic `ε1 = 1.0` and anisotropic `ε1`), static VTM
(Liu et al., 2015), and static VDM (Yang et al., 2026) on the identical Gridap mesh and
filtered/projected density field. Supports `:thin_channel` (`:fig8`), `:fig7` (Liu Case 10
labyrinth), `:fig4`, and `:fig5`.
"""
function compare_methods(; domain_case=:thin_channel, w_over_h=8.0, nc=nothing, order=1,
                          p=8, q=1, ε=4.0e-4, ε1=1.0e-6, ε2=1.0e-8, β=64.0,
                          pars=[4.0 10.0 10.0], r_coeff=0.5, lobatto=true, full2d_vdm=false,
                          write_vtk=false, vtk_prefix="compare")
    st = _prepare_case(domain_case, nc, order, Float64(β), pars, Float64(r_coeff), Float64(w_over_h))
    Vφ, Uφ = set_indicator_function_spaces(st.Ω, st.ρth)
    g(ρ) = (1 - ρ)^q
    V_tot = st.L * st.H

    φ_iso   = indicator_function(Vφ, Uφ, st.Ω, st.dΩ, st.ρth, p, ε, 1.0, ε2; lobatto=lobatto)
    φ_aniso = indicator_function(Vφ, Uφ, st.Ω, st.dΩ, st.ρth, p, ε, ε1,  ε2; lobatto=lobatto)
    Vev_iso   = sum(∫((g ∘ (st.ρth)) * φ_iso)st.dΩ)
    Vev_aniso = sum(∫((g ∘ (st.ρth)) * φ_aniso)st.dΩ)

    vtm = solve_vtm(st.model, st.Ω, st.dΩ, st.P, st.ρth)
    vdm = solve_vdm(st.model, st.Ω, st.dΩ, st.P, st.ρth; full2d=full2d_vdm)

    # Probe interior cavity cells for median field statistics on :thin_channel and :fig7
    grid = get_grid(st.model)
    cell_coords = get_cell_coordinates(grid)
    probe_cells = Int[]
    for (e, pts) in enumerate(cell_coords)
        xc = sum(pts) / length(pts)
        if domain_case in (:thin_channel, :fig8)
            if 0.325 <= xc[1] <= 0.675 && 0.325 <= xc[2] <= 0.675
                push!(probe_cells, e)
            end
        elseif domain_case == :fig7
            if 10.0 <= xc[1] <= 18.0 && 7.5 <= xc[2] <= 9.5
                push!(probe_cells, e)
            end
        end
    end

    φ_iso_c   = get_free_dof_values(cell_average_q0(st.P, st.Ω, st.dΩ, φ_iso))
    φ_aniso_c = get_free_dof_values(cell_average_q0(st.P, st.Ω, st.dΩ, φ_aniso))
    Te_c      = get_free_dof_values(vtm.Te)
    ev_c      = get_free_dof_values(vdm.evh)
    T_bar     = 10.0 * vtm.T_ref

    φ_iso_med   = isempty(probe_cells) ? NaN : median(φ_iso_c[probe_cells])
    φ_aniso_med = isempty(probe_cells) ? NaN : median(φ_aniso_c[probe_cells])
    T_med_ratio = isempty(probe_cells) ? NaN : median(Te_c[probe_cells]) / T_bar
    ev_med      = isempty(probe_cells) ? NaN : median(ev_c[probe_cells])

    if write_vtk
        writevtk(
            st.Ω,
            vtk_prefix,
            cellfields=[
                "rho_t"     => st.ρth,
                "phi_iso"   => φ_iso,
                "phi_aniso" => φ_aniso,
                "T_vtm"     => vtm.Th,
                "T_over_Tbar" => vtm.Th / T_bar,
                "u_vdm"     => vdm.uh,
                "ev_vdm"    => vdm.evh,
            ]
        )
    end

    println("=== Static multi-method comparison ($(domain_case), nc=$(st.nc_eff)) ===")
    println("  Proposed (ε1=1.0)    : Vev/V = $(round(100 * Vev_iso / V_tot; digits=3))%, probe φ_med = $(round(φ_iso_med; sigdigits=4))")
    println("  Proposed (ε1=$(ε1)) : Vev/V = $(round(100 * Vev_aniso / V_tot; digits=3))%, probe φ_med = $(round(φ_aniso_med; sigdigits=4))")
    println("  VTM (T̄ = 10 T_ref)   : ||T||_10/T̄ = $(round(vtm.T_pnorm / T_bar; digits=3)), probe T_med/T̄ = $(round(T_med_ratio; digits=3))")
    println("  VDM ($(full2d_vdm ? "2-DOF" : "1-DOF"))        : probe median virtual strain energy e_v = $(ev_med)")

    return (
        Vev_iso=Vev_iso, Vev_aniso=Vev_aniso,
        φ_iso_med=φ_iso_med, φ_aniso_med=φ_aniso_med,
        vtm_pnorm_over_Tbar=vtm.T_pnorm / T_bar, vtm_med_over_Tbar=T_med_ratio,
        vdm_ev_med=ev_med, vdm_ev_max=isempty(probe_cells) ? maximum(ev_c) : maximum(ev_c[probe_cells]),
        φ_iso=φ_iso, φ_aniso=φ_aniso, vtm=vtm, vdm=vdm,
    )
end

end
