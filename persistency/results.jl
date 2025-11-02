using JuMP, Gurobi, Distributions, LinearAlgebra
include("primal.jl")
include("network_info.jl")
include("monte_carlo.jl")

using Random
Random.seed!(15)

# moments
μ  = [(e == (1,1,3) ? 10.2 : 10) for e in E]
σ  = [2.0 for e in E]
ξl = μ - 3σ 
ξu = μ + 3σ 

n = length(E)

Σ = Matrix{Float64}(undef, n, n)
for i in 1:n
    for j in 1:n
        if i == j
            Σ[i, j] = σ[i]^2
        elseif (i == 4 && j == 5) || (i == 5 && j == 4)
            Σ[i, j] = 0.5 * σ[i] * σ[j]
        elseif (i == 6 && j == 7) || (i == 7 && j == 6)
            Σ[i, j] = - 0.75 * σ[i] * σ[j]
        else
            Σ[i, j] = 0.0
        end
    end
end

println("Is the covariance matrix symmetric? ", issymmetric(Σ))
println("Is the covariance matrix PSD? ", isposdef(Σ))

# Correlation diagnostics
R = Matrix{Float64}(undef, n, n)
for i in 1:n, j in 1:n
    if i == j
        R[i, j] = 1.0
    else
        R[i, j] = Σ[i, j] / (σ[i] * σ[j])
    end
end

# Verify all other off-diagonal correlations are zero
nonzero_pairs = [(i, j) for i in 1:n for j in i+1:n if !((i == 4 && j == 5) || (i == 6 && j == 7)) && abs(R[i, j]) > 1e-12]
if isempty(nonzero_pairs)
    println("All other off-diagonal correlations are zero.")
else
    println("Non-zero correlations found at pairs: ", nonzero_pairs)
end

f_vecs_pcm = []
for i=1:I1
    f_vec = [j == i ? 1. : -.25 for j=1:I1]
    push!(f_vecs_pcm, f_vec)
end

σI2_pcm = [f' * Σ * f for f in f_vecs_pcm]

I = size(y_scenarios,1)

# Marginal moment (MM)
model_primal_mm, duration_mm, pers_mm, w_vals_mm, z_vals_mm = solve_primal(y_scenarios, E, μ, σ, [], [], ξl, ξu)

# Partial cross-moment (PCM)
model_primal_pcm, duration_pcm, pers_pcm, w_vals_pcm, z_vals_pcm = solve_primal(y_scenarios, E, μ, σ, σI2_pcm, f_vecs_pcm, ξl, ξu)

pers_mcs, duration_mcs = mc_simulation(μ, Σ, y_scenarios, N=50000)

println("------------------------------")
println("Expected duration:")
println("- MCS: $(duration_mcs)")
println("- DRO-MM: $(duration_mm)")
println("- DRO-PCM: $(duration_pcm)")
println("------------------------------")
println("Persistency:")
println("- MCS:     $(pers_mcs)")
println("- DRO-MM:  $(pers_mm)")
println("- DRO-PCM: $(pers_pcm)")