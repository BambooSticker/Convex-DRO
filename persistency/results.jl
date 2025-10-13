using JuMP, Gurobi, Distributions, LinearAlgebra
include("primal.jl")
include("network_info.jl")
include("monte_carlo.jl")

using Random
Random.seed!(15)
α_dist = Distributions.Uniform(-0.25, 0.5)

# moments
μ  = [(e == (1,1,3) ? 10.2 : 10) for e in E]
σ  = [2.0 for e in E]
ξl = μ - 3σ 
ξu = μ + 3σ 

n = length(E)

Σ = Matrix{Float64}(undef, n, n)
for i in 1:n
    for j in i:n
        if i == j
            Σ[i,j] = σ[i]^2
        else
            α = rand(α_dist)
            val = α * σ[i] * σ[j]
            Σ[i,j] = val
            Σ[j,i] = val
        end
    end
end

println("Is the covariance matrix symmetric? ", issymmetric(Σ))
println("Is the covariance matrix PSD? ", isposdef(Σ))

f_vecs_pcm = []
for i=1:I1
    f_vec = [j == i ? 2 : - 0.5 for j=1:I1]
    push!(f_vecs_pcm, f_vec)
end
σI2_pcm = [f' * Σ * f for f in f_vecs_pcm]


I = size(y_scenarios,1)

# Marginal moment (MM)
model_primal_mm, duration_mm, pers_mm, w_vals_mm, z_vals_mm = solve_primal(y_scenarios, E, μ, σ, [], [], ξl, ξu)

# Partial cross-moment (PCM)
model_primal_pcm, duration_pcm, pers_pcm, w_vals_pcm, z_vals_pcm = solve_primal(y_scenarios, E, μ, σ, σI2_pcm, f_vecs_pcm, ξl, ξu)

pers_mcs, duration_mcs = mc_simulation(μ, Σ, y_scenarios, N=10000)

println("------------------------------")
println("Expected duration:")
println("- MCS: $(duration_mcs)")
println("- DRO-MM: $(duration_mm)")
println("- DRO-PCM: $(duration_pcm)")

println("Persistency:")
println("- MCS:     $(pers_mcs)")
println("- DRO-MM:  $(pers_mm)")
println("- DRO-PCM: $(pers_pcm)")

# Save covariance matrix to CSV
using DelimitedFiles
writedlm(joinpath(@__DIR__, "covariance_matrix.csv"), Σ, ',')
println("Covariance matrix saved to ", joinpath(@__DIR__, "covariance_matrix.csv"))