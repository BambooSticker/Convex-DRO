using JuMP, Gurobi, Statistics, Random, Distributions

function run_newsvendor_master(data::Vector{Any}, y_scenarios, c::Float64, v::Float64, 
    αg::Vector{Float64}, βg::Vector{Float64}, 
    αb::Vector{Float64}, βb::Vector{Float64}, 
    ϵ::Float64)
    # Dimensions
    I1 = length(data)
    I2 = I1 + 1
    Kg = size(αg, 1)
    Kb = size(αb, 1)

    cov_matrix = cov(hcat(data...))
    μ = [mean(data[i]) for i=1:I1]
    σ = push!([std(data[i])^2 for i=1:I1], ones(I1)' * cov_matrix * ones(I1))
    ξl = [minimum(data[i]) for i=1:I1]
    ξu = [maximum(data[i]) for i=1:I1]

    # Number of scenarios
    I = size(y_scenarios, 1)

    model = Model(Gurobi.Optimizer)
    set_silent(model)

    # set_optimizer_attribute(model, "FeasibilityTol", 1e-9)
    # set_optimizer_attribute(model, "OptimalityTol", 1e-9)

    @variables(model, begin
        x[m=1:I1] >= 0
        t
        α
        β[m=1:I1]
        γ[m=1:I2] >= 0
        δ[n=1:3, m=1:I2, i=0:I] # each SOC has 3 dimensions
        θu[m=1:I1, i=0:I] >= 0
        θl[m=1:I1, i=0:I] <= 0
    end)

    # SOC matrices
    soc_matrices = Vector{Matrix{Float64}}(undef, I2)
    for m in 1:I2
        if m <= I1
            c_soc = [0.5, 0.0, 0.5]
            A_soc = [-0.5  0.0  0.5;
                    -μ[m] 1.0  0.0]
            soc_matrices[m] = [c_soc'; A_soc]
        else
            c_soc = [0.5  [0.0 for i=1:I1]... 0.5]
            A_soc = [-0.5 [0.0 for i=1:I1]... 0.5;
                    -sum(μ) [1.0 for i=1:I1]...  0.0]
            soc_matrices[m] = vcat(c_soc, A_soc)
        end
    end

    val_1 = vcat((
        [
            [ - αg[k] * x[m] - βg[k] for k in 1:Kg]...
            [ - (v + αb[k]) * x[m] + βb[k] for k in 1:Kb]...
        ] for m=1:I1)...)
        
    # val_2 = hcat(g .- v, b)
    val_2 = hcat((
        [
            [ (αg[k] - v) for k in 1:Kg]...
            [ αb[k] for k in 1:Kb]...
        ] for m=1:I1)...)

    @constraints(model, begin
        α - ξl'θl[:,0] - ξu'θu[:,0] - sum(soc_matrices[m][:,1]'δ[:,m,0] for m=1:I2) >= t # u[0]
        [i=1:I], α - ξl'θl[:,i] - ξu'θu[:,i] - sum(soc_matrices[m][:,1]'δ[:,m,i] for m=1:I2) >= val_1'y_scenarios[i,:] # u[i]

        [m=1:I1], β[m] + θl[m,0] + θu[m,0] - soc_matrices[m][:,2]'δ[:,m,0] - soc_matrices[I2][:,m+1]'δ[:,I2,0] == 0 # w[0]
        # β[m] + θl[m,0] + θu[m,0] - soc_matrices[I2][:,2]'δ[:,I2,0] == 0

        [m=1:I1, i=1:I], β[m] + θl[m,i] + θu[m,i] - soc_matrices[m][:,2]'δ[:,m,i] - soc_matrices[I2][:,m+1]'δ[:,I2,i] == val_2[:,m]'y_scenarios[i,6m-5:6m] # w[i]

        [m=1:I2, i=0:I], γ[m] - soc_matrices[m][:,end]'δ[:,m,i] >= 0 # z[i]

        [m=1:I2, i=0:I], δ[:,m,i] in SecondOrderCone()
    end)

    @objective(model, Min, sum(c*x[m] for m=1:I1) + (α + μ'β + σ'γ - ϵ*t)/(1-ϵ))
    optimize!(model)

    # Return decision variables
    return model, value.(x), value(t), value(α), value.(β), value.(γ)
end