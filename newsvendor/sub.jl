using JuMP, Gurobi, Statistics, Random, Distributions

function run_newsvendor_sub(x::Vector{Float64}, β::Vector{Float64}, γ::Vector{Float64},
    αg::Vector{Float64}, βg::Vector{Float64}, 
    αb::Vector{Float64}, βb::Vector{Float64}; data)

    # Dimensions
    I1 = length(data)
    I2 = length(data) + 1
    Kg = size(αg, 1)
    Kb = size(αb, 1)

    data_matrix = hcat(data...)
    cov_matrix = cov(data_matrix)

    # Recompute data moments
    μ = [mean(data[i]) for i=1:I1]
    σ = push!([std(data[i])^2 for i=1:I1], ones(I1)' * cov_matrix * ones(I1))
    ξl = [minimum(data[i]) for i=1:I1]
    ξu = [maximum(data[i]) for i=1:I1]

    # Build and solve model
    model = Model(Gurobi.Optimizer)
    set_silent(model)

    set_optimizer_attribute(model, "FeasibilityTol", 1e-8)
    set_optimizer_attribute(model, "OptimalityTol", 1e-8)

    @variables(model, begin
        y[p=1:(I1*6)], Bin
        w[m=1:I1]
        z[m=1:I2] >= 0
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
            c_soc = [0.5    [0.0 for i=1:I1]... 0.5]
            A_soc = [-0.5   [0.0 for i=1:I1]... 0.5;
                    -sum(μ) [1.0 for i=1:I1]... 0.0]
            soc_matrices[m] = vcat(c_soc, A_soc)
        end
    end

    @constraints(model, begin
        [m=1:I1], sum(y[6m-5:6m]) == 1

        w .>= ξl
        w .<= ξu

        [m=1:I1], soc_matrices[m] * [1, w[m], z[m]] in SecondOrderCone()
        soc_matrices[I2] * [1, [w[m] for m=1:I1]..., z[I2]] in SecondOrderCone()
    end)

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
    
    @objective(model, Max,
        # constant contribution from y
        sum(val_1[i] * y[i] for i in 1:length(val_1)) +
        # interaction between w and y via val_2
        sum((val_2[:,m]' * y[6*m-5:6m]) * w[m] for m in 1:I1) -
        # linear penalties on w and z
        sum(w[m] * β[m] for m in 1:I1) -
        sum(γ[n] * z[n] for n in 1:I2)
    )
    optimize!(model)

    return model, abs.(round.(value.(y))), value.(w), value.(z)
end
