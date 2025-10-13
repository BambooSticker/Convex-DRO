using JuMP, Gurobi, Statistics, Random, Distributions

function run_newsvendor_primal(x::Vector{Float64}, t::Float64, c::Float64, v::Float64, 
    αg::Vector{Float64}, βg::Vector{Float64}, 
    αb::Vector{Float64}, βb::Vector{Float64}; data, y_scenarios)
    """
    Primal model for second-stage decisions
    Parametrized by first-stage decisions `x` and `t`
    """
    # Dimensions
    I1 = length(x)
    I2 = length(x) + 1
    I = size(y_scenarios, 1)
    Kg = size(αg, 1)
    Kb = size(αb, 1)

    cov_matrix = cov(hcat(data...))
    
    # Recompute data moments
    μ = [mean(data[i]) for i=1:I1]
    σ = push!([std(data[i])^2 for i=1:I1], ones(I1)' * cov_matrix * ones(I1))
    ξl = [minimum(data[i]) for i=1:I1]
    ξu = [maximum(data[i]) for i=1:I1]

    # Build and solve model
    model = Model(Gurobi.Optimizer)
    set_silent(model)

    @variables(model, begin
        u[i=0:I] >= 0
        w[m=1:I1, i=0:I]
        z[n=1:I2, i=0:I] >= 0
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

    @constraints(model, begin
        sum(u[i] for i=0:I) == 1
        sum(w[:,i] for i=0:I) .== μ
        sum(z[:,i] for i=0:I) .<= σ

        [i=0:I], w[:,i] .>= ξl.*u[i]
        [i=0:I], w[:,i] .<= ξu.*u[i]

        [m=1:I1, i=0:I], soc_matrices[m] * [u[i], w[m,i], z[m,i]] in SecondOrderCone()
        [i=0:I], soc_matrices[I2] * [u[i], [w[m,i] for m=1:I1]..., z[I2,i]] in SecondOrderCone()
    end)

    piecewise_val(m, i) = [
        [ - αg[k] * x[m] * u[i] + (αg[k] - v) * w[m,i] - βg[k] * u[i] for k in 1:Kg]...
        [ - (v + αb[k]) * x[m] * u[i] + αb[k] * w[m,i] + βb[k] * u[i] for k in 1:Kb]...
    ]

    # Flatten piecewise values into a single long vector
    obj_piecewise(i) = vcat((piecewise_val(m, i) for m in 1:num_item)...)
    exp_vals = [obj_piecewise(i)' * y_scenarios[i, :] - t*u[i] for i=1:I]

    piecewise_var(m, i) = [
        [ - αg[k] * x[m] * u[i] + (αg[k] - v) * z[m,i] - βg[k] * u[i] for k in 1:Kg]...
        [ - (v + αb[k]) * x[m] * u[i] + αb[k] * z[m,i] + βb[k] * u[i] for k in 1:Kb]...
    ]
    var_piecewise(i) = vcat((piecewise_var(m, i) for m in 1:num_item)...)
    var_vals = [var_piecewise(i)' * y_scenarios[i, :] - t*u[i] for i=1:I]

    obj_val = sum(exp_vals)

    @objective(model, Max, obj_val)
    optimize!(model)

    return model, value.(exp_vals), value.(var_vals), value.(u), value.(w), value.(z)
end