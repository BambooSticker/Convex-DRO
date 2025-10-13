 using JuMP, Gurobi, Distributions
include("network_info.jl")

function solve_primal(y_scenarios, E, μ, σ, σI2, f_vecs, ξl, ξu)

    I1 = length(E)
    I2 = I1 + length(f_vecs)

    # SOC matrices
    soc_matrices = Vector{Matrix{Float64}}(undef, I2)
    for e in 1:I1
        c_soc = [0.5, 0.0, 0.5]
        A_soc = [-0.5  0.0  0.5;
                -μ[e] 1.0  0.0]
        soc_matrices[e] = [c_soc'; A_soc]
    end

    # c_soc = [0.5  [0.0 for i=1:I1]... 0.5]
    # A_soc = [-0.5 [0.0 for i=1:I1]... 0.5;
    #         -sum(μ[e] for e in E) [1.0 for i=1:I1]...  0.0]
    # soc_matrices[I2] = vcat(c_soc, A_soc)
    
    I = size(y_scenarios, 1)

    model = Model(Gurobi.Optimizer)
    set_silent(model)

    @variables(model, begin
        u[i=1:I] >= 0
        w[e=1:I1, i=1:I]
        z[e=1:I1, i=1:I] >= 0
        z_c[j=1:(I2-I1), i=1:I] >= 0 # for partial cross-moment
    end)

    @constraints(model, begin
        sum(u[i] for i=1:I) == 1
        [e=1:I1], sum(w[e,i] for i=1:I) == μ[e]
        [e=1:I1], sum(z[e,i] for i=1:I) <= σ[e]^2
        [j=1:(I2-I1)], sum(z_c[j,i] for i=1:I) <= σI2[j]

        # ---------- Support (-∞, +∞) ----------
        [e=1:I1, i=1:I], w[e,i] >= ξl[e]*u[i]
        [e=1:I1, i=1:I], w[e,i] <= ξu[e]*u[i] 
        # -------------------------------------- 

        [e=1:I1, i=1:I], soc_matrices[e] * [u[i], w[e,i], z[e,i]] in SecondOrderCone()
        [j=1:(I2-I1), i=1:I], [(z_c[j,i]+u[i])/2; [f_vecs[j]'*(w[:,i]-u[i].*μ), (z_c[j,i]-u[i])/2]] in SecondOrderCone()
    end)

    obj_val = sum([[w[e,i] for e=1:I1]'*y_scenarios[i, :] for i = 1:I])

    @objective(model, Max, obj_val)

    optimize!(model)

    duration = round(value(obj_val), digits=3)
    pers = round.(value.(u), digits=3)

    return model, duration, pers, value.(w), value.(z)

end 
