function solve_primal(x, t_val::Float64, μ, σ, ξl, ξu)

    I1 = 2
    # SOC matrices
    soc_matrices = Vector{Matrix{Float64}}(undef, I1)
    for (m,e) in enumerate(E_inter)
        c_soc = [0.5, 0.0, 0.5]
        A_soc = [-0.5  0.0  0.5;
                -μ[e] 1.0  0.0]
        soc_matrices[m] = [c_soc'; A_soc]
    end

    y_scenarios = [
        1 0 1 0 1; # 1 -> 2 -> 3 -> 4
        1 0 0 1 0; # 1 -> 2 -> 4
        0 1 0 0 1  # 1 -> 3 -> 4
    ]
    I = size(y_scenarios, 1)

    model = Model(Gurobi.Optimizer)
    set_silent(model)

    @variables(model, begin
        u[i=0:I] >= 0
        w[E_inter, i=0:I]
        z[E_inter, i=0:I] >= 0
    end)

    @constraint(model, sum(u[i] for i=0:I) == 1)

    for (m, e) in enumerate(E_inter)
        @constraints(model, begin
            sum(w[e,i] for i=0:I) == μ[e]
            sum(z[e,i] for i=0:I) <= σ[e]
            [i=0:I], w[e,i] >= ξl[e]*u[i]
            [i=0:I], w[e,i] <= ξu[e]*u[i]
            [i=0:I], soc_matrices[m] * [u[i], w[e,i], z[e,i]] in SecondOrderCone()
        end)
    end

    obj_vals = []
    for i = 1:I
        # global obj_val
        obj_i = []
        for e in E
            if e in E_inter
                push!(obj_i, (w[e,i] + inter_cost[e] * x[e] * u[i]))
            else
                push!(obj_i, base_cost[e] * u[i])
            end
        end
        push!(obj_vals, vcat(obj_i...)'*y_scenarios[i, :])
    end
    
    @objective(model, Max, -sum(obj_vals) + t_val * u[0])

    optimize!(model)
    solution_summary(model)

    return model, obj_vals, value.(u), value.(w), value.(z)

end
