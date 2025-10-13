function solve_interdiction(μ, σ, ξl, ξu, y_scenarios; ϵ=0.0)

    I1 = 2
    I = size(y_scenarios, 1)

    model = Model(Gurobi.Optimizer)
    set_silent(model)

    @variables(model, begin
        x[E_inter], Bin
        t
        α
        β[E_inter]
        γ[E_inter] >= 0
        δ[n=1:3, E_inter, i=0:I]
        θu[E_inter, i=0:I] >= 0
        θl[E_inter, i=0:I] <= 0
    end)

    @constraint(model, sum(x[e] for e in E_inter) <= 1)

    # SOC matrices
    soc_matrices = Dict{Tuple{Int,Int}, Matrix{Float64}}()
    for e in E_inter
        c_soc = [0.5, 0.0, 0.5]
        A_soc = [-0.5  0.0  0.5;
                 -μ[e] 1.0  0.0]
        soc_matrices[e] = [c_soc'; A_soc]
    end

    val_1 = vcat(
        [
            (e in E_inter) ? -inter_cost[e] * x[e] : -base_cost[e] for e in E
        ])

    val_2 = Dict{Tuple{Int,Int}, Vector{Float64}}()
    for e_i in E_inter
        val_2[e_i] = vcat(
            [
                (e == e_i) ? -1 : 0 for e in E
            ])
    end
    
    @constraints(model, begin
        α - sum(ξl[e]*θl[e,0] for e in E_inter) - sum(ξu[e]*θu[e,0] for e in E_inter) - sum(soc_matrices[e][:, 1]'δ[:,e,0] for e in E_inter) >= t # u[0]
        [i=1:I], α - sum(ξl[e]*θl[e,i] for e in E_inter) - sum(ξu[e]*θu[e,i] for e in E_inter) - sum(soc_matrices[e][:, 1]'δ[:,e,i] for e in E_inter) >= val_1'y_scenarios[i,:] # u[i]

        [e in E_inter], β[e] + θl[e,0] + θu[e,0] - soc_matrices[e][:,2]'δ[:,e,0] == 0 # w[0]
        [e in E_inter, i=1:I], β[e] + θl[e,i] + θu[e,i] - soc_matrices[e][:,2]'δ[:,e,i] == val_2[e]'y_scenarios[i,:] # w[i]

        [e in E_inter, i=0:I], γ[e] - soc_matrices[e][:,3]'δ[:,e,i] >= 0 # z[i]

        [e in E_inter, i=0:I], δ[:,e,i] in SecondOrderCone()
    end)
        
    @objective(model, Min, (α + sum(μ[e]*β[e] for e in E_inter) + sum(σ[e]*γ[e] for e in E_inter) - ϵ*t)/(1-ϵ))

    optimize!(model)

    return value.(x), value(t), objective_value(model)
end
