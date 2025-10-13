using JuMP, Gurobi, Statistics, Random, Distributions

include("master.jl")
include("sub.jl")
include("primal.jl")

num_item = 4
I1 = num_item
I2 = num_item + 1

# Parameters
c = 5.0    # wholesale cost
v = 10.0   # retail price

αg = [2.5, 2, 1.5]
βg = [0.0, 1.0, 3.0]

αb = [0.5, 1.0, 1.5]
βb = [0.0, -1.0, -3.0]

Kg = size(αg, 1)
Kb = size(αb, 1)

ϵ = 0.5

# Data generation
Random.seed!(20)
function random_sample(I1, N)
    data = []
    for i=1:I1
        ψ = Distributions.Uniform(12, 15)
        w = Distributions.Normal(3.0 * i, 1.0 * i)
        push!(data, rand(ψ, N) + rand(w, N))
    end
    return data
end
data = random_sample(I1, 500)

μ = [mean(data[i]) for i=1:I1]
σ = [std(data[i]) for i=1:I1]
ξl = [minimum(data[i]) for i=1:I1]
ξu = [maximum(data[i]) for i=1:I1]

# Column-and-constraint-generation algorithm
# Start with one initial scenario: y = [1,0] for each item
y_scenarios = reduce(hcat, [[1 0 0 0 0 0] for i=1:I1])
max_iter = 100
tol = 1e-8

cpu_time_mp = 0
cpu_time_sp = 0
for iter in 1:max_iter
    println("")
    println("-------------- Iteration $iter ---------------")
    # ensure variables refer to globals, not soft-scope locals
    global cpu_time_mp, cpu_time_sp

    println("Solving master with $(size(y_scenarios,1)) scenarios")
    global model_dual, x_vals, t_val, α_val, β_vals, γ_vals = run_newsvendor_master(
        data, y_scenarios, c, v, αg, βg, αb, βb, ϵ
    )
    println(" -> x=$(round.(x_vals, digits=3))")
    cpu_time_mp += solve_time(model_dual)

    # Solve subproblem
    global model_sub, y_var, w_vals, z_vals = run_newsvendor_sub(x_vals, β_vals, γ_vals, αg, βg, αb, βb; data)
    cpu_time_sp += solve_time(model_sub)

    y_vals = value.(y_var)
    obj_sub = objective_value(model_sub)
    println("Subproblem objective = $obj_sub, master α = $α_val")

    if obj_sub <= α_val + tol
        println("Converged: subproblem objective <= α + tol")
        break
    end

    # Add the new y-scenario to the master
    new_row = reshape(y_vals', 1, length(y_vals))
    global y_scenarios = vcat(y_scenarios, new_row)
end

model_primal, u_vals, w_vals, z_vals = run_newsvendor_primal(x_vals, t_val, c, v, αg, βg, αb, βb; data, y_scenarios)

println("")
# Report final solution
println("Final x = ", round.(x_vals, digits=3))
println("Final α = ", α_val)
println("Final t = ", t_val)
println("Objective = $(objective_value(model_dual))")
println("MP CPU runtime = $cpu_time_mp")
println("SP CPU runtime = $cpu_time_sp")
println("Total CPU runtime = $(cpu_time_mp+cpu_time_sp)")
println("Total possible y = $(6^num_item)")

for i=0:size(y_scenarios,1)
    if u_vals[i] >= 1e-3
        println("u[$(i)] = $(u_vals[i])")
    end
end