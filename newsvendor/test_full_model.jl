using JuMP, Gurobi, Statistics, Random, Distributions
include("master.jl")
include("primal.jl")

prob_threshold = 1e-4

num_item = 2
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

# Generate all combinatorial y scenarios without Iterators
num_scenarios = 6^num_item
y_scenarios = zeros(Int, num_scenarios, 6*num_item)
for k in 0:(num_scenarios - 1)
    i = k + 1
    for m in 1:num_item
        # Compute the base-6 digit for item m (0 through 5)
        d = div(k, 6^(m-1)) % 6
        # Set the corresponding column in the m-th group of size 6
        y_scenarios[i, (m-1)*6 + d + 1] = 1
    end
end

# Number of scenarios
I = size(y_scenarios, 1)

# Compute decision (x, t) via dual model
model_dual, x_vals, t_val, α_val, β_vals, γ_val = run_newsvendor_master(data, y_scenarios, c, v, αg, βg, αb, βb, ϵ)


# Run the primal for conditional measures
model_recourse, exp_vals, var_vals, u_vals, w_vals, z_vals = run_newsvendor_primal(x_vals, t_val, c, v, αg, βg, αb, βb; data, y_scenarios)

obj_primal = objective_value(model_recourse)/(1-ϵ) + sum(c*x_vals[m] for m=1:I1) + t_val

println("x=$(round.(x_vals, digits=3))")
println("t = ", value(t_val))
println("Objective:", objective_value(model_dual))
println("Primal objective:", obj_primal)
println("Recourse objective:", objective_value(model_recourse))
println("Full model runtime:", solve_time(model_dual))

num_y = 0
for i=1:I
    global num_y
    if u_vals[i] >= prob_threshold
        num_y += 1
        u = u_vals[i]
        println("u[$(i)] = $(u)")
        println("Expectation = $(exp_vals[i]/u)")
        println("Variance = $(var_vals[i]/u)")
        println()
    end
end

print("# non-trivial y-solutions: ", num_y)