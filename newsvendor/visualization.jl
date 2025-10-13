using Colors, Plots, LaTeXStrings, ColorSchemes, JuMP, Gurobi, Statistics, Random, Distributions, StatsBase, Polyhedra, DataFrames, CSV

default(fontfamily = "Times New Roman", legendfontsize=8)

include("primal.jl")
include("master.jl")
include("sub.jl")

num_item = 2
I1 = num_item
I2 = num_item + 1

ϵ = 5
filename = "newsvendor_0$(ϵ).pdf"
ϵ = round(0.1*ϵ, digits=2)
prob_threshold = 1e-4

# Parameters
c = 5.0    # wholesale cost
v = 10.0   # retail price

αg = [2.5, 2, 1.5]
βg = [0.0, 1.0, 3.0]

αb = [0.5, 1.0, 1.5]
βb = [0.0, -1.0, -3.0]

Kg = size(αg, 1)
Kb = size(αb, 1)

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

data_matrix = hcat(data...)
cov_matrix = cov(data_matrix)

μ = [mean(data[i]) for i=1:I1]
σ = [std(data[i]) for i=1:I1]
ξl = [minimum(data[i]) for i=1:I1]
ξu = [maximum(data[i]) for i=1:I1]

# Column-and-constraint-generation algorithm
y_scenarios = zeros(Int, 6^num_item, 6*num_item)
for k in 0:(6^num_item - 1)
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

idxs = filter(idx -> u_vals[idx] >= prob_threshold, 0:size(y_scenarios)[1])

# y_labels = vcat([[["y^g_{$(i), $(p)}" for p in 1:3]..., ["y^b_{$(i), $(p)}" for p in 1:3]...] for i=1:2]...)
y_labels = vcat([[["g^{$(p)}" for p in 1:3]..., ["b^{$(p)}" for p in 1:3]...] for i=1:2]...)

# ----------------------------------------------------------------

# Total number of y-solutions
I = size(y_scenarios, 1)

function build_h_below_t()
    """
    Function for getting the polyhedron associated with f(x,ξ)<t
    """
    model_below_t = Model()
    @variable(model_below_t, ξ[1:2])

    val_1 = vcat((
        [
            [ - αg[k] * x_vals[m] - βg[k] for k in 1:Kg]...
            [ - (v + αb[k]) * x_vals[m] + βb[k] for k in 1:Kb]...
        ] for m=1:I1)...)
        
    val_2 = vcat((
        [
            [ (αg[k] - v) * ξ[m] for k in 1:Kg]...
            [ αb[k] * ξ[m] for k in 1:Kb]...
        ] for m=1:I1)...)

    @constraints(model_below_t, begin
        ξ .<= ξu
        ξ .>= ξl
        [i in idxs[idxs .!= 0]], (val_1 + val_2)' * y_scenarios[i, :] <= t_val
    end)

    return hrep(model_below_t)
end

# ---------------------------------------------
function build_classes(class=1)
    """
    Function for getting the polyhedron associated with each y-solution
    """
    model_classes = Model()
    @variable(model_classes, ξ[1:2])

    val_1 = vcat((
        [
            [ - αg[k] * x_vals[m] - βg[k] for k in 1:Kg]...
            [ - (v + αb[k]) * x_vals[m] + βb[k] for k in 1:Kb]...
        ] for m=1:I1)...)
        
    val_2 = vcat((
        [
            [ (αg[k] - v) * ξ[m] for k in 1:Kg]...
            [ αb[k] * ξ[m] for k in 1:Kb]...
        ] for m=1:I1)...)

    
    @constraints(model_classes, begin
        ξ .<= ξu
        ξ .>= ξl
        (val_1 + val_2)' * y_scenarios[class, :] >= t_val
    end)
    for i=idxs
        if i != class && i != 0
            @constraint(model_classes, (val_1 + val_2)' * y_scenarios[class, :] >= (val_1 + val_2)' * y_scenarios[i, :])
        end
    end
    return hrep(model_classes)
end

# ---------------------------------- Plotting ---------------------------------- 
## define indices and colors 
cs = reverse(ColorSchemes.davos100)
colors = [cs[Int(floor(100*round.(u_vals[i], digits=2)))+1] for i=0:I]

# Layout: two plots plus a narrow colorbar column
l = @layout [grid(1,2, widths = [0.45, 0.55])]

p1 = plot(
    xlabel = "Demand of item 1",
    ylabel = "Demand of item 2",
    xlim     = (ξl[1], ξu[1]),
    ylim     = (ξl[2], ξu[2]),
    framestyle      = :box,
    tick_direction  = :out,
    legend = :topright,
    tickfontsize = 10
)

labels = Dict()
for i in idxs
    global labels
    if i != 0
        label_joined = join([y_labels[j] for j in 1:12 if y_scenarios[i,j] == 1], ", ")
        # label_tex = L"\mathbf{y}^{%$(i)} = (%$(label_joined))"
        label_tex = L"\mathbf{y}_{%$(label_joined)}"
        # label_tex = L"\mathbf{y}^{%$(i)}"
        labels[i] = label_tex
    end
end

for i in idxs
    
    h_class = i == 0 ? build_h_below_t() : build_classes(i)
    P = polyhedron(h_class)
    try
        plot!(p1, P, color=:white, strokewidth=2, strokecolor=:black, label="")
        plot!(p1, P, color=colors[i+1], label="")
        
        
        # Calculate the chebyshev center for each polyhedron
        # c = hchebyshevcenter(P, Gurobi.Optimizer)[1]
        c = center_of_mass(P)
        if i == 0
            annotate!(p1, c[1], c[2], text(L"f_\mathbf{x}(\mathbb{\xi}) \leq 0", 10; valign=:center))
        else
            global labels
            annotate!(p1, c[1], c[2], text(labels[i], 10; valign=:center))
        end

    catch e
        # If the polyhedron is empty, skip drawing it
        @warn "Skipping mesh for region $i due to error: $e"
    end
end

# Then: draw the expected means as scatter points
for i in idxs
    ratio_pt = [w_vals[m,i] for m in 1:length(x_vals)] ./ u_vals[i]
    u = round(u_vals[i], digits=2)
    if u_vals[i] >= prob_threshold
        scatter!(p1, [ratio_pt[1]], [ratio_pt[2]], color=:white, 
                 marker=:star5, markersize=6, strokecolor=:black, 
                 strokewidth=5, label="")
        scatter!(p1, [ratio_pt[1]], [ratio_pt[2]], color=colors[i+1],
                 marker=:star5, markersize=6, strokecolor=:black, 
                 strokewidth=5, label="")
    end
end

labels_bar = [i != 0 ? labels[i] : L"$\mathbf{y}_{0}$" for i in idxs]
# Subplot 2: barplot
p2 = bar(
    1:size(idxs)[1], [u_vals[i] for i in idxs],
    fill_z = [u_vals[i] for i in idxs],
    fillcolor = cgrad(cs),
    clims = (0.0, 1.0),
    size=(400, 300),
    xticks   = (1:size(idxs)[1], labels_bar),
    xlabel   = "y-solution index",
    ylabel   = "Probability",          
    ylim     = (0, 1),
    tick_direction = :out,
    tickfontsize = 10,
    label = "",
    framestyle      = :semi,
    xgrid = false,
    legend        = :topright
)

hline!(p2, [ϵ], linestyle=:dot, color=:black, label=L"ϵ=%$(ϵ)", fontsize=12)

combined = plot(
    p1, p2;
    layout = l,
    size   = (800, 350),                  
    margin = 5Plots.mm
)

obj_primal = objective_value(model_recourse)/(1-ϵ) + sum(c*x_vals[m] for m=1:I1) + t_val
println("")
println("x=$(round.(x_vals, digits=3))")
println("t = ", value(t_val))
println("Dual objective:", objective_value(model_dual))
println("Primal objective:", obj_primal)
println("Recourse value:", objective_value(model_recourse))
println("Full model runtime:", solve_time(model_dual))

for i=1:I
    global num_y
    if u_vals[i] >= prob_threshold
        u = u_vals[i]
        println()
        println("u[$(i)] = $(u)")
        println("Expectation = $(exp_vals[i]/u)")
        println("Variance = $(var_vals[i]/u)") 
    end
end

# Save the plot
fig_path = normpath(joinpath(@__DIR__, "..", "figures", filename))
mkpath(dirname(fig_path))
savefig(combined, fig_path)

# Save generated demand data to CSV
df_data = DataFrame([data[i] for i in 1:I1], Symbol.("Item", 1:I1))
csv_path = joinpath(@__DIR__, "demand_data.csv")
CSV.write(csv_path, df_data)
println("Demand data saved to ", csv_path)