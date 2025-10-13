using JuMP, Gurobi, Distributions, Polyhedra, CairoMakie, ColorSchemes, Compose, LaTeXStrings, Colors, Statistics
set_theme!(fonts = (; regular = "Times New Roman"))
 
# include("network_info_tweak.jl")
include("network_info_origin.jl")
include("primal.jl")
include("dual.jl")

# data moments
μ = Dict((2,4)=>12., (1,3)=>10.)
σ = Dict((2,4)=>8/sqrt(3), (1,3)=>2/sqrt(3)) 
ξl = Dict((2,4)=>4., (1,3)=>8.)
ξu = Dict((2,4)=>20., (1,3)=>12.)

y_scenarios = [
    1 0 1 0 1; # 1 -> 2 -> 3 -> 4
    1 0 0 1 0; # 1 -> 2 -> 4
    0 1 0 0 1  # 1 -> 3 -> 4
]
I = size(y_scenarios,1)

# Solve the dual problem
x_vals, t_val, obj = solve_interdiction(μ, σ, ξl, ξu, y_scenarios; ϵ=0.0)

# Solve the primal problem
model_primal, obj_vals, u_vals, w_vals, z_vals = solve_primal(x_vals, t_val, μ, σ, ξl, ξu)

prob_threshold = 1e-3
idxs = filter(idx -> u_vals[idx] >= prob_threshold, 0:I)

if x_vals[(1,3)] > 0.9
    interdiction = (1,3)
else
    interdiction = (2,4)
end
println("The evador interdict $(interdiction)")
println("Objective:", obj)

labels = ["A", "B", "C"]

for i=1:I
    println("Path $(labels[i]): ")
    println("\tExpected cost: ", value(obj_vals[i])/u_vals[i])
    println("\tProbability: ", u_vals[i])
end

function build_classes(class=1)
    model_classes = Model()
    @variable(model_classes, ξ[E_inter])

    obj_i = []
    for e in E
        if e in E_inter
            push!(obj_i, -(ξ[e] + inter_cost[e] * x_vals[e]))
        else
            push!(obj_i, -base_cost[e])
        end
    end
    obj_val = vcat(obj_i...)# '*y_scenarios[i, :]
    
    @constraints(model_classes, begin
        ξ[(1,3)] <= ξu[(1,3)]
        ξ[(2,4)] <= ξu[(2,4)]
        ξ[(1,3)] >= ξl[(1,3)]
        ξ[(2,4)] >= ξl[(2,4)]
    end)
    for i in idxs
        if i != class
            @constraint(model_classes, obj_val' * y_scenarios[class, :] >= obj_val' * y_scenarios[i, :])
        end
    end
    return hrep(model_classes)
end

f = Figure(size=(450, 300))

ga = f[1,1] = GridLayout()
gb = f[1,2] = GridLayout()

colors_p = [:blue, :red, :olive] 
c_olive = RGB(204/255, 204/255, 158/255)
c_red = RGB(241/255, 158/255, 156/255)
c_blue = RGB(153/255, 153/255, 248/255)

colors_c = [c_blue, c_red, c_olive]

ax = Axis(ga[1,1], 
          xlabel="Basic cost of arc (1,3)",
          ylabel="Basic cost of arc (2,4)",
          limits=(ξl[(1,3)], ξu[(1,3)], ξl[(2,4)], ξu[(2,4)]),
          # title="(a) Support Set",
          yticks = [4, 8, 12, 16, 20],
          xlabelsize = 15,
          ylabelsize = 15,
          xticklabelsize = 12,
          yticklabelsize = 12)

# Panel for u_vals bar plot
ax2 = Axis(gb[1,1],
    # title = "(b) Probabilities",
    xlabel = "Path",
    ylabel = "Probability",
    xticks = (collect(1:I), ["A", "B", "C"]),
    yticks = [0, 0.2, 0.4, 0.6, 0.8, 1.0],
    # titlesize = 18,
    xlabelsize = 15,
    ylabelsize = 15,
    xticklabelsize = 12,
    yticklabelsize = 12,
    xgridvisible = false
)
ylims!(ax2, (0.0, 1.0))

partition_exist = Dict()
for i in idxs
    local h_class = build_classes(i)
    local P = polyhedron(h_class)
    local m_class = Polyhedra.Mesh(P)
    try
        # draw filled polygon with only its outer edges
        mesh!(ax, m_class; color=colors_c[i])
        c = center_of_mass(P)
        
        text!(ax, Point(c[1], c[2]), text = labels[i], align = (:center, :center))

        partition_exist[i] = true
    catch e
        @warn "Skipping mesh for region $i due to error: $e"
        partition_exist[i] = false
    end
end


for i in idxs
    if partition_exist[i] && u_vals[i] > 1e-3
        # Compute marker position
        x_i = w_vals[E_inter[1], i] / u_vals[i]
        y_i = w_vals[E_inter[2], i] / u_vals[i]
        # Plot the scatter marker
        
        scatter!(ax, x_i, y_i;
            color=colors_p[i],
            marker=:star5, markersize=15,
            strokecolor=:black, strokewidth=1)
    end
end

for i=1:I
    barplot!(ax2, i, value(u_vals[i]), color=:white, width=0.7, strokecolor=colors_p[i], strokewidth=1.2)
    barplot!(ax2, i, value(u_vals[i]), color=colors_p[i], alpha=0.4, width=0.7)
end

# fig_path = normpath(joinpath(@__DIR__, "..", "figures", "Interdiction_tweak.pdf"))
fig_path = normpath(joinpath(@__DIR__, "..", "figures", "Interdiction_origin.pdf"))
mkpath(dirname(fig_path))
save(fig_path, f)