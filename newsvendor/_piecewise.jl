using JuMP, Gurobi, Statistics, Random, Distributions
using CairoMakie

num_item = 2
I1 = num_item
I2 = num_item

ϵ = 0.5
x = [14.649, 14.579]
t = -290.102132905138

# Parameters
c = 5.0    # wholesale cost
v = 10.0   # retail price

αg = [2.5, 2, 1.5]
βg = [0, 1, 3]
Kg = size(αg, 1)
function g_fun(x)
    if x <= 2
        return αg[1]*x + βg[1]   
    elseif 2 < x <= 4
        return αg[2]*x + βg[2] 
    else
        return αg[3]*x + βg[3]  
    end
end

αb = [0.5, 1, 1.5]
βb = [0, -1, -3]
Kb = size(αb, 1)
function b_fun(x)
    if x <= 2
        return αb[1]*x + βb[1]   
    elseif 2 < x <= 4
        return αb[2]*x + βb[2] 
    else
        return αb[3]*x + βb[3]  
    end
end

# f = Figure()
# ax = Axis(f[1,1])
# excess = 0:6
# lines!(ax, excess, g_fun.(excess))
# lines!(ax, excess, b_fun.(excess))

piecewise_val(m, i) = [
    [ - αg[k] * x[m] * u[i] + (αg[k] - v) * w[m,i] - βg[k] * u[i] for k in 1:Kg]...
    [ - (v + αb[k]) * x[m] * u[i] + αb[k] * w[m,i] + βb[k] * u[i] for k in 1:Kb]...
]


# ------------------------ draw piecewise ------------------------------
function plot_piecewise(ax, αg, βg, αb, βb)
    Kg = length(αg)
    Kb = length(αb)
    ξ_list = 5:0.1:25

    x1 = x[1]

    piecewise_function(ξ) = maximum([
        [ - αg[k] * x1 + (αg[k] - v) * ξ - βg[k] for k in 1:Kg]...
        [ - (v + αb[k]) * x1 + αb[k] * ξ + βb[k] for k in 1:Kb]...
    ])

    pieces_function(ξ) = [
        [ - αg[k] * x1 + (αg[k] - v) * ξ - βg[k] for k in 1:Kg]...
        [ - (v + αb[k]) * x1 + αb[k] * ξ + βb[k] for k in 1:Kb]...
    ]

    p_matrix = hcat([pieces_function.(ξ_list)[i] for i=1:length(ξ_list)]...)

    ylims!(ax, (-180, -50))
    
    # lines!(ax, ξ_list, piecewise_function.(ξ_list))
    for m in 1:size(p_matrix,1)
        lines!(ax, ξ_list, p_matrix[m,:], alpha=0.5, label="Line $m")
    end
    lines!(ax, ξ_list, piecewise_function.(ξ_list), color=:black, label="Objective")

    return ax
end

f = Figure(size=(800, 400))
ax_two = Axis(f[1,1], aspect=1, title="Constant salvage and goodwill", 
    xlabel="Order quantity",
    ylabel="Cost")
ax_six = Axis(f[1,2], aspect=1, title="Piecewise salvage and goodwill",
    xlabel="Order quantity",
    ylabel="Cost")

ax_two = plot_piecewise(ax_two, [2.5], [0], [1.0], [0])
ax_six = plot_piecewise(ax_six, αg, βg, αb, βb)

axislegend(ax_two)
axislegend(ax_six)

save("piecewise_objective.pdf", f)

display(f)
# ------------------------ draw piecewise ------------------------------
