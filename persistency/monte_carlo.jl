function mc_simulation(μ, Σ, y_scenarios; N::Int = 1000)
    # μ :: AbstractVector{<:Real}
    # Σ :: AbstractMatrix{<:Real}  (covariance)
    # y_scenarios :: AbstractMatrix{<:Real}  (I × d)

    dist = MvNormal(μ, Symmetric(Σ))
    X = rand(dist, N)'

    I = size(y_scenarios, 1)
    persistency = zeros(Int, I)                 # counts per scenario
    obj_values  = Vector{Float64}(undef, N)     # preallocate typed vector

    @inbounds for n in 1:N
        x_n = @view X[n, :]
        scores = y_scenarios * Vector(x_n)
        sol_idx = argmax(scores)
        obj_values[n] = scores[sol_idx]
        persistency[sol_idx] += 1
    end

    persistency_ratio = persistency ./ N
    expected_duration = mean(obj_values)

    return round.(persistency_ratio, digits=3), round(expected_duration, digits=3)
end
