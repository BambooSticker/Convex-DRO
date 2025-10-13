# Formulate the network structure
N = [1, 2, 3, 4]
E = [(1,1,3), (3,1,4), (1,1,2), (2,1,4), (2,2,4), (2,3,4), (2,4,4), (2,5,4)]
I1 = length(E)

# Map each node to the list of incoming edges
E_out = Dict(i => [e for e in E if e[begin] == i] for i in N)
E_in = Dict(i => [e for e in E if e[end] == i] for i in N)

s = 1
t = 4

y_scenarios = [
        0 0 1 1 0 0 0 0; # 1 -> 2 -> 4: (1)
        0 0 1 0 1 0 0 0; # 1 -> 2 -> 4: (2)
        0 0 1 0 0 1 0 0; # 1 -> 2 -> 4: (3)
        0 0 1 0 0 0 1 0; # 1 -> 2 -> 4: (4)
        0 0 1 0 0 0 0 1; # 1 -> 2 -> 4: (5)
        1 1 0 0 0 0 0 0  # 1 -> 3 -> 4
    ]