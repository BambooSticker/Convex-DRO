# Formulate the network structure
N = [1, 2, 3, 4]
E = [(1,2), (1,3), (2,3), (2,4), (3,4)]
E_inter = [(1,3), (2,4)]
I1 = length(E_inter)

# Map each node to the list of incoming edges
E_out = Dict(i => [e for e in E if e[1] == i] for i in N)
E_in = Dict(i => [e for e in E if e[2] == i] for i in N)

# !! change (2,4) and (1,3)
base_cost = Dict((1,2)=>0., (2,3)=>11., (3,4)=>0.)

inter_cost = Dict((2,4)=>8, (1,3)=>1)
base_cost[(1,5)] = 1
s = 1
t = 4