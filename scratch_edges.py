import numpy as np
from msd.ms import tanner_graph

H = np.array([[1,1,0,0,0],
              [1,0,1,0,0],
              [1,0,0,1,0]], dtype=np.uint8)
g = tanner_graph(H)

# your loop: for every bit v, print v and its edge numbers,
# using only g.n, g.var_ptr and g.var_edges
print(g.n)
print(g.var_edges)
print(g.var_ptr)

# to get bit 0's edges
n = 0
for i in g.var_edges[g.var_ptr[n]:g.var_ptr[n+1]]:
    print(i)