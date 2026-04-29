import numpy as np
import matplotlib.pyplot as plt
from ecolab3.environment import Environment
from ecolab3.agents import Rabbit, Fox
from ecolab3 import run_ecolab, draw_animation, get_agent_counts


#create default environment
env = Environment(shape=[60,60],startgrass=1,maxgrass=3,growrate=10)
    
#create agents (rabbits and foxes)
Nrabbits = 100
Nfoxes = 30
agents = []
for i in range(Nrabbits):
    r = Rabbit(position=env.get_random_location(),speed=1)
    agents.append(r)
for i in range(Nfoxes):
    f = Fox(position=env.get_random_location(),speed=3)
    agents.append(f)


record = run_ecolab(env,agents,Niterations=1000)

curr_largest_fox = 0
for i in counts[:,0]:
    if i > curr_largest_fox:
        curr_largest_fox = i
    else:
        continue

curr_largest_rabbit = 0
for i in counts[:,1]:
    if i > curr_largest_rabbit:
        curr_largest_rabbit = i

median_foxes = np.mean(counts[:,0])
median_rabbits = np.mean(counts[:,1])

print(curr_largest_fox)
print(curr_largest_rabbit)
print(median_foxes)
print(median_rabbits)


counts = get_agent_counts(record)
plt.figure(figsize=[10,6])
plt.plot(counts[:,0],label='foxes')
plt.plot(counts[:,1],label='rabbits')
plt.plot(counts[:,2]/20,'k-',label='grass') #/20 to plot on same scale
plt.legend()
plt.grid()
plt.xlabel('Iteration')
plt.ylabel('Count');