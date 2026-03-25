import numpy as np
import numpy.matlib 
import math
import matplotlib.pyplot as plt
import csv
from matplotlib import cm

from Examples_Util import * ## WE ARE LOADING THE NUMERICAL METHODS FROM HERE


## THE CODE IS IS SIMILAR TO PREVIOUS WEEK, SINCE WE ARE SIMPLY USING PREVIOUS WEEK CODE TO SIMULATE 
## DYNAMICAL SYSTEMS. IF THINGS APPEAR UNCLEAR, PLEASE SEE PREVIOUS WEEK LAB. NOTICE THAT WE ARE LOADING 
## THE NUMERICAL METHODS FROM THE FILE Examples_Util

N=1000 ## Number of individuals

def f(x,t):     
    
    beta=0.33
    gamma=0.03
    
    z=np.zeros([np.shape(x)[0]])
    
    z[0]=-beta/N*x[0]*x[1]
    z[1]=beta/N*x[0]*x[1]-gamma*x[1]
    z[2]=gamma*x[1]
    
    return z


NM=Numerical_methods(f)           ## Object definition


dt=0.01                           ## Value of dt
N_iter=int(500/dt)                ## Number of iteration. 

X_RK2=np.zeros([2,N_iter])

x_start=[10**3,1,0]               ## Initial conditions
t_start=0.

NM.Initialise(x_start,t_start)     ## Setting the initial conditions in the object
X_RK2,Ts=NM.RungeKutta2(dt,N_iter) 


plt.rcParams.update({'font.size': 14})
fig, ax = plt.subplots( 1,2, figsize=[11,4])

plt.style.use('default')


ax[0].plot(Ts,X_RK2[0,:], label='Susceptible S(t)', color='black')
ax[0].plot(Ts,X_RK2[1,:], label='Infected I(t)', color='red')
ax[0].plot(Ts,X_RK2[2,:], label='Recovered R(t)', color='green')
ax[0].legend()

ax[0].set_xlabel('Days')
ax[0].set_ylabel('Number of individuals')


## MAKING THE PHASE PLOT BY CHANGING I.C. AND SOLVING WITH THE NUMERICAL METHOD

for n in range(5):
    
    x_start=[10**3/(n+1),(n+1)*10,0]  
    NM.Initialise(x_start,t_start)    
    X_RK2,Ts=NM.RungeKutta2(dt,N_iter) 
    ax[1].plot(X_RK2[0,:],X_RK2[1,:],color='black')
    ax[1].plot(X_RK2[0,0],X_RK2[1,0],'o',color='black')

ax[1].set_xlabel('S(t)')
ax[1].set_ylabel('I(t)')
fig.tight_layout()

