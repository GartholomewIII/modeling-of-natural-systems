import numpy as np
import numpy.matlib 
import math
import matplotlib.pyplot as plt
import csv
from matplotlib import cm

class Numerical_methods:
    
    def __init__(self,f_Lotka):  
        
        self.f=f_Lotka
        self.x=[]
        self.t=[]
        self.N_dim=[]
        
        
    def Initialise(self,x_start,t_start):
        
        
        self.N_dim=np.shape(x_start)[0]
        self.x=x_start
        self.t=t_start
        
        
    def Euler(self,dt,N_iter):
        
        X=np.zeros([self.N_dim,N_iter])
        T=np.zeros([N_iter])
        
        X[:,0]=np.copy(self.x)               ## The main differenece in comparison to the class in the previous lab is in the definition 
                                             ## and utilisation of variables x and X, which are multidimensional.  
        
        T[0]=np.copy(self.t)
        
        for n in range(1,N_iter):
        
            self.x=self.x+dt*self.f(self.x,self.t)
            X[:,n]=np.copy(self.x)
            
            self.t=self.t+dt
            T[n]=np.copy(self.t)
            
        return X, T
    
    def MidPoint(self,dt,N_iter):
        
        X=np.zeros([self.N_dim,N_iter])
        T=np.zeros([N_iter])
        
        X[:,0]=np.copy(self.x)
        T[0]=np.copy(self.t)
        
        for n in range(1,N_iter):
            
            x_mp=self.x+dt/2*self.f(self.x,self.t)
            self.x=self.x+dt*self.f(x_mp,self.t+dt/2)
            
            
            X[:,n]=np.copy(self.x)
            
            self.t=self.t+dt
            T[n]=np.copy(self.t)
            
        return X, T
    
    def RungeKutta2(self,dt,N_iter):
        
        X=np.zeros([self.N_dim,N_iter])
        T=np.zeros([N_iter])
        
        X[:,0]=np.copy(self.x)
        T[0]=np.copy(self.t)
        
        for n in range(1,N_iter):
            
            k1=self.f(self.x,self.t)
            k2=self.f(self.x+dt*k1,self.t+dt)    
                        
            self.x=self.x+dt*(k1+k2)/2
            
            X[:,n]=np.copy(self.x)
            
            self.t=self.t+dt
            T[n]=np.copy(self.t)
            
        return X, T

                
def f_Lotka(x,t):
    
    alpha=0.1
    beta=0.02
    gamma=0.4
    delta=0.02
    
    z=np.zeros([np.shape(x)[0]]) #is an arr of [0.0,0.0] z[0] = prey z[1] = pred
    
    z[0] = x[0] * (alpha - beta * x[1])
    z[1] = x[1] * (delta * x[0] - gamma)

    ## WRITE HERE THE FUNCTION FOR THE EQUATION ABOVE
    
    return z

def f_Linear(x, t):
    z = np.zeros(2)

    z[0] = -1 * x[0] + 2 * x[1]
    z[1] = -3 * x[1]

    return z

def phase_plot(dt, N_iter):

    solver = Numerical_methods(f_Lotka)
    solver.Initialise(x_start=np.array([50.0, 2.0]), t_start=0.0)

    fig, ax = plt.subplots()

    X, T = solver.MidPoint(dt=dt, N_iter=N_iter)
    ax.plot(X[0,:], X[1,:], label='Midpoint', color='blue') 

    X, T = solver.Euler(dt=dt, N_iter=N_iter)
    ax.plot(X[0,:], X[1,:], label='Euler', color='red') 


    X, T = solver.RungeKutta2(dt=dt, N_iter=N_iter)
    ax.plot(X[0,:], X[1,:], label='RungeKutta2', color='orange') 

    ax.set_xlabel('Rabbit population')
    ax.set_ylabel('Fox population')
    ax.set_title('Phase Plot')

    # Place legend in upper left
    ax.legend(loc='upper left')

    plt.show()

def lin_diff(dt, N_iter):
    initial_conditions = [
    np.array([4.0,  2.0]),
    np.array([-3.0, 1.0]),
    np.array([1.0, -2.0])
    ]

    fig, ax = plt.subplots(figsize=(8, 6))

    for x0 in initial_conditions:
        solver = Numerical_methods(f_Linear)
        solver.Initialise(x_start=x0, t_start=0.0)
        X, T = solver.Euler(dt=dt, N_iter=N_iter)
        
        ax.plot(X[0,:], X[1,:], label=f'x0={x0}')
        ax.plot(x0[0], x0[1], 'o')   # mark starting point

    # Mark equilibrium point
    ax.plot(0, 0, 'k*', markersize=15, label='Equilibrium (0,0)')

    ax.set_xlabel('x(t)')
    ax.set_ylabel('y(t)')
    ax.set_title('Phase Diagram')
    ax.legend(loc='upper left')
    ax.axhline(0, color='k', linewidth=0.5)  # x axis
    ax.axvline(0, color='k', linewidth=0.5)  # y axis
    ax.grid(True)

    plt.show()

def main():
    #phase_plot(dt=0.1, N_iter=1000)
    lin_diff(dt=0.1, N_iter = 1000)


if __name__ == '__main__':
    main()

