import numpy as np
import numpy.matlib 
import math
import matplotlib.pyplot as plt
import csv
from matplotlib import cm

'''
Explain mathematically how to convert the model into a system of first-order
differential equations suitable for simulation using numerical methods. Simu-
late its solutions with a numerical method of your choice, reporting different
figures varying the initial conditions to show your results. At least one of
these figures should report a phase portrait
'''

# x1 = x2
# x2 = gamma * cos(wt) - beta * x2 - alpha * x1 - beta x1^3



class numericalMethods:

    def __init__(self, f):
        self.f = f
        self.x=[]
        self.t=[]
        self.N_dim=[]

    def Initialise(self,x_start,t_start):
        
        self.N_dim=np.shape(x_start)[0]
        self.x=x_start
        self.t=t_start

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

    def RungeKutta4(self, dt, N_iter):
        X=np.zeros([self.N_dim,N_iter])
        T=np.zeros([N_iter])
        
        X[:,0]=np.copy(self.x)
        T[0]=np.copy(self.t)
        
        for n in range(1,N_iter):
            
            k1 = self.f(self.x, self.t)
            k2 = self.f(self.x + 0.5 * dt * k1, self.t + 0.5 * dt)
            k3 = self.f(self.x + 0.5 * dt * k2, self.t + 0.5 * dt)
            k4 = self.f(self.x + dt * k3, self.t + dt)

            self.x = self.x + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
            
            X[:,n]=np.copy(self.x)
            
            self.t=self.t+dt
            T[n]=np.copy(self.t)

        return X, T

def phase_plot(dt, N_iter):

    fig, ax = plt.subplots()

    solver = numericalMethods(f)
    solver.Initialise(x_start=np.array([0.5, -0.25]), t_start=0.0)

    #X, T = solver.RungeKutta2(dt=dt, N_iter=N_iter)
    X, T = solver.RungeKutta4(dt=dt, N_iter = N_iter)
    ax.plot(X[0,:], X[1,:], label='RungeKutta4', color='orange') 

    ax.set_xlabel('x1')
    ax.set_ylabel('x2')
    ax.set_title('Phase Plot')

    ax.legend(loc='upper left')

    plt.show()

def phase_portrait(x1_range, x2_range, dt, N_iter):
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 1. Create a grid of starting points
    # This creates a 5x5 grid of initial conditions
    x1_starts = np.linspace(x1_range[0], x1_range[1], 5)
    x2_starts = np.linspace(x2_range[0], x2_range[1], 5)
    
    solver = numericalMethods(f)

    # 2. Loop through every starting point and plot the trajectory
    for x1 in x1_starts:
        for x2 in x2_starts:
            solver.Initialise(x_start=np.array([x1, x2]), t_start=0.0)
            X, T = solver.RungeKutta2(dt=dt, N_iter=N_iter)
            ax.plot(X[0,:], X[1,:], alpha=0.5, linewidth=1)

    # 3. Add a Vector Field (The "Flow" arrows)
    # This shows the direction of 'f' at every point on the grid
    X1, X2 = np.meshgrid(np.linspace(x1_range[0], x1_range[1], 20), 
                        np.linspace(x2_range[0], x2_range[1], 20))
    
    # We evaluate f at t=0 for the vector field
    U = np.zeros(X1.shape)
    V = np.zeros(X2.shape)
    
    for i in range(len(X1)):
        for j in range(len(X1[0])):
            res = f([X1[i,j], X2[i,j]], 0.0)
            U[i,j] = res[0]
            V[i,j] = res[1]

    ax.streamplot(X1, X2, U, V, color=(0.5, 0.5, 0.5, 0.3))

    ax.set_xlabel('x1 (Position)')
    ax.set_ylabel('x2 (Velocity)')
    ax.set_title('Phase Portrait of the Duffing Oscillator')
    plt.show()

def f(x,t):
    
    alpha= -1.0
    beta= 1.0
    gamma= 0.5
    delta= 0.3
    w = 1.2
    
    z=np.zeros([np.shape(x)[0]])
    
    z[0] = x[1]
    z[1] = gamma * math.cos(w * t) - delta * x[1] - alpha * x[0] - beta * (x[0]**3)

    return z

def bifurcation_diagram(gamma_range, w, n_cycles):
    gammas = np.linspace(gamma_range[0], gamma_range[1], 300)
    T_period = (2 * np.pi) / w
    dt = T_period / 100 # 100 steps per cycle for accuracy
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    for g in gammas:
        
        def f_dynamic(x, t): #alter to rungekutta4
            alpha, beta, delta = -1.0, 1.0, 0.3
            z = np.zeros(2)
            z[0] = x[1]
            z[1] = g * math.cos(w * t) - delta * x[1] - alpha * x[0] - beta * (x[0]**3)
            return z

        solver = numericalMethods(f_dynamic)
        solver.Initialise(x_start=np.array([0.1, 0.1]), t_start=0.0)
        
        # Run for n_cycles
        X, T = solver.RungeKutta2(dt=dt, N_iter=n_cycles * 100)
        
        # 2. Extract the strobe points (the values of x1 at the end of each cycle)
        # We take the last 50 points to make sure the transient "noise" is gone
        points = X[0, -5000::100] 
        
        # 3. Create an array of the current 'g' value that is the same length as our points
        g_values = np.full_like(points, g)
        
        # 4. FIX: Plot g on the x-axis and the strobe points on the y-axis
        ax.scatter(g_values, points, s=1, color='black', alpha=0.1)

    ax.set_xlabel('Driving Force Amplitude ($\gamma$)')
    ax.set_ylabel('Position ($x_1$) at $t = nT$')
    ax.set_title('Bifurcation Diagram')
    plt.show()





if __name__ == '__main__':
    phase_plot(0.05, 1000)
    #phase_portrait(x1_range=[-1.0, 1.0], x2_range=[-1.0,1.0], dt=0.05, N_iter=500)
    #bifurcation_diagram(gamma_range=[0.2, 0.5], w=1.2, n_cycles=200)
