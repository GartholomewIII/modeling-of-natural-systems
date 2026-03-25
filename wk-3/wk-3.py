import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm

class Numerical_methods:
    
    def __init__(self,f):  
        
        self.f=f
        self.x=[]
        self.t=[]
    
    def Initialise(self,x_start,t_start):
        
        self.x=x_start
        self.t=t_start
        
        
    def Euler(self,dt,N_iter):
        
        X=np.zeros([N_iter])
        T=np.zeros([N_iter])

        
        
        X[0]=np.copy(self.x)
        T[0]=np.copy(self.t)
        
        ## WRITE YOUR CODE HERE TO PERFORM EULER (USE A FOR LOOP...)
        for n in range(1, N_iter):
            T[n] = T[n - 1] + dt
            X[n] = X[n-1] + dt * self.f(X[n-1], T[n - 1])
        return X, T
    
    def MidPoint(self,dt,N_iter):
        
        X=np.zeros([N_iter])
        T=np.zeros([N_iter])
        
        X[0]=np.copy(self.x)
        T[0]=np.copy(self.t)
        
        for n in range(1, N_iter):
            T[n] = T[n - 1] + dt
            k1 = self.f(X[n - 1], T[n - 1])
            k2 = self.f(X[n - 1] + dt/2 * k1, T[n - 1] + dt / 2)
            X[n] = X[n - 1] + dt * k2       
        return X, T
    
    def RungeKutta2(self,dt,N_iter):
        
        X=np.zeros([N_iter])
        T=np.zeros([N_iter])
        
        X[0]=np.copy(self.x)
        T[0]=np.copy(self.t)
        
        for n in range(1, N_iter):
            T[n] = T[n - 1] + dt
            k1 = self.f(X[n - 1], T[n - 1])
            k2 = self.f(X[n - 1] + dt * k1, T[n - 1] + dt)
            X[n] = X[n-1] + 0.5*dt*(k1 + k2)
            
        return X, T

def f(x, t):
    alpha = 0.6
    return alpha * x



def main():

    NM = Numerical_methods(f)
    NM.Initialise(1, 0)

    X_euler, T_euler = NM.Euler(dt = 0.1, N_iter = 20) #dt = 0.04 brings close to rungekutta
    
    #X_midpoint, T_midpoint = NM.MidPoint(dt = 0.1, N_iter = 20)
    
    X_rungekutta2, T_rungekutta2 = NM.RungeKutta2(dt = 0.1, N_iter = 20)

    plt.plot(T_euler, X_euler, color='blue', label='Euler')
    #plt.plot(T_midpoint, X_midpoint, color='green', label='Midpoint')
    plt.plot(T_rungekutta2, X_rungekutta2, color='red', label='Runge-Kutta 2')
    plt.xlabel("t")
    plt.ylabel("N(t)")
    plt.title("Euler, Midpoint, RungeKutta2 Comparison")
    plt.show()


if __name__ == '__main__':
    main()

