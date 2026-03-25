import numpy as np
import numpy.matlib 
import math

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib import cm

class ExpSmoothing:

    def __init__(self, X):
        self.X = X
        self.N = np.shape(X)[0]
        self.T = np.shape(X)[1]

        self.Y = np.zeros([self.N,self.T])
        self.Y[:,0]=self.X[:,0]
    
    def smooth(self, alpha):



        for t in range(1, self.T):

            self.Y[:,t]=(1-alpha)*self.Y[:,t-1]+alpha*self.X[:,t]

        return self.Y

    def plot_items(self):
        colorset=cm.magma(np.linspace(0,0.5,self.N))

        for n in range(self.N):
    
            plt.plot(self.X[n,:],'.',color=colorset[n,:])

    def plot_smooth(self, Y, N):

        colorset=cm.magma(np.linspace(0,0.5,self.N)) ## The colors that we will use for the different functions 

        for n in range(self.N):
            
            plt.plot(Y[n,:],color='white')

def run_exponential_smoothing():


    N=5 
    T=1000
    alpha=0.1
    X=np.log(np.arange(1,T+1)*0.01)
    shifts=np.arange(0,N) 
    X=np.expand_dims(X,0)+np.expand_dims(shifts,1)  
    np.expand_dims(X,0) 
    X=X+np.random.randn(N,T)*0.15

    plt.rcParams.update({'font.size': 15})         ## Update size of figures

    exp_smooth = ExpSmoothing(X)
    exp_smooth.plot_items()

    Y = exp_smooth.smooth(alpha=alpha)

    exp_smooth.plot_smooth(Y, N)

    plt.xlabel('t',size=22)
    plt.ylabel('X(t)',size=22)

    plt.show()

'''
--- The Analytical Approach ---

__Variables__

alpha - the growth constant
ts - collection of time values
k - initial condition

__What it Does__
Computes the exact solution to the logistic growth equation

----- The Euler Approach -----

__Variables__

alpha - the growth constant
T_max - simulation time
dt - timestep ex: predict change in rate between t = 1 and t = 2, diff == dt delta t
N0 - initial population
T - number of time steps
ts - array of time values
N - population array

__What it Does__

It approximates the derivative at times ts and returns the array of predicted
values of length T as value N, with the array ts for graphing purposes
'''

class Exercises:

    def __init__(self, alpha):
        self.alpha = alpha


    def analytical_solution(self, ts, k):

        k = np.atleast_1d(k)
        return 1/ (1 + k[:, np.newaxis] * np.exp(-self.alpha * ts))

    def euler(self, T_max, dt, N0):

        T = int(T_max / dt)
        ts = np.arange(0, T*dt, dt)
        N = np.zeros(T)
        N[0] = N0

        for n in range(1, T):
            N[n] = N[n-1] + dt * self.alpha * N[n-1] * (1 - N[n-1])
        return ts, N


    def plot_analytical_family(self, ts, ks):
        for k in ks:
            plt.plot(ts, self.analytical_solution(ts, np.array([k]))[0, :])
        plt.xlabel("t")
        plt.ylabel("N(t)")
        plt.title("Family of logistic solutions")
        plt.show()


    def plot_euler(self, ts, N, label=None):
        plt.plot(ts, N, label=label)
        plt.xlabel("t")
        plt.ylabel("N(t)")
        if label:
            plt.legend()
        plt.title("Euler simulation of logistic growth")
        plt.show()

def run_euler(N0):#N0 set initial condition val ex: 0.01 or 2
    ex = Exercises(alpha=0.5)
    dt = 0.001
    T_max = 20
    ts_euler, N_euler = ex.euler(T_max, dt, N0=N0)
    ex.plot_euler(ts_euler, N_euler, label=str(N0))

def run_analytical_family():
    ex = Exercises(alpha=0.5)
    N_points = 1000
    ts = np.linspace(-10, 10, N_points)
    N_func = 20
    ks = 0.3*np.arange(0, N_func)-3  
    ex.plot_analytical_family(ts, ks)

def get_init_cond_at_2(x):
    ex = Exercises(alpha=0.5)
    ts, N = ex.euler(20, 0.001, x)
    idx = np.where(N <= 0.9)[0][0]
    t_reach = ts[idx]
    target = 0.9

    #calculates the index at which the graph crosses the target 
    crossings = np.where((N[:-1] - target) * (N[1:] - target) <= 0)[0]
    if len(crossings) == 0:
        print("N(t) never reaches target")
    else:
        idx = crossings[0]

        t0, t1 = ts[idx], ts[idx+1] #x and y values before and after target
        N0, N1 = N[idx], N[idx+1]

        #estimates target point between two points surrounding it
        t_reach = t0 + (target - N0) / (N1 - N0) * (t1 - t0)

        print(f"Time to reach N={target}: {t_reach:.6f} time units")

if __name__ == '__main__':
    get_init_cond_at_2(0.01)
    run_euler(0.01)