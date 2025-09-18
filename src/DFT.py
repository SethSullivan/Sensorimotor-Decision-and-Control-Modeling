import numpy as np
from scipy import signal
import matplotlib.pyplot as plt

def sigmoid(u, beta, u0=0):
    return 1/(1 + np.exp(-beta*(u-u0)))

def normal_dist(x, mean, std_dev, peak):
    """
    Generate a Gaussian distribution with a controllable peak value and shift up and down.

    Parameters:
    x (array-like): The input values.
    mean (float): The mean (center) of the distribution.
    std_dev (float): The standard deviation (spread) of the distribution.
    peak (float): The peak value of the distribution.

    Returns:
    array-like: The Gaussian distribution values.
    """
    # normalizer = (1/np.sqrt(2*np.pi*std_dev))
    # stepsize = x[1] - x[0]
    return np.exp(-((x - mean)**2) / (2*(std_dev**2)))*peak

class Kernel:
    def __init__(self, kernel_type, kernel_start, kernel_end, kernel_length, **kwargs):
        self.kernel_type = kernel_type 
        
        if kernel_type == "gaussian":
            self.kernel_arr = self.create_kernel(kernel_start=kernel_start, 
                                                      kernel_end=kernel_end, 
                                                      kernel_length=kernel_length, 
                                                      **kwargs)
        elif kernel_type == "sombrero":
            self.kernel_arr = self.create_foundations_kernel(kernel_start=kernel_start, 
                                                      kernel_end=kernel_end, 
                                                      kernel_length=kernel_length, 
                                                      **kwargs)
        else:
            raise ValueError("kernel_type needs to be 'gaussian' or 'sombrero'")
        
        
    def create_kernel(self, kernel_start, kernel_end, kernel_length, w_excite=1, w_inhibit=1, sigma=10):
        x = np.linspace(kernel_start, kernel_end, kernel_length)
        ans = w_excite * np.exp((-(x) ** 2) / (2 * sigma ** 2)) - w_inhibit
        return ans

    def create_foundations_kernel(self, kernel_start, kernel_end, kernel_length, c_exc=1, c_inh=1, c_glob=1, sigma_exc=10, sigma_inh=10):
        '''
        From DFT: Foundations https://sail.usc.edu/~lgoldste/ArtPhon/Papers/Dynamic_Thinking-chapter-2.pdf
        Equation A2.2
        Note that in this formulation of the kernel, the amplitudes of the two Gaussian
        components are normalized, such that a change in the interaction widths σ does
        not change the total strength of the interaction.
        '''
        x = np.linspace(kernel_start, kernel_end, kernel_length)
        ans = (
            (c_exc / (np.sqrt(2 * np.pi) * sigma_exc)) * np.exp(-(x ** 2) / (2 * sigma_exc ** 2))
            - (c_inh / (np.sqrt(2 * np.pi) * sigma_inh)) * np.exp(-(x ** 2) / (2 * sigma_inh ** 2))
            - c_glob
        )
        return ans



class NeuralField:
    def __init__(self, kernel:Kernel, xvals, max_time, 
                 h=-3, beta=1.5, u0=0, tau=1,
                 noise=1, 
                 dt=0.01):
        self.kernel = kernel
        self.xvals = xvals
        self.max_time = max_time
        self.timesteps = np.arange(0,max_time*dt,dt).round(3)

        self.index_t0 = np.argwhere(self.timesteps==0)[0][0]
                
        self.h = h 
        self.beta = beta
        self.u0 = u0
        self.noise = noise
                
        self.u = None
        
        self.dt = dt
        self.tau=tau
        
        self.preshape = np.zeros(len(xvals))        
        self.sensory_input = np.zeros((len(xvals), len(self.timesteps)))
        
    def create_preshape(self, positions, amplitudes, sigmas):
        if isinstance(positions,int):
            positions = [positions]

        self.preshape_positions = positions
        self.preshape_amplitudes = amplitudes
        self.preshape_sigmas = sigmas
        self.preshape_inputs = []
        for pos,amp,sig in zip(positions, amplitudes, sigmas):
            self.preshape_inputs.append(normal_dist(self.xvals, pos, sig, peak=amp))
        
        self.preshape = np.sum(np.array(self.preshape_inputs), axis=0)
        
    
    def create_sensory_input(self, positions, amplitudes, sigmas):
        if isinstance(positions,int):
            positions = [positions]
            
        self.sensory_input_positions = positions
        self.sensory_input_amplitudes = amplitudes
        self.sensory_input_sigma = sigmas
        self.sensory_inputs = []
        for pos,amp,sig in zip(positions, amplitudes,sigmas):
            self.sensory_inputs.append(
                np.tile(normal_dist(self.xvals, pos, sig, peak=amp).reshape(-1, 1), 
                        (1, len(self.timesteps) - self.index_t0)
                )
            )
            
        self.sensory_input = np.zeros((len(self.xvals),len(self.timesteps)))
        # Turn on sensory input at t=0
        self.sensory_input[:,self.index_t0:] = np.sum(np.array(self.sensory_inputs), axis=0) + self.h # sensory input starts at resting level according to DFT website
        
        #* For determing correct an incorrects
        self.correct_sign = np.sign(np.min(abs(np.array(self.sensory_input_positions)))) # Taking min, bc smaller pos is closer to 0, which is closer to original target, which is the goal of the task (select the near target)
    
    def dudt(self, u, t, sensory_input, kernel, preshape=None):
        '''
        Notes:
        1. Preshape is only on the initial state... the activation will slowly return to the resting state h if there's no self_excitation (conv)
        2. Careful selection of parameters can get the steady state to something other than h, with the self excitation
          - However, I think I'm just not gonna run the dynamics until the sensory input comes through.. this seems reasonable
        '''
        if preshape is None:
            preshape = np.zeros_like(u) 
        conv = signal.convolve(kernel, sigmoid(u=u, beta=self.beta, u0=self.u0), mode="same")
        if t >= 0:
            ans = (
                -u  # stabilizing u
                + self.h  # where is the resting level going to be with no input
                + sensory_input  # time_varying sensory input
                + conv
                + np.random.normal(0, self.noise, u.shape)
            )
            return ans, conv
        else:
            return np.zeros_like(u) + np.random.normal(0,self.noise,u.shape), conv

    def run_sim(self, num_trials):
        self.num_trials = num_trials
        self.decision_times = np.zeros((self.num_trials))
        self.movement_parameter_selected = np.zeros((self.num_trials))
        self.decisions = np.zeros((self.num_trials))
        self.corrects = np.zeros((self.num_trials))
        self.incorrects = np.zeros((self.num_trials))

        self.u = np.zeros((num_trials, len(self.xvals), len(self.timesteps)))
        self.conv_store = np.zeros_like(self.u)
        
        self.u[:,:,0] = self.h + self.preshape
        for i in range(num_trials):
            decision_flag = False
            for j in range(len(self.timesteps)-1):
                new_u, self.conv_store[i,:,j] = self.dudt(self.u[i,:,j], t=self.timesteps[j],
                                                        sensory_input=self.sensory_input[:,j],
                                                        preshape = self.preshape, 
                                                        kernel=self.kernel.kernel_arr,
                                                        )            
                self.u[i,:,j+1] =  self.u[i,:,j] + self.dt*new_u/self.tau
                
                # Check decision
                decision_made = np.any(self.u[i,:,j]>0)
                if decision_made and not decision_flag:
                    movement_parameter_index = np.argwhere(self.u[i,:,j]>0)[0]
                    self.movement_parameter_selected[i] = self.xvals[movement_parameter_index]
                    self.decisions[i] = np.sign(self.movement_parameter_selected[i])
                    self.decision_times[i] = self.timesteps[j]/self.dt
                    self.corrects[i] = 1 if np.sign(self.movement_parameter_selected[i])==self.correct_sign else 0
                    self.incorrects[i] = not self.corrects[i]
                    decision_flag = True
        self.success_rate = np.sum(self.corrects)/len(self.corrects)
        self.error_rate = 1 - self.success_rate
    
    @property
    def correct_decision_time_mean(self):
        return np.mean(self.decision_times[self.corrects==1])
    
    @property
    def incorrect_decision_time_mean(self):
        return np.mean(self.decision_times[self.corrects==0])
    
    def plot_field(self, plot_conv = False, trial=0):
        i=trial
        fig, ax = plt.subplots(dpi=125, figsize=(6.5,6.5), subplot_kw=dict(projection='3d'))
        # ax.plot(xvals, sensory_input[:,-1], label="sensory input")
        y,x = np.meshgrid(self.timesteps, self.xvals)
        plot_index = 0
        ax.plot_surface(x[:,plot_index:],y[:,plot_index:],self.u[i,:,plot_index:], label="u(x)", cmap="viridis")
        
        # for pos in self.sensory_input_positions:
        #     z_line = np.full_like(self.timesteps, -3)  # Set the desired z-value for the line
        #     x_line = np.full_like(self.timesteps, pos)  # Set the desired z-value for the line
        #     ax.plot(x_line,self.timesteps, z_line, zorder=10, color="black", label=f"Sensory input {pos}")
        if plot_conv:
            ax.plot_surface(x,y, self.conv_store, label="conv")
        ax.set_xlabel("Movement Parameter (x)")
        ax.set_ylabel("Time (ms)")
        ax.set_ylim(self.timesteps[0],self.timesteps[-1])
        ax.set_zlim(-15, 15)
        # ax.set_zlabel("u(x)")
        ax.legend()
        
    