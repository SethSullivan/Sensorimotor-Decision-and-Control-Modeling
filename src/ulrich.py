import numpy as np
import numba as nb
from scipy import optimize

'''
Recreating model from Ulrich et al. 2015 - Automatic and controlled stimulus processing in conflict tasks: 
                                           Superimposed diffusion processes and delta functions
'''

@nb.njit
def run_model_numba(tvals, dt, num_trials, expected_X_a, tau, a, mu_c, 
                                      sigma_a,  sigma_c, sigma, 
                                      mu_r, sigma_r, 
                                      b1, 
                                      X_init, X_init_sd, mu_c_sd):
    np.random.seed(100)
    # Initialize arrays to store results
    dX_a = np.full((num_trials, len(tvals)), np.nan)
    X_a = np.full((num_trials, len(tvals)), np.nan)
    dX_c = np.full((num_trials, len(tvals)), np.nan)
    X_c = np.full((num_trials, len(tvals)), np.nan)
    dX = np.full((num_trials, len(tvals)), np.nan)
    X = np.full((num_trials, len(tvals)), np.nan)
    X_as_sum = np.full((num_trials, len(tvals)), np.nan)
    decision_process_times = np.full((num_trials), np.nan)
    incorrect_decisions = np.full((num_trials), False, dtype=np.bool_)
    correct_decisions = np.full((num_trials), False, dtype=np.bool_)
    indecisions = np.full((num_trials), False, dtype=np.bool_)
    response_times = np.full((num_trials), np.nan)

    # Calculate automatic and controlled process variables
    mu_a = expected_X_a * ((a - 1) / tvals - 1 / tau)
    
    for i in nb.prange(num_trials):    
        # Automatic process
        dX_a[i] = mu_a * dt + sigma_a * np.sqrt(dt) * np.random.normal(0, 1, len(tvals))
        X_a[i] = np.cumsum(dX_a[i])

        # Controlled process
        dX_c[i] = mu_c * dt + sigma_c * np.sqrt(dt) * np.random.normal(0, 1, len(tvals))
        X_c[i] = np.cumsum(dX_c[i]) + X_init
        X_as_sum[i] = X_a[i] + X_c[i]

        # Combined process
        # mu = mu_a + mu_c if mu_c_sd is None else mu_a + np.random.normal(mu_c, mu_c_sd)
        # dX[i] = mu * dt + sigma*np.sqrt(dt) * np.random.normal(0, 1, len(tvals))
        # X[i] = np.random.normal(X_init, X_init_sd) + np.cumsum(dX[i])

        # Decision boundary checking
        pos_cross_time = np.argwhere(X_as_sum[i] > b1)
        neg_cross_time = np.argwhere(X_as_sum[i] < -b1)

        if len(pos_cross_time) > 0:
            decision_process_times[i] = pos_cross_time[0, 0]
            correct_decisions[i] = True
        elif len(neg_cross_time) > 0:
            decision_process_times[i] = neg_cross_time[0, 0]
            incorrect_decisions[i] = True
        else:
            indecisions[i] = True

    response_times = decision_process_times + np.random.normal(mu_r, sigma_r, decision_process_times.shape)

    return X_a, X_c, X, X_as_sum, decision_process_times, incorrect_decisions, correct_decisions, indecisions, response_times

class Ulrich:
    def __init__(self, tvals, a, A, mu_c,
             sigma_a = None, sigma_c = None, sigma=None, 
             mu_r=70, sigma_r = 20,                 
             tau=50,
             b1=75,
             variable_start = False,
             X_init = 0, X_init_sd=0.001,
             mu_c_sd = None,
             num_trials=1,
             dt=1, numba=False):
        """
            Initializes an instance of the class.

            Parameters:
            -----------
            tvals : array-like
                A sequence of time values for the simulation.
            
            a : float
                Automatic process parameter that (with tau) determines time varying automatic drift rate (mu_a). 
                Usually fixed at a=2. This controls the rise and fall of the automatic process if changed from 2.
            
            A : float
                Maximum amplitude of the automatic process.
            
            mu_c : float
                Drift rate of the controlled process.
                Not time varying
            
            sigma_a : float, optional (default=None)
                Uncertainty of the automatic process
            
            sigma_c : float, optional (default=None)
                Uncertainty of the controlled process
            
            sigma : float, optional (default=None)
                Uncertainty of the weiner process. 
                This can be used without specifically defining the automatic and controlled processes separately,
                since the addition of two wiener processes is just another wiener process.
            
            mu_r : float, optional (default=70)
                Mean of the non-decisional components (encoding time and response output time)
            
            sigma_r : float, optional (default=20)
                The standard deviation of the non-decisional components
            
            tau : float, optional (default=50)
                Sets the timepoint of the max amplitude of the automatic process (only 1:1 mapping if a=2)
            
            b1 : float, optional (default=75)
                The upper decision bound. b2 = -b1 for lower decision bound
            
            variable_start : bool, optional (default=False)
                If True, the initial starting point of the diffusion process is varied.
            
            X_init : float, optional (default=0)
                The initial value for the diffusion process
            
            X_init_sd : float, optional (default=0.001)
                The standard deviation of the diffusion process start point. Used if `variable_start` is True.
            
            mu_c_sd : float, optional (default=None)
                The standard deviation for the drift rate value itself (not the noise around the controlled drift process, which is sigma_c )
                If None, not used.
            
            num_trials : int, optional (default=1)
                The number of trials or simulations to run for the experiment or model.
            
            dt : float, optional (default=1)
                The time step for the simulation, representing the granularity of time updates.
        """
        
        self.tvals      = tvals
        self.dt         = dt
        self.num_trials = num_trials
        self.a          = a 
        self.A          = A 
        self.mu_c       = mu_c
        self.sigma_a    = sigma_a
        self.sigma_c    = sigma_c
        self.mu_r       = mu_r
        self.sigma_r    = sigma_r
        self.tau        = tau
        self.b1         = b1
        self.b2         = -self.b1
        self.X_init     = X_init
        self.X_init_sd  = X_init_sd
        self.mu_c_sd    = mu_c_sd
        self.numba      = numba
        
        if self.sigma_a is None:
            assert sigma_c is None
            assert not self.numba, "Numba is only used with sigma_a and sigma_c defined separately" 
            self.sigma = sigma
        else:
            self.sigma = np.sqrt(self.sigma_a**2 + self.sigma_c**2)
        
        if variable_start:
            pass
            
        if True:
            # Initialize arrays
            self.dX_a     = np.full((num_trials, len(tvals)), np.nan)
            self.X_a      = np.full((num_trials, len(tvals)), np.nan)
            
            self.dX_c     = np.full((num_trials, len(tvals)), np.nan)
            self.X_c      = np.full((num_trials, len(tvals)), np.nan)
            
            self.dX       = np.full((num_trials, len(tvals)), np.nan)
            self.X        = np.full((num_trials, len(tvals)), np.nan)
            self.X_as_sum = np.full((num_trials, len(tvals)), np.nan)
            
            self.decision_process_times = np.full((num_trials), np.nan)
            self.incorrect_decisions    = np.full((num_trials), False, dtype=bool)
            self.correct_decisions      = np.full((num_trials), False, dtype=bool)
            self.indecisions            = np.full((num_trials), False, dtype=bool)
            self.response_times         = np.full((num_trials), np.nan)
            
    @property
    def quantiles(self):
        return np.nanquantile(self.response_times, np.arange(0.05,1,0.1))
        
    @property
    def error_rate(self):
        return np.nansum(self.incorrect_decisions)/self.num_trials
    
    @property
    def correct_response_times(self):
        return self.response_times[self.correct_decisions]
    
    @property
    def incorrect_response_times(self):
        return self.response_times[self.incorrect_decisions]
    
    @property 
    def prediction_dict(self):
        correct_rt     = np.nanmedian(self.correct_response_times)
        incorrect_rt     = np.nanmedian(self.incorrect_response_times)
        error_rate     = self.error_rate
        return {
            "correct_rt":correct_rt,
            "incorrect_rt":incorrect_rt,
            "error_rate":error_rate,
        }
    
    @property 
    def params(self):
        return {
            "sigma_a":self.sigma_a,
            "sigma_c":self.sigma_c,
            "a":self.a, 
            "b1":self.b1,
            "mu_r": self.mu_r,
            "sigma_r": self.sigma_r,
            "A":self.A,
            "mu_c":self.mu_c, 
            "tau":self.tau,
            "X_init": self.X_init,
            "X_init_sd":self.X_init_sd,
            "mu_c_sd":self.mu_c_sd,
        }
    
    def get_random_start_points(self):
        pass
    
    def run_model(self):
        ''' 
        Only difference between congruent and incongruent is the sign of A
        This is a superimposed wiener process
        '''     
        #* These values do not change for each trials, trials are just for noise
        # Calculate automatic process variables
        self.expected_X_a = (
            self.A * np.exp(-self.tvals / self.tau)
            * (self.tvals * np.exp(1) / ((self.a - 1) * self.tau))**(self.a - 1)
        )
        # mu_a is time varying so it has an equation, mu_c is constant
        self.mu_a = (
            self.expected_X_a
            * ((self.a - 1) / self.tvals - 1 / self.tau)
        )   
        # Calculate controlled process variables
        self.expected_X_c = self.mu_c * self.tvals
            
        # Calculate expected diffusion
        self.expected_X = self.expected_X_c + self.expected_X_a
        
        if self.numba:
           self.X_a, self.X_c, self.X, self.X_as_sum, self.decision_process_times, self.incorrect_decisions, \
            self.correct_decisions, self.indecisions, self.response_times = \
                run_model_numba(
                    tvals=self.tvals, dt=self.dt, num_trials=self.num_trials, 
                    expected_X_a=self.expected_X_a, tau=self.tau, a=self.a, mu_c=self.mu_c,
                    sigma_a=self.sigma_a, sigma_c=self.sigma_c, sigma=self.sigma,
                    mu_r=self.mu_r, sigma_r=self.sigma_r, 
                    b1=self.b1,
                    X_init=self.X_init, X_init_sd=self.X_init_sd, mu_c_sd=self.mu_c_sd
                ) 
        else:
            np.random.seed(100)
            for i in range(self.num_trials):    
                # If we individually input sigma_a and sigma_c, get their diffusion processes separately
                if self.sigma_a is not None:
                    self.dX_a[i] = self.mu_a * self.dt + self.sigma_a * np.sqrt(self.dt) * np.random.normal(0, 1, len(self.tvals))
                    self.X_a[i]  = np.cumsum(self.dX_a[i])
                    
                    self.dX_c[i] = self.mu_c * self.dt + self.sigma_c * np.sqrt(self.dt) * np.random.normal(0, 1, len(self.tvals))
                    self.X_c[i]  = np.cumsum(self.dX_c[i]) + self.X_init

                    self.X_as_sum[i] = self.X_a[i] + self.X_c[i]
                # Variability of the mean drift rate itself
                if self.mu_c_sd is None:
                    self.mu = self.mu_a + self.mu_c
                else:
                    self.mu = self.mu_a + np.random.normal(self.mu_c, self.mu_c_sd)
                    
                # Always calculate X like this, because we calculate sigma as combination of sigma_a and sigma_c in __init__
                self.dX[i] = self.mu * self.dt + self.sigma * np.sqrt(self.dt) * np.random.normal(0, 1, len(self.tvals))
                self.X[i] = np.cumsum(self.dX[i]) + np.random.normal(self.X_init, self.X_init_sd) 
                pos_cross_time = np.argwhere(self.X[i] > self.b1)
                neg_cross_time = np.argwhere(self.X[i] < self.b2)
                
                if len(pos_cross_time)>0:
                    self.decision_process_times[i] = pos_cross_time[0,0]
                    self.correct_decisions[i]      = True
                    self.incorrect_decisions[i]    = False
                    self.indecisions[i]            = False
                elif len(neg_cross_time)>0:
                    self.decision_process_times[i] = neg_cross_time[0,0]
                    self.correct_decisions[i]      = False
                    self.incorrect_decisions[i]    = True
                    self.indecisions[i]            = False
                else: 
                    self.correct_decisions[i]   = False
                    self.incorrect_decisions[i] = False
                    self.indecisions[i]         = True
            self.response_times = self.decision_process_times + np.random.normal(self.mu_r, self.sigma_r, self.decision_process_times.shape)
        
    def plot_diffusion(self, ax, num_trials=5, color='blue'):
        for k in range(num_trials):
            ax.plot(self.tvals, self.X_as_sum[k,:], color=color)
        ax.set_ylim(self.b2 +0.1*self.b2, self.b1+0.1*self.b1)
        ax.axhline(self.b1, c='grey', ls='--')
        ax.axhline(self.b2, c='grey', ls='--')
        
class ModelFitting():
    def __init__(self, cong_model:Ulrich, incong_model:Ulrich, bland_model:Ulrich, targets:np.ndarray, buffer_trials=3) -> None:
        self.cong_model = cong_model
        self.incong_model = incong_model
        self.bland_model = bland_model
        self.all_models = [cong_model, incong_model, bland_model]
        self.targets = targets
        
        self.loss_store = []
        self.params_store = []

        self.initial_guess = None
        self.free_param_keys = None
        
    def fit_model(self, free_params:dict, method="nelder-mead", **kwargs):
        self.initial_guess = np.array(list(free_params.values()))
        self.free_param_keys = list(free_params.keys())
        out = optimize.minimize(
            self.loss, self.initial_guess, 
            args=(self.targets), 
            method=method, bounds=None, 
            # disp=True,
            options = {
                # "ftol": kwargs.get("ftol",None),
                # "xtol":kwargs.get("xtol",None),
                "disp":kwargs.get("disp",False),
                # "maxiter":kwargs.get("maxiter",None),
                # "maxfev":kwargs.get("maxfev",None),
            }
        )
        return out
     
    def basin_hopping(self, free_params, minimizer_method="powell", 
                      niter=10, stepsize=1):
        def _print_fun(x, loss, accepted):
            print(f"{x} lead to a loss of {loss} and accepted={accepted}")
        self.initial_guess =  np.array(list(free_params.values()))
        self.parameter_keys = list(free_params.keys())
        out = optimize.basinhopping(
            self.loss,  
            self.initial_guess,
            minimizer_kwargs={
                'method':minimizer_method,
                'args':self.targets
            },
            stepsize=stepsize,
            niter=niter,
            callback=_print_fun
        )
        return out
        
    def loss(self, free_param_values:np.array, targets):
        free_params = dict(zip(self.free_param_keys, free_param_values))
        #* Set Model parameters, the same for each model, only difference is +A (cong), -A (incong), or A=0 (bland)
        for model in self.all_models:
            for k,v in free_params.items():
                setattr(model, k, v)
        
        self.incong_model.A = -self.cong_model.A
        self.bland_model.A = 0
        
        for key,val in free_params.items():
            if val<0 and key=='mu_c_sd':
                big_loss = 1e6 + abs(val)*10
                self.loss_store.append(big_loss)
                self.params_store.append(self.cong_model.params)
                return big_loss
            
        [model.run_model() for model in self.all_models]
        #* Find loss
        predictions = self.prediction_array
        if np.any(np.isnan(predictions)):
            big_loss = 1e6 + np.sum((free_param_values)) 
            print("nan predictions")
            self.loss_store.append(big_loss)
            self.params_store.append(self.cong_model.params)
            return 1e6
        
        # Get RMSE
        response_time_normalizer = 1
        response_time_error = np.sqrt(response_time_normalizer*(np.mean(targets[:,:-1] - self.prediction_array[:,:-1]))**2)
        error_rate_normalizer = 10
        error_rate_error = np.sqrt(error_rate_normalizer*(np.mean(targets[:,-1] - self.prediction_array[:,-1])*100)**2)
        
        response_time_weight = 1
        error_rate_weight = 1
        rmse_combined = response_time_weight*response_time_error + error_rate_weight*error_rate_error
        # abs_error = np.sum((((targets - self.prediction_array)/targets)*100)**2)
        self.loss_store.append(rmse_combined)
        self.params_store.append(self.cong_model.params)
        
        return rmse_combined
    
    @property    
    def prediction_array(self):
        '''
        This should return a 1D np array of model metrics in the following order
        [correct_rt_congruent, incorrect_rt_congruent, error_rate_congruent,
        correct_rt_incongruent, incorrect_rt_incongruent, error_rate_incongruent]
        '''
        # Remember 'correct' and 'near_target_congruent' columns are boolean columns
        metrics = []
        for model in self.all_models:
            # bland df will have all near_target_congruent indicators, but they should be no different, thus we just don't filter by congruency
            correct_rt     = np.nanmedian(model.correct_response_times)
            incorrect_rt     = np.nanmedian(model.incorrect_response_times)
            error_rate     = model.error_rate
            metrics.append([correct_rt, incorrect_rt, error_rate])
            
        # final_ans = np.where(np.isnan(ans),0,ans)
        return np.array(metrics)