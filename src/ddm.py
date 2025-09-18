import numba as nb
import numpy as np
import numba as nb
from numba.typed import List as NumbaList
from numba.typed import typeddict as NumbaDict
from numba.experimental import jitclass
from scipy import optimize
import polars as pl
import src.helper_functions as hf



'''
ddm_model runs ddm_single_trial for N Trials x N conditions 

The right evidence is the distance from the center target

Final evidence is the difference in the distances between right and left

If prior is active, then the congruent target direction (same color as the center target) gets a prior boost

If gain is active, then the congruent target direction (same color as the center target) gets a gain boost

Not sure what base gain should be
''' 


key_value_types = (nb.types.unicode_type, nb.types.float64)
spec = [
     ("evidence",nb.types.Tuple((nb.types.float64[:,:],
                                nb.types.float64[:,:],
                                nb.types.float64[:,:],
                                nb.types.float64[:,:]))),
    #  ("free_params", nb.types.DictType(*key_value_types)),
     ("num_conditions",nb.types.int64),
     ("num_trials",nb.types.int64),
     ("max_time",nb.types.int64),
     ("h",nb.types.float64),
     ("decision_threshold",nb.types.int64),   
     ("keys_allowed", nb.types.ListType(nb.types.string)),     
     ("decision_times", nb.types.float64[:,:]), # Output
     ("target_selections", nb.types.float64[:,:]), # Output
     ("decision_variable", nb.types.float64[:,:,:]), # Output
]


# @nb.jit(nb.types.Tuple((nb.float64[:,:], nb.float64[:,:], nb.float64[:,:,:]))(nb.types.DictType(*key_value_types), 
#                                                                              nb.types.UniTuple(nb.types.float64[:,:],4),
#                                                                               nb.types.int64, nb.types.int64,
#                                                                               nb.types.int64, nb.types.float64, nb.types.int64),
#         parallel=True)

@nb.njit(parallel=True, fastmath=False)
def nb_run_model(
    decision_threshold, 
    dv_init_times, 
    distance_evidence, color_evidence,
    distance_noise, color_noise, distance_drift_rates, color_drift_rates,
    num_conditions, num_trials, 
    h, max_time,
    ):   
    #* Create empty arrays for taking average results
    decision_variable       = np.zeros((num_conditions, num_trials, max_time), dtype=np.float64)
    decision_variable_check = np.zeros((num_conditions, num_trials, max_time), dtype=np.float64)
    # distance_evidence     = np.zeros((num_conditions, num_trials, max_time))
    # color_evidence        = np.zeros((num_conditions, num_trials, max_time))
    distance_dv             = np.zeros((num_conditions, num_trials, max_time))
    color_dv                = np.zeros((num_conditions, num_trials, max_time))
    distance_dv_check       = np.zeros((num_conditions, num_trials, max_time))
    color_dv_check          = np.zeros((num_conditions, num_trials, max_time))
    
    #* Outcome metrics
    decision_process_times = np.zeros((num_conditions,num_trials), dtype=np.float64)
    incorrect_decisions    = np.full((num_conditions,num_trials), False, dtype=np.bool_)
    correct_decisions      = np.full((num_conditions,num_trials), False, dtype=np.bool_)
    indecisions            = np.full((num_conditions,num_trials), False, dtype=np.bool_)
    # print(distance_noise[1,0,:])
    #loop through classes of evidence 
    distance_dv[:,:,0] = dv_init_times
    for i in nb.prange(num_conditions): 
        for j in nb.prange(num_trials): #loop through each "trial" of evidence using numba
            #! Changing from left and right to near and far 2025-02-24
            # #* If right distance is smaller this will be positive, meaning people will go to the smaller distance target
            # distance_evidence[i,j,:] = (left_distance_evidence[i,j] - right_distance_evidence[i,j])/ \
            #                             (right_distance_evidence[i,j] + left_distance_evidence[i,j])
            # #* If right_color_evidence is smaller, this will be positive, drawing people to the more SIMILAR COLOR               
            # color_evidence[i,j,:] = (left_color_evidence[i,j] - right_color_evidence[i,j])/ \
            #                             (right_color_evidence[i,j] + left_color_evidence[i,j])
            for k in range(max_time-1):   
                #  Gonna euler integrate each dv separately then just add together
                distance_dv[i,j,k+1] = h*(distance_drift_rates[i,j] * distance_evidence[i,j] + distance_noise[i,j,k]) + distance_dv[i,j,k]
                
                # First condition is bland, so no color dv
                if i==0:
                    decision_variable[i,j,k+1] = distance_dv[i,j,k+1]
                else:
                    color_dv[i,j,k+1] = h*(color_drift_rates[i,j] * color_evidence[i,j] + color_noise[i,j,k]) + color_dv[i,j,k] #NOTE color_evidence is negative for incongruent condition
                    decision_variable[i,j,k+1] = distance_dv[i,j,k+1] + color_dv[i,j,k+1]

            pos_cross_time = np.argwhere(decision_variable[i,j,:] > decision_threshold)
            neg_cross_time = np.argwhere(decision_variable[i,j,:] < -decision_threshold)

            if len(pos_cross_time) > 0:
                decision_process_times[i,j] = pos_cross_time[0,0]
                correct_decisions[i,j] = True
            elif len(neg_cross_time) > 0:
                decision_process_times[i,j] = neg_cross_time[0,0]
                incorrect_decisions[i,j] = True
            else:
                decision_process_times[i,j] = np.nan
                indecisions[i,j] = True
                
            # if len(cross_time) > 0:
            #     decision_times[i,j] = cross_time[0][0] # Get the first moment we crossed the threshold as decision time
            #     target_selections[i,j] = 1 if decision_variable[i,j,int(decision_times[i,j])] > 0 else -1 # Target selection
            # else:
            #     decision_times[i,j] = np.nan 
            #     target_selections[i,j] = np.nan
        
        # distance_dv_check[i,:,1:] = np.cumsum(h*(g_distance*(distance_evidence[i,:,:-1] + distance_noise[i,:,:-1])), axis=1)
        # color_dv_check[i,:,1:] = np.cumsum(h*(g_congruent*(color_evidence[i,:,:-1] + color_noise[i,:,:-1])), axis=1)
        # decision_variable_check[i,:,:] = distance_dv_check[i,:,:] + color_dv_check[i,:,:]
    # assert np.all(distance_dv == distance_dv_check)
    return decision_process_times, correct_decisions, incorrect_decisions, indecisions,\
        decision_variable, distance_dv, color_dv, distance_evidence, color_evidence


# @jitclass(spec=spec)
class Model():
    def __init__(self, tvals,
        g_distance, 
        g_color,
        g_sd_distance,
        g_sd_color,
        sigma_distance, 
        sigma_color,
        decision_threshold, 
        nondecision_time,
        nondecision_sd,
        dv_init,
        dv_init_sd, 
        distance_evidence_val,
        color_evidence_val,
        num_conditions:int, 
        num_trials:int, 
        h=1, 
        free_param_keys = None,
        random_seed = 100
    ):        
        #* Free Parameters
        self.g_distance            = g_distance 
        self.g_color               = g_color
        self.g_sd_distance         = g_sd_distance 
        self.g_sd_color            = g_sd_color
        self.sigma_distance        = sigma_distance 
        self.sigma_color           = sigma_color
        self.decision_threshold    = decision_threshold 
        self.dv_init               = dv_init
        self.dv_init_sd            = dv_init_sd
        self.nondecision_time      = nondecision_time
        self.nondecision_sd        = nondecision_sd
        
        #* Simulation thangs
        self.distance_evidence_val = distance_evidence_val
        self.color_evidence_val    = color_evidence_val
        self.num_conditions    = num_conditions
        self.num_trials        = num_trials
        self.tvals             = tvals
        self.h                 = h
        self.max_time          = len(tvals)

        self.random_seed       = random_seed
        self.free_param_keys = free_param_keys
        #* Outcome metrics of the model, set with run_model
        # self.decision_process_times, self.response_times, self.correct_decisions, \
        #     self.incorrect_decisions, self.indecisions, self.decision_variable, \
        #         self.distance_dv, self.color_dv, self.distance_evidence, self.color_evidence  = None, None, None, None, None, None, None  
                
        self.distance_evidence, self.color_evidence = self.create_near_far_evidence()
    
    @property
    def free_parameters(self):
        d = {}
        for k in self.free_param_keys:
            d[k] = getattr(self,k)
        return d
                    
    def run_model(self):
        """
        Parameters
        ----------
            free_params : Tuple (2x1)
                Free parameters:
                    Param_1 = Distance Gain
                    Param_2 = Congruency Gain
                    Param_3 = Distance Prior
                    Param_4 = Congruency Prior
                    Param_5 = Decision Bound
            num_conditions : integer
                Number of "classes" of evidence
            trials : integer
                number of trials per class of pattern
                Should be required trials + buffer trials
            buffer_trials : integer
                number of trials such that the model fails to decide, 
                the model returns a high loss

            evidence_array : Tuple of Arrays
                (Right Target Distance, Right Target Congruency, Left Target Distance, Left Target Congruency)
                information for decision-making model
                i.e. Evidence

        Returns
        -------
            Loss: float64
                returns loss

        """   
        assert isinstance(self.random_seed, int)
        
        np.random.seed(self.random_seed)
        #* Generate Noise Array for experiment
        distance_noise       = np.random.normal(0, self.sigma_distance, size = (self.num_conditions, self.num_trials, int(self.max_time)))
        color_noise          = np.random.normal(0, self.sigma_color, size = (self.num_conditions, self.num_trials, int(self.max_time)))
        distance_drift_rates = np.random.normal(self.g_distance, self.g_sd_distance, size = (self.num_conditions, self.num_trials))
        color_drift_rates    = np.random.normal(self.g_color, self.g_sd_color, size = (self.num_conditions, self.num_trials))
        dv_init_times        = np.random.normal(self.dv_init, self.dv_init_sd, size = (self.num_conditions, self.num_trials))
        out = nb_run_model(
            decision_threshold   = self.decision_threshold, 
            distance_evidence    = self.distance_evidence,
            color_evidence       = self.color_evidence,
            dv_init_times        = dv_init_times,
            distance_noise       = distance_noise,
            color_noise          = color_noise,
            distance_drift_rates = distance_drift_rates,
            color_drift_rates    = color_drift_rates,
            num_conditions       = self.num_conditions,
            num_trials           = self.num_trials, 
            h                    = self.h, 
            max_time             = self.max_time,
        )
        
        self.decision_process_times, self.correct_decisions, \
            self.incorrect_decisions, self.indecisions, self.decision_variable, \
                self.distance_dv, self.color_dv, self.distance_evidence, self.color_evidence = out
        
        self.response_times = self.decision_process_times + np.random.normal(self.nondecision_time, self.nondecision_sd, self.decision_process_times.shape)

        self.df = self.create_results_df(
            decision_process_times=self.decision_process_times,
            response_times=self.response_times,
            correct_decisions=self.correct_decisions,
            incorrect_decisions=self.incorrect_decisions,
            indecisions=self.indecisions
        )

    def create_near_far_evidence(self):
        ''' 
        Near target is going to be the positive bound. Far target is going to be the negative bound
        '''
        # All trials going "near", which is positive
        near_distance_evidence = np.full((self.num_conditions,self.num_trials), self.distance_evidence_val)

        #* Create target colors
        # Want condition 0 to be bland, condition 1 to be congruent, and condition 2 to be incongruent
        bland_color_evidence = np.zeros(self.num_trials)
        congruent_color_evidence = np.full(self.num_trials, self.color_evidence_val)
        incongruent_color_evidence = np.full(self.num_trials, -self.color_evidence_val)
        color_evidence = np.vstack((bland_color_evidence, congruent_color_evidence, incongruent_color_evidence))
        return near_distance_evidence, color_evidence
    @property
    def error_rates(self):
        keys = ['bland', 'congruent',"incongruent"]
        ans = dict(zip(keys,np.sum(self.incorrect_decisions,axis=1)/self.num_trials))
        return ans
    
    @property
    def indecision_rates(self):
        keys = ['bland', 'congruent',"incongruent"]
        ans = dict(zip(keys,np.sum(self.indecisions,axis=1)/self.num_trials))
        return ans
    
    def create_results_df(self, decision_process_times, response_times, 
                          correct_decisions, incorrect_decisions, indecisions):
        condition = np.repeat(["bland", "congruent","incongruent"], self.num_trials)
        
        df = pl.DataFrame({
            "condition":condition,
            'decision_process_time':decision_process_times.flatten(), 
            'response_time':response_times.flatten(), 
            'correct_decision':correct_decisions.flatten(), 
            'incorrect_decision':incorrect_decisions.flatten(), 
            'indecision':indecisions.flatten(), 
        })
        return df
    
    def reaction_time_mean(self, condition, decision_type):
        '''
        condition: 'bland', 'congruent', or 'incongruent'
        decision_type: 'correct', 'incorrect', "all"
        '''
        if decision_type == "all":
            ans = self.df.filter(
                pl.col("condition")==condition 
            )['response_time'].drop_nans().mean()
        else:
            ans = self.df.filter(
                pl.col("condition")==condition, 
                pl.col(decision_type+"_decision"),
            )['response_time'].drop_nans().mean()
            
        return ans
    
    def decision_process_mean(self, condition, decision_type):
        '''
        condition: 'bland', 'congruent', or 'incongruent'
        decision_type: 'correct', 'incorrect', "all"
        '''
        if decision_type == "all":
            ans = self.df.filter(
                pl.col("condition")==condition 
            )['decision_process_time'].drop_nans().mean()
        else:
            ans = self.df.filter(
                pl.col("condition")==condition, 
                pl.col(decision_type+"_decision"),
            )['decision_process_time'].drop_nans().mean()
            
        return ans
    
    def reaction_time_std(self, condition, decision_type):
        '''
        condition: 'bland', 'congruent', or 'incongruent'
        decision_type: 'correct', 'incorrect', "all"
        '''
        if decision_type == "all":
            ans = self.df.filter(
                pl.col("condition")==condition 
            )['response_time'].drop_nans().std()
        else:
            ans = self.df.filter(
                pl.col("condition")==condition, 
                pl.col(decision_type+"_decision")
            )['response_time'].drop_nans().std()
            
        return ans
    
    # @property
    # def predictions(self):
    #     '''
    #     Predictions dictionary
    #     '''
    #     if self.condition_type == "bland":
    #         correct_rt     = self.df.query("correct")['decision_time'].mean()
    #         incorrect_rt   = self.df.query("incorrect")['decision_time'].mean()
    #         error_rate     = len(self.df.query("incorrect"))/len(self.df)
    #         temp = np.array([correct_rt, incorrect_rt, error_rate])
    #         temp2 = np.where(np.isnan(temp),0,temp)
    #         keys = ["correct_rt", "incorrect_rt", "error_rate"] 
    #         final_ans = dict(zip(keys, temp2))
    #     else:
    #         correct_rt_congruent     = self.df.query("correct & near_target_congruent")['decision_time'].mean()
    #         incorrect_rt_congruent   = self.df.query("incorrect & near_target_congruent")['decision_time'].mean()
    #         error_rate_congruent     = len(self.df.query("incorrect & near_target_congruent"))/(len(self.df)/2)
    #         correct_rt_incongruent   = self.df.query("correct & ~near_target_congruent")['decision_time'].mean()
    #         incorrect_rt_incongruent = self.df.query("incorrect & ~near_target_congruent")['decision_time'].mean()
    #         error_rate_incongruent   = len(self.df.query("incorrect & ~near_target_congruent"))/(len(self.df)/2)
            
    #         temp = np.array([correct_rt_congruent, incorrect_rt_congruent, error_rate_congruent,
    #                         correct_rt_incongruent, incorrect_rt_incongruent, error_rate_incongruent])
    #         temp2 = np.where(np.isnan(temp),0,temp)
    #         keys = ["correct_rt_congruent", "incorrect_rt_congruent", "error_rate_congruent", 
    #                 "correct_rt_incongruent","incorrect_rt_incongruent", "error_rate_incongruent"]
    #         final_ans = dict(zip(keys, temp2))
            
    #     return final_ans
    
class ModelFitting():
    def __init__(self, model:Model, targets:np.ndarray, buffer_trials=3) -> None:
        self.model = model
        self.targets = targets
        
        self.loss_store = []
        self.free_params_store = []

        self.initial_guess = None
        self.free_param_keys = None
        
    def fit_model(self, free_params:dict, method, **kwargs):
        self.initial_guess = np.array(list(free_params.values()))
        self.free_param_keys = list(free_params.keys())
        out = optimize.minimize(
            self.loss, self.initial_guess, 
            args=(self.targets), 
            method=method, bounds=None, 
            options = {
                # "ftol": kwargs.get("ftol",None),
                # "xtol":kwargs.get("xtol",None),
                "disp":kwargs.get("disp",True),
                # "maxiter":kwargs.get("maxiter",None),
                # "maxfev":kwargs.get("maxfev",None),
            }
        )
        self.out = out
        return out
     
    def basin_hopping(self, free_params, minimizer_method="powell", 
                      niter=10, stepsize=1):
        def _print_fun(x, loss, accepted):
            print(f"{x} lead to a loss of {loss} and accepted={accepted}")
        self.initial_guess =  np.array(list(free_params.values()))
        self.free_param_keys = list(free_params.keys())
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
        for k,v in free_params.items():
            setattr(self.model, k, v)
        #* Constraints
        for val in free_param_values:
            if val<0:
                self.loss_store.append(1e4)
                self.free_params_store.append(free_params)
                return 1e4
        
        if free_params["g_color"]>free_params["g_distance"]:
            self.loss_store.append(1e4)
            self.free_params_store.append(free_params)
            return 1e4
        
        #* Run model
        self.model.run_model()
        predictions = np.where(self.prediction_array == None, 0, self.prediction_array)
        
        #* Find loss for error rate and times
        # Regular weighted RMSE 
        response_time_normalizer = 1
        response_time_error = np.sqrt(response_time_normalizer*(np.mean((targets[:,:-1] - predictions[:,:-1])**2)))
        
        error_rate_normalizer = 10
        error_rate_error = np.sqrt(error_rate_normalizer*(np.mean(((targets[:,-1] - predictions[:,-1])*100)**2)))
        
        response_time_weight = 1
        error_rate_weight = 1
        rmse_combined = response_time_weight*response_time_error + error_rate_weight*error_rate_error
        
        # Get correct/incorrect rt differences RMSE
        bland_diff = targets[0,1] - targets[0,0] 
        model_bland_diff = predictions[0,1] - predictions[0,0] 
        assert bland_diff>0
        congruent_diff = targets[1,1] - targets[1,0] 
        model_congruent_diff = predictions[1,0] - predictions[1,1] 
        assert congruent_diff>0
        incongruent_diff = targets[2,0] - targets[2,1] 
        model_incongruent_diff = predictions[2,0] - predictions[2,1] 
        assert incongruent_diff>0
        
        diff_loss = np.sqrt(np.mean([
            [(bland_diff - model_bland_diff)**2],
            [(congruent_diff - model_congruent_diff)**2],
            [(incongruent_diff - model_incongruent_diff)**2]
        ])) 
        
        final_loss = rmse_combined + diff_loss*10
        self.loss_store.append(final_loss)
        self.free_params_store.append(free_params)
        
        return final_loss
    
    @property    
    def prediction_array(self):
        '''
        This should return a 1D np array of model metrics in the following order
        [bland_correct_rt, bland_incorrect_rt, bland_error_rate
        congruent_correct_rt, congruent_incorrect_rt, congruent_error_rate,
        incongruent_correct_rt, incongruent_incorrect_rt, incongruent_error_rate]
        '''
        # Remember 'correct' and 'near_target_congruent' columns are boolean columns
        bland_correct_rt = self.model.reaction_time_mean(condition="bland", decision_type="correct")
        bland_incorrect_rt = self.model.reaction_time_mean(condition="bland", decision_type="incorrect")
        bland_error_rate = self.model.df.filter(pl.col("condition")=="bland")['incorrect_decision'].sum()/self.model.num_trials
        
        congruent_correct_rt = self.model.reaction_time_mean(condition="congruent", decision_type="correct")
        congruent_incorrect_rt = self.model.reaction_time_mean(condition="congruent", decision_type="incorrect")
        congruent_error_rate = self.model.df.filter(pl.col("condition")=="congruent")['incorrect_decision'].sum()/self.model.num_trials
        
        incongruent_correct_rt = self.model.reaction_time_mean(condition="incongruent", decision_type="correct")
        incongruent_incorrect_rt = self.model.reaction_time_mean(condition="incongruent", decision_type="incorrect")
        incongruent_error_rate = self.model.df.filter(pl.col("condition")=="incongruent")['incorrect_decision'].sum()/self.model.num_trials
       
        ans = np.array([
            [bland_correct_rt, bland_incorrect_rt, bland_error_rate],
            [congruent_correct_rt, congruent_incorrect_rt, congruent_error_rate],
            [incongruent_correct_rt, incongruent_incorrect_rt, incongruent_error_rate],
        ])            
        return ans

    # def loss(self, model_decision_times, model_error_rate, 
    #      target_decision_times, target_error_rate, 
    #      ):
    #     #calculate fails    
    #     check_no_decision = np.count_nonzero(model_error_rate == 0)
    #     #Fail threshold
    #     if check_no_decision > self.buffer_trials:
    #         print('More than 3 indecisions')
    #         return 3e7 
        
    #     #generate loss array
    #     loss = np.sum(abs(model_decision_times - target_decision_times)/np.max(target_decision_times))
    #     loss += np.sum(abs(model_error_rate - target_error_rate)/1)
            
    #     if np.isnan(loss): #final catch of loss. If it has Nans return very bad loss
    #         return 8e7
    #     else:
    #         return loss