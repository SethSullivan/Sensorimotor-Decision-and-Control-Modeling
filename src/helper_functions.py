import numpy as np
import pandas as pd
from pathlib import Path
import dill
import src.constants as cons
import data_visualization as dv
import matplotlib.pyplot as plt


# from colormath.color_objects import LabColor


# def delta_E_CIE94(lab_color1: LabColor, lab_color2: LabColor, k_L=1, k_C=1, k_H=1, K1=0.045, K2=0.015):
#     """
#     Calculate the CIE94 color difference between two LAB colors.
    
#     Parameters:
#     Lab1, Lab2 : tuple
#         LAB color tuples for the two colors, each containing L, a, and b components.
#     k_L, k_C, k_H : float, optional
#         Constants to adjust the relative weighting of lightness, chroma, and hue.
#     K1, K2 : float, optional
#         Factors to calibrate the distance formula. Defaults are typical values used in practice.
        
#     Returns:
#     float
#         CIE94 color difference between the two colors.
#     """
#     L1, a1, b1 = lab_color1.get_value_tuple()
#     L2, a2, b2 = lab_color2.get_value_tuple()
    
#     delta_L = L1 - L2
#     C1 = np.sqrt(a1**2 + b1**2)
#     C2 = np.sqrt(a2**2 + b2**2)
#     delta_C_ab = C1 - C2
#     delta_a = a1 - a2
#     delta_b = b1 - b2
#     delta_H_ab_prime = np.sqrt(delta_a**2 + delta_b**2 - delta_C_ab**2)
    
#     S_L = 1
#     S_C = 1 + K1 * C1
#     S_H = 1 + K2 * C1
    
#     delta_E = np.sqrt((delta_L / (k_L * S_L))**2 +
#                         (delta_C_ab / (k_C * S_C))**2 +
#                         (delta_H_ab_prime / (k_H * S_H))**2)
    
#     return delta_E

def load_targets(path, model_to_run):
    with open(Path(path),"rb") as f:
        df = dill.load(f)
    data_df = df.query(f"condition.str.contains('{model_to_run}')",)
    if model_to_run in ["color", "shape"]:
        mean_rt_correct_congruent   = data_df.query("metric == 'correct_rt' & condition.str.contains('near')")['value'].mean()
        mean_rt_incorrect_congruent = data_df.query("metric == 'incorrect_rt' & condition.str.contains('near')")['value'].mean()
        mean_init_error_congruent   = data_df.query("metric == 'init_error_rate' & condition.str.contains('near')")['value'].mean()
        # mean_final_error_congruent  = data_df.query("metric == 'final_error' & condition.str.contains('near')")['value'].mean()
        
        mean_rt_correct_incongruent    = data_df.query("metric == 'correct_rt' & condition.str.contains('far')")['value'].mean()
        mean_rt_incorrect_incongruent  = data_df.query("metric == 'incorrect_rt' & condition.str.contains('far')")['value'].mean()
        mean_init_error_incongruent   = data_df.query("metric == 'init_error_rate' & condition.str.contains('far')")['value'].mean()
        # mean_final_error_incongruent  = data_df.query("metric == 'final_error' & condition.str.contains('far')")['value'].mean()

        targets = {        
            'congruent_correct_rt': mean_rt_correct_congruent, 
            'congruent_incorrect_rt': mean_rt_incorrect_congruent, 
            'congruent_error_rate': mean_init_error_congruent/100, 
            # mean_final_error_congruent, 
            'incongruent_correct_rt': mean_rt_correct_incongruent, 
            'incongruent_incorrect_rt': mean_rt_incorrect_incongruent, 
            'incongruent_error_rate':mean_init_error_incongruent/100, 
            # mean_final_error_congruent,
        }
    elif model_to_run == "bland":
        mean_rt_correct   = data_df.query("metric == 'correct_rt'")['value'].mean()
        mean_rt_incorrect   = data_df.query("metric == 'incorrect_rt'")['value'].mean()
        mean_init_error   = data_df.query("metric == 'init_error_rate'")['value'].mean()
        targets = {        
            'bland_correct_rt': mean_rt_correct, 
            'bland_incorrect_rt': mean_rt_incorrect, 
            'bland_error_rate': mean_init_error/100, 
        }

    return targets

def create_evidence(small_dist:int, large_dist:int,
                    small_color:int, large_color:int, 
                    num_trials:int, num_conditions:int):
    '''
    So we have half rightward trials and half leftward trials.
    Then we have half of the rightward are congruent/incongruent and half of leftward are congruent/incongruent
    '''
    # Half trials going right half going left
    right_distance_evidence = np.array([[small_dist, large_dist]]).repeat(num_trials//2,1).repeat(num_conditions,0) 
    left_distance_evidence = np.where(right_distance_evidence == small_dist, large_dist, small_dist) 

    #* Create target colors
    # Want half of the right targets to be coherent and half not, so alternating now with tile 
    right_color_evidence = np.tile([small_color, large_color], reps=(1,num_trials//2)).repeat(num_conditions,0)
    left_color_evidence = np.where(right_color_evidence == small_color, large_color, small_color) 
    
    return (right_distance_evidence, right_color_evidence, left_distance_evidence, left_color_evidence)

def create_near_far_evidence(distance_evidence, 
                             color_evidence, 
                             num_trials, num_conditions):
    ''' 
    Near target is going to be the positive bound. Far target is going to be the negative bound
    '''
    # All trials going "near", which is positive
    near_distance_evidence = np.full((num_trials,num_conditions), distance_evidence)

    #* Create target colors
    # Want condition 0 to be bland, condition 1 to be coherent, and condition 2 to be incoherent
    bland_color_evidence = np.zeros(num_trials)
    coherent_color_evidence = np.full(num_trials, color_evidence)
    incoherent_color_evidence = np.full(num_trials, -color_evidence)
    color_evidence = np.vstack((bland_color_evidence, coherent_color_evidence, incoherent_color_evidence))
    return near_distance_evidence, color_evidence

def create_results_df(num_trials, num_conditions,  decision_process_times, 
                      response_times, correct_decisions, incorrect_decisions, indecisions):
    condition = np.repeat(["bland", "coherent","incoherent"], num_trials)
    
    df = pd.DataFrame({
        "condition":condition,
        'decision_process_time':decision_process_times.flatten(), 
        'response_time':response_times.flatten(), 
        'correct_decision':correct_decisions.flatten(), 
        'incorrect_decision':incorrect_decisions.flatten(), 
        'indecision':indecisions.flatten(), 
    })
    return df


def get_model_metrics(model_df):
    '''
    This should return a 1D np array of model metrics in the following order
    [correct_rt_congruent, incorrect_rt_congruent, correct_rate_congruent,
     correct_rt_incongruent, incorrect_rt_incongruent, correct_rate_incongruent]
    '''
    correct_rt_congruent = model_df.query("correct & near_target_congruent")['decision_time'].mean()
    incorrect_rt_congruent = model_df.query("incorrect & near_target_congruent")['decision_time'].mean()
    correct_rate_congruent = len(model_df.query("correct & near_target_congruent"))/(len(model_df)/2)
    correct_rt_incongruent = model_df.query("correct & ~near_target_congruent")['decision_time'].mean()
    incorrect_rt_incongruent = model_df.query("incorrect & ~near_target_congruent")['decision_time'].mean()
    correct_rate_incongruent = len(model_df.query("correct & ~near_target_congruent"))/(len(model_df)/2)
    
    
    return np.array([correct_rt_congruent, incorrect_rt_congruent, correct_rate_congruent,
                     correct_rt_incongruent, incorrect_rt_incongruent, correct_rate_incongruent])
