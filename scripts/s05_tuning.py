import gpboost as gpb
import numpy as np

# 1. IMPORTACIONES DESDE TUS SCRIPTS ANTERIORES
# Traemos la variable de configuración inicial
from s01_functions import likelihood
# Traemos la cantidad de datos y los vectores necesarios de entrenamiento
from s02_simulate_data import X, y, group, n
# Traemos la métrica calculada dinámicamente según el tipo de respuesta
from s04_prediction import metric


#--------------------Choosing tuning parameters using the TPESampler from optuna----------------
# Define search space
# Note: if the best combination found below is close to the bounday for a paramter, you might want to extend the corresponding range
search_space = { 'learning_rate': [0.001, 1],
                'min_data_in_leaf': [1, 1000],
                'max_depth': [-1,-1], # -1 means no depth limit as we tune 'num_leaves'. Can also additionally tune 'max_depth', e.g., 'max_depth': [-1,10]
                'num_leaves': [2, 64],
                'lambda_l2': [0, 100],
                'max_bin': [63, np.min([10000,n])],             
                'feature_fraction': [0.5, 1],
                'line_search_step_length': [True, False] }
gp_model = gpb.GPModel(group_data=group, likelihood=likelihood)
# Run parameter optimization using the TPE algorithm and k-fold CV 
opt_params = gpb.tune_pars_TPE_algorithm_optuna(search_space=search_space, n_trials=100, 
                                                X=X, y=y, gp_model=gp_model,
                                                max_num_boost_round=1000, early_stopping_rounds=20, 
                                                nfold=5, metric=metric,
                                                cv_seed=4, tpe_seed=1, verbose_eval=1)
print("Best parameters: " + str(opt_params['best_params']))
print("Best number of iterations: " + str(opt_params['best_iter']))
print("Best score: " + str(opt_params['best_score']))

# Alternatively and faster: using manually defined validation data instead of cross-validation
np.random.seed(10)
permute_aux = np.random.permutation(n)
train_tune_idx = permute_aux[0:int(0.8 * n)] # use 20% of the data as validation data
valid_tune_idx = permute_aux[int(0.8 * n):n]
folds = [(train_tune_idx, valid_tune_idx)]
opt_params = gpb.tune_pars_TPE_algorithm_optuna(search_space=search_space, n_trials=100, 
                                                X=X, y=y, gp_model=gp_model,
                                                max_num_boost_round=1000, early_stopping_rounds=20, 
                                                folds=folds, metric=metric,
                                                cv_seed=4, tpe_seed=1, verbose_eval=1)