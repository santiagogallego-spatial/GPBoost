import gpboost as gpb

# 1. IMPORTAMOS LO QUE FALTA
# configuración inicial
from s01_functions import likelihood
# Traemos los datos simulados del script 02
from s02_simulate_data import X, y, group

# Define random effects model
gp_model = gpb.GPModel(group_data=group, likelihood=likelihood)
# - Use the option "trace": true to monitor convergence of hyperparameter estimation of the gp_model. E.g.:
#   gp_model.set_optim_params(params={"trace": True})
# - iid boosting without random effects or GP: 
#   gp_model = gpb.GPModel(num_data=n, likelihood=likelihood)
# - The default optimizer for covariance parameters (hyperparameters) is "lbfgs".
#   This can be changed to, e.g., Nelder-Mead as follows:
#   gp_model.set_optim_params(params={"optimizer_cov": "nelder_mead"})

# Specify boosting parameters
# Note: these parameters are by no means optimal for all data sets but 
#       need to be chosen appropriately (see below)
num_boost_round = 250
if likelihood == "gaussian":
    num_boost_round = 50
elif likelihood in ("bernoulli_probit", "bernoulli_logit"):
    num_boost_round = 500
params = {'learning_rate': 0.01, 'max_depth': 3, 
          'num_leaves': 2**10, 'verbose': 0}

# Create dataset for gpb.train
data_train = gpb.Dataset(data=X, label=y)
bst = gpb.train(params=params, train_set=data_train,  gp_model=gp_model,
                num_boost_round=num_boost_round)
gp_model.summary() # Estimated random effects model

# Showing training loss
#gp_model = gpb.GPModel(group_data=group, likelihood=likelihood)
#bst = gpb.train(params=params, train_set=data_train,  gp_model=gp_model,
#                num_boost_round=num_boost_round, valid_sets=data_train)