# -*- coding: utf-8 -*-
"""
Módulo S05: Optimización de Hiperparámetros usando Random Grid Search (Nativo)
"""

import gpboost as gpb
import numpy as np

# 1. IMPORTACIONES DESDE TUS MÓDULOS ANTERIORES
# Traemos la configuración global del modelo
from s01_functions import likelihood

# Traemos los datos simulados o cargados y el número de registros n
from s02_simulate_data import X, y, group, n

# Traemos la métrica evaluada dinámicamente según el tipo de respuesta
from s04_prediction import metric


# 2. DEFINICIÓN DEL ESPACIO DE BÚSQUEDA (GRID)
# El algoritmo seleccionará combinaciones al azar de estas listas fijas
param_grid = { 
    'learning_rate': [0.001, 0.01, 0.1, 1, 10], 
    'min_data_in_leaf': [1, 10, 100, 1000],
    'max_depth': [-1], # -1 significa sin límite de profundidad (se controla con num_leaves)
    'num_leaves': 2**np.arange(1, 10),
    'lambda_l2': [0, 1, 10, 100],
    'max_bin': [250, 500, 1000, np.min([10000, n])],              
    'feature_fraction': [0.5, 0.75, 1],
    'line_search_step_length': [True, False]
}

other_params = {'verbose': 0} # Evita trazas innecesarias de LightGBM durante los ciclos

# 3. CREACIÓN DE OBJETOS REUTILIZABLES DE GPBOOST
gp_model = gpb.GPModel(group_data=group, likelihood=likelihood)
data_train = gpb.Dataset(data=X, label=y)


# 4. OPCIÓN A: OPTIMIZACIÓN USANDO VALIDACIÓN CRUZADA (5-FOLD CV)
print("\n" + "="*70)
print("EJECUTANDO OPCIÓN A: OPTIMIZACIÓN CON VALIDACIÓN CRUZADA (5-FOLD CV)...")
print("="*70)

opt_params_cv = gpb.grid_search_tune_parameters(
    param_grid=param_grid, 
    params=other_params,
    train_set=data_train, 
    gp_model=gp_model,
    num_try_random=100,       # Evalúa 100 combinaciones aleatorias
    nfold=5,                  # 5 pliegues para CV
    num_boost_round=1000, 
    early_stopping_rounds=20,
    verbose_eval=1,           # Muestra el progreso en la terminal
    metric=metric, 
    seed=4
)                        

print("\n[RESULTADOS - OPCIÓN CV]")
print("Best parameters: " + str(opt_params_cv['best_params']))
print("Best number of iterations: " + str(opt_params_cv['best_iter']))
print(f"Best score ({metric}): {opt_params_cv['best_score']:.6f}")


# 5. OPCIÓN B: OPTIMIZACIÓN RÁPIDA USANDO UNA PARTICIÓN DE VALIDACIÓN FIJA (80% / 20%)
print("\n" + "="*70)
print("EJECUTANDO OPCIÓN B: OPTIMIZACIÓN RÁPIDA CON PARTICIÓN FIJA (80/20)...")
print("="*70)

np.random.seed(10)
permute_aux = np.random.permutation(n)
train_tune_idx = permute_aux[0:int(0.8 * n)]  # 80% para entrenar la sintonización
valid_tune_idx = permute_aux[int(0.8 * n):n]  # 20% para validar la sintonización
folds = [(train_tune_idx, valid_tune_idx)]

opt_params_validation = gpb.grid_search_tune_parameters(
    param_grid=param_grid, 
    params=other_params,
    train_set=data_train, 
    gp_model=gp_model,
    num_try_random=100, 
    folds=folds,              # Pasamos la partición manual en lugar de nfold
    num_boost_round=1000, 
    early_stopping_rounds=20,
    verbose_eval=1, 
    metric=metric, 
    seed=4
)

print("\n[RESULTADOS - OPCIÓN PARTICIÓN FIJA]")
print("Best parameters: " + str(opt_params_validation['best_params']))
print("Best number of iterations: " + str(opt_params_validation['best_iter']))
print(f"Best score ({metric}): {opt_params_validation['best_score']:.6f}")
print("="*70 + "\n")