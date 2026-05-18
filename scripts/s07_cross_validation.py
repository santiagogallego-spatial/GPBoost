import gpboost as gpb
import numpy as np

# 1. IMPORTACIONES DESDE TUS MÓDULOS ANTERIORES
from s01_functions import likelihood
from s02_simulate_data import X, y, group

# Traemos la métrica evaluada dinámicamente (ej. 'l2' para MSE)
from s04_prediction import metric


# 2. SELECCIÓN DE LOS HIPERPARÁMETROS GANADORES
# Aquí inyectamos los mejores parámetros que encontramos con Optuna (Trial 71)
params = {
    'learning_rate': 0.00261035,
    'min_data_in_leaf': 839,
    'max_depth': -1,
    'num_leaves': 21,
    'lambda_l2': 1.093534,
    'max_bin': 953,
    'feature_fraction': 0.770214,
    'line_search_step_length': False,
    'verbose': 0
}

# 3. CREACIÓN DE OBJETOS REUTILIZABLES DE GPBOOST
gp_model = gpb.GPModel(group_data=group, likelihood=likelihood)
data_train = gpb.Dataset(data=X, label=y)


# 4. EJECUCIÓN DE LA VALIDACIÓN CRUZADA DEFINITIVA
print("\n" + "="*70)
print("EJECUTANDO VALIDACIÓN CRUZADA FINAL CON PARÁMETROS ÓPTIMOS...")
print("="*70)

cvbst = gpb.cv(
    params=params, 
    train_set=data_train, 
    gp_model=gp_model, 
    num_boost_round=1000, 
    early_stopping_rounds=20,
    nfold=5, 
    verbose_eval=True, 
    show_stdv=False, 
    seed=1, 
    metric=metric
)

# 5. EXTRACCIÓN Y REPORTE DEL PUNTO DE CONVERGENCIA ÓPTIMO
metric_name = list(cvbst.keys())[0]
best_iter = np.argmin(cvbst[metric_name]) + 1

print("\n" + "="*70)
print("¡VALIDACIÓN CRUZADA COMPLETADA!")
print("="*70)
print(f"Métrica evaluada: {metric_name}")
print(f"Best number of iterations: {best_iter}")
print(f"Mínimo error promedio alcanzado en CV: {cvbst[metric_name][best_iter-1]:.6f}")
print("="*70 + "\n")