# -*- coding: utf-8 -*-
"""
Módulo S07: Evaluación de Iteraciones con Set de Validación Fijo y Guardado de Curva de Aprendizaje
"""

import gpboost as gpb
import numpy as np
import matplotlib.pyplot as plt
import os

# 1. IMPORTACIONES DESDE TUS MÓDULOS ANTERIORES
from s01_functions import likelihood
from s02_simulate_data import X, y, group, n
from s04_prediction import metric

# 2. PARÁMETROS ÓPTIMOS DEL TUNING (Trial 71)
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

# 3. PARTICIÓN DE LOS DATOS EN ENTRENAMIENTO (80%) Y VALIDACIÓN (20%)
np.random.seed(1)
train_ind = np.random.choice(n, int(0.8 * n), replace=False)
test_ind = [i for i in range(n) if i not in train_ind]

# Conversión a formatos de Dataset nativos de GPBoost (.iloc para DataFrames de Pandas)
data_train = gpb.Dataset(X[train_ind, :], y[train_ind])
data_eval = gpb.Dataset(X[test_ind, :], y[test_ind], reference=data_train)

# 4. CONFIGURACIÓN DEL MODELO CON EFECTOS ALEATORIOS
gp_model = gpb.GPModel(group_data=group[train_ind], likelihood=likelihood)
gp_model.set_prediction_data(group_data_pred=group[test_ind])

evals_result = {}  
params['metric'] = metric

print("\n" + "="*70)
print("ENTRENANDO MODELO CON SET DE VALIDACIÓN FIJO PARA CAPTURAR CURVA...")
print("="*70)

# 5. ENTRENAMIENTO CON EARLY STOPPING
bst = gpb.train(
    params=params, 
    train_set=data_train, 
    num_boost_round=1000,
    gp_model=gp_model, 
    valid_sets=data_eval, 
    early_stopping_rounds=20, 
    evals_result=evals_result
)

# 6. CONFIGURACIÓN Y GENERACIÓN DEL REPORTE VISUAL
print("\n" + "="*70)
print("¡ENTRENAMIENTO COMPLETADO! GENERANDO Y GUARDANDO GRÁFICO...")
print("="*70)

# Creamos la figura de matplotlib
fig, ax = plt.subplots(figsize=(10, 5))

# Usamos la función nativa de gpboost pasándole el 'ax' creado para tener control total
gpb.plot_metric(evals_result, ax=ax)
plt.title(f"Curva de Aprendizaje - GPBoost ({metric.upper()})", fontsize=12, fontweight='bold')
plt.xlabel("Número de Iteraciones (Árboles)", fontsize=10)
plt.ylabel(f"Error de Validación ({metric})", fontsize=10)
plt.grid(True, linestyle="--", alpha=0.6)

# Asegurar que la carpeta 'outputs' exista para no generar errores de ruta
os.makedirs("outputs", exist_ok=True)

# --- ESTA ES LA LÍNEA CLAVE ---
# Guarda la gráfica en formato PNG de alta resolución (300 DPI) para tu informe escrito
output_path = "outputs/gpb_learning_curve.png"
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"[Archivo Guardado] La gráfica se ha exportado con éxito en: '{output_path}'")

# Cambiamos block a False para entornos sin servidor X11 / GUI
plt.show(block=False) 
plt.close() # Cierra la figura para liberar memoria RAM en el contenedor

best_score_val = bst.best_score['valid_0']['l2']
print(f"Mejor score alcanzado: {best_score_val:.6f}")
print("="*70 + "\n")