# -*- coding: utf-8 -*-
"""
Módulo S13: Entrenamiento del Modelo Espacial y Generación de Mapas de Calor
"""

import matplotlib
matplotlib.use('Agg')  # Modo no interactivo para evitar problemas gráficos en Docker

import gpboost as gpb
import numpy as np
import matplotlib.pyplot as plt
import os

# 1. IMPORTACIONES DESDE EL MÓDULO DE SIMULACIÓN ESPACIAL
from s12_simulate_spatial_data import (
    coords_train, coords_test, coords_test_x1, coords_test_x2,
    X_train, X_test, y_train, b_test, nx, f1d
)

output_dir = "outputs"
os.makedirs(output_dir, exist_ok=True)

print("\n" + "="*70)
print("[MODELADO ESPACIAL] Entrenando GPBoost con covarianza Matérn...")
print("="*70)

# 2. CONFIGURACIÓN DEL MODELO GEOESTADÍSTICO
gp_model = gpb.GPModel(gp_coords=coords_train, cov_function="matern", cov_fct_shape=1.5, likelihood="gaussian")
data_train = gpb.Dataset(X_train, y_train)

# Hiperparámetros base de boosting espacial
params = {'learning_rate': 0.05, 'max_depth': 3, 'verbose': 0}
bst = gpb.train(params=params, train_set=data_train, gp_model=gp_model, num_boost_round=40)

print("\n📊 PARÁMETROS ESPACIALES ESTIMADOS (Auditoría):")
gp_model.summary()

# 3. PREDICCIÓN CONTINUA E INCERTIDUMBRE
print("\n[PROCESANDO] Interpolando mapa continuo sobre la grilla...")
pred = bst.predict(data=X_test, gp_coords_pred=coords_test, predict_var=True, pred_latent=True)

# 4. GENERACIÓN DE LOS 4 PANELES DE MAPAS
print("[GUARDANDO] Diseñando archivo 'spatial_gp_maps.png'...")
fig, axs = plt.subplots(2, 2, figsize=[12, 10])

# Panel 1: El Proceso Gaussiano Real simulado
b_test_plot = b_test.reshape((nx, nx))
im0 = axs[0, 0].contourf(coords_test_x1, coords_test_x2, b_test_plot, cmap="viridis")
axs[0, 0].plot(coords_train[:, 0], coords_train[:, 1], '+', color="white", markersize=3, alpha=0.6)
axs[0, 0].set_title("Proceso Gaussiano Real (Ubicaciones +)", fontsize=10, fontweight='bold')
fig.colorbar(im0, ax=axs[0, 0])

# Panel 2: La reconstrucción matemática que hizo el modelo (Predicción)
pred_mu_plot = pred['random_effect_mean'].reshape((nx, nx))
im1 = axs[0, 1].contourf(coords_test_x1, coords_test_x2, pred_mu_plot, cmap="viridis")
axs[0, 1].set_title("Predicción del Proceso Gaussiano (Media)", fontsize=10, fontweight='bold')
fig.colorbar(im1, ax=axs[0, 1])

# Panel 3: Mapa de desvíos estándar (Dónde el modelo duda más por falta de datos)
pred_var_plot = np.sqrt(pred['random_effect_cov']).reshape((nx, nx))
im2 = axs[1, 0].contourf(coords_test_x1, coords_test_x2, pred_var_plot, cmap="plasma")
axs[1, 0].set_title("Incertidumbre Espacial (Desviación Estándar)", fontsize=10, fontweight='bold')
fig.colorbar(im2, ax=axs[1, 0])

# Panel 4: Componente de los árboles aislado de la geografía
axs[1, 1].plot(X_test[:, 0], f1d(X_test[:, 0]), linewidth=2, label="Real F", color="black")
axs[1, 1].plot(X_test[:, 0], pred['fixed_effect'], linewidth=2, label="Predicho F", color="crimson", linestyle="--")
axs[1, 1].set_title("Componente No Lineal F(x)", fontsize=10, fontweight='bold')
axs[1, 1].legend()
axs[1, 1].grid(True, alpha=0.4)

plt.suptitle("Modelado Geoestadístico Avanzado con GPBoost", fontsize=14, fontweight='bold')
output_path = f"{output_dir}/spatial_gp_maps.png"
plt.savefig(output_path, dpi=300, bbox_inches='tight')
plt.close(fig)

print(f"\n👉 [ÉXITO] ¡Análisis espacial completado! Mapa exportado en: '{output_path}'")
print("="*70 + "\n")