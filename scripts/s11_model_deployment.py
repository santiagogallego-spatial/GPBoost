# -*- coding: utf-8 -*-
"""
Módulo S11: Simulación de Despliegue en Producción y Consolidación del Parcial
"""

import gpboost as gpb
import numpy as np
import os

# 1. IMPORTACIONES DESDE MÓDULOS ANTERIORES
from s01_functions import likelihood
from s02_simulate_data import X, y, group, p  


print("\n" + "="*70)
print("🚀 MÓDULO S11: DESPLIEGUE FINAL DEL MODELO EN PRODUCCIÓN")
print("="*70)

# 1. RUTA DEL MODELO PERSISTIDO
model_path = "models/gpboost_final_model.json"

if not os.path.exists(model_path):
    raise FileNotFoundError(f"No se encontró el modelo entrenado en '{model_path}'. Corre s10 primero.")

# 2. CARGA INSTANTÁNEA EN PRODUCCIÓN (Sin necesidad de datos de entrenamiento ni GPU)
print(f"[PRODUCCIÓN] Cargando Booster optimizado desde '{model_path}'...")
production_model = gpb.Booster(model_file=model_path)

# 3. RECEPCIÓN DE UN NUEVO REGISTRO EN TIEMPO REAL
# Simulamos una nueva observación que entra al sistema en producción
# Tiene sus variables predictoras (X) y pertenece a un grupo determinado
np.random.seed(42)
nuevo_registro_X = np.random.rand(1, p) # Asumiendo las dimensiones de tus variables f2d/f1d
nuevo_grupo = np.array([45])            # Pertenece al Grupo 45 (que ya existía en entrenamiento)

print(f"[INFERENCIA] Procesando predicción en tiempo real para el Grupo {nuevo_grupo[0]}...")

# 4. PREDICCIÓN DE PRODUCCIÓN
pred_produccion = production_model.predict(
    data=nuevo_registro_X,
    group_data_pred=nuevo_grupo,
    predict_var=True,
    pred_latent=True
)

# 5. REPORTE DE RESULTADOS DE PRODUCCIÓN
print("\n" + "="*70)
print("RESULTADO DE LA PREDICCIÓN EN TIEMPO REAL")
print("="*70)
print(f"Efecto Fijo Estimado (Árboles):         {pred_produccion['fixed_effect'][0]:.6f}")
print(f"Efecto Aleatorio Estimado (Grupo 45):   {pred_produccion['random_effect_mean'][0]:.6f}")
print(f"Predicción Latente Total (Suma Mu):     {(pred_produccion['fixed_effect'][0] + pred_produccion['random_effect_mean'][0]):.6f}")
print(f"Varianza de la Predicción (Incertidumbre): {pred_produccion['random_effect_cov'][0]:.6f}")
print("="*70)

print("\n ¡FELICIDADES! Todo el pipeline de GPBoost ha sido modularizado con éxito.")
