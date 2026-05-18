# -*- coding: utf-8 -*-

import gpboost as gpb
import numpy as np
import os

# 1. IMPORTACIONES DESDE TUS MÓDULOS ANTERIORES
from s01_functions import likelihood
from s02_simulate_data import X, y, group, p

# Fijamos el número óptimo de iteraciones que encontramos en tu CV final
NUM_BOOST_ROUND = 173  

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

print("\n" + "="*70)
print("1. ENTRANDO EN FASE DE ENTRENAMIENTO PARA PERSISTENCIA...")
print("="*70)

# Inicializamos y entrenamos el modelo original
gp_model = gpb.GPModel(group_data=group, likelihood=likelihood)
data_train = gpb.Dataset(data=X, label=y)
bst = gpb.train(params=params, train_set=data_train, gp_model=gp_model, num_boost_round=NUM_BOOST_ROUND)

# 3. CREACIÓN DE UN PEQUEÑO SET DE PRUEBA REALISTA
# Tomamos 3 registros del set original para validar que la recarga sea matemáticamente idéntica
group_test = np.array([group[0], group[1], -1]) # El '-1' representa un grupo nuevo/no visto
Xtest = X[0:3, :]

print("\n[PROCESANDO] Generando predicciones con el modelo original...")
pred = bst.predict(
    data=Xtest, 
    group_data_pred=group_test, 
    predict_var=True, 
    pred_latent=True
)

# 4. GUARDADO EN DISCO (SERIALIZACIÓN)
os.makedirs("models", exist_ok=True)
model_filename = "models/gpboost_final_model.json"

print(f"[GUARDANDO] Exportando modelo completo a: '{model_filename}'...")
bst.save_model(model_filename)


# 5. CARGADO DESDE EL ARCHIVO (DESERIALIZACIÓN)
print(f"\n[CARGANDO] Leyendo modelo desde archivo para auditoría...")
bst_loaded = gpb.Booster(model_file=model_filename)

print("[PROCESANDO] Generando predicciones con el modelo recargado...")
pred_loaded = bst_loaded.predict(
    data=Xtest, 
    group_data_pred=group_test, 
    predict_var=True, 
    pred_latent=True
)


# 6. CONTROL DE CALIDAD Y REPORTE DE IGUALDAD MATEMÁTICA
print("\n" + "="*70)
print("2. CONTROL DE CALIDAD: VERIFICACIÓN DE DIFERENCIAS")
print("="*70)

diff_fixed = np.max(np.abs(pred['fixed_effect'] - pred_loaded['fixed_effect']))
diff_random = np.max(np.abs(pred['random_effect_mean'] - pred_loaded['random_effect_mean']))
diff_cov = np.max(np.abs(pred['random_effect_cov'] - pred_loaded['random_effect_cov']))

print(f"Diferencia Máxima en Efectos Fijos (Árboles):     {diff_fixed:.1e}")
print(f"Diferencia Máxima en Medias de Efectos Aleatorios: {diff_random:.1e}")
print(f"Diferencia Máxima en Covarianzas Aleatorias:      {diff_cov:.1e}")

if diff_fixed < 1e-7 and diff_random < 1e-7 and diff_cov < 1e-7:
    print("\n👉 ¡VERIFICACIÓN EXITOSA! El modelo guardado es 100% idéntico al original.")
else:
    print("\n⚠️ Alerta: Se detectaron discrepancias numéricas menores entre los modelos.")

# 7. RESUMEN DEL MODELO RESTAURADO
print("\n" + "="*70)
print("3. RESUMEN DEL GPMODEL EXTRACTADO DEL ARCHIVO RECARGADO")
print("="*70)
bst_loaded.gp_model.summary()
print("="*70 + "\n")