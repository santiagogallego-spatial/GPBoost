# -*- coding: utf-8 -*-

import matplotlib
# CONFIGURACIÓN CRÍTICA: Desactiva la interfaz gráfica para evitar errores en Docker/SSH
matplotlib.use('Agg')  

import gpboost as gpb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# 1. IMPORTACIONES DESDE TUS MÓDULOS ANTERIORES
from s01_functions import likelihood
from s02_simulate_data import X, y, group, p  

# Número óptimo de iteraciones calculado en tu CV final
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

# Crear la carpeta de salida si no existe
output_dir = "outputs"
os.makedirs(output_dir, exist_ok=True)

# 3. RE-ENTRENAR EL MODELO HASTA LA ITERACIÓN ÓPTIMA
print("\n" + "="*70)
print("ENTRENANDO MODELO DE INTERPRETACIÓN (173 ÁRBOLES)...")
print("="*70)

gp_model = gpb.GPModel(group_data=group, likelihood=likelihood)
data_train = gpb.Dataset(data=X, label=y)
bst = gpb.train(params=params, train_set=data_train, gp_model=gp_model, num_boost_round=NUM_BOOST_ROUND)

# Convertir X a DataFrame de Pandas con nombres de columnas limpios
feature_names = ['variable_' + str(i) for i in range(p)]
Xpd = pd.DataFrame(X, columns=feature_names)


# 4. GRAFICAR IMPORTANCIA DE VARIABLES (SPLIT-BASED / GAIN)
print("\n[GUARDANDO] 1/7: Feature Importance (Gain)...")
fig, ax = plt.subplots(figsize=(10, 5))
gpb.plot_importance(bst, ax=ax, importance_type='gain', title="Importancia de Variables (Ganancia)")
plt.grid(True, linestyle="--", alpha=0.5)
plt.savefig(f"{output_dir}/interpretation_01_feature_importance.png", dpi=300, bbox_inches='tight')
plt.close(fig)


# 5. GRÁFICOS DE DEPENDENCIA PARCIAL (PDPBox)
print("[PROCESANDO] Gráficos PDPBox...")
try:
    from pdpbox import pdp
    
    print("[GUARDANDO] 2/7: PDP Isolate para variable_0...")
    pdp_dist = pdp.PDPIsolate(
        model=bst, df=Xpd.copy(), model_features=Xpd.columns, 
        feature='variable_0', feature_name='variable_0', 
        n_classes=0, num_grid_points=50,
        predict_kwds={"ignore_gp_model": True, "pred_latent": True}
    )
    fig, axes = pdp_dist.plot(engine='matplotlib', plot_lines=True, frac_to_plot=0.1)
    plt.savefig(f"{output_dir}/interpretation_02_pdp_isolate.png", dpi=300, bbox_inches='tight')
    plt.close('all')

    print("[GUARDANDO] 3/7: PDP Interact (Interacción 0 v.s 1)...")
    interact = pdp.PDPInteract(
        model=bst, df=Xpd.copy(), model_features=Xpd.columns,
        features=['variable_0','variable_1'], feature_names=['variable_0','variable_1'],
        n_classes=0, predict_kwds={"ignore_gp_model": True, "pred_latent": True}
    )
    fig, axes = interact.plot(engine='matplotlib', plot_type='contour')
    plt.savefig(f"{output_dir}/interpretation_03_pdp_interaction.png", dpi=300, bbox_inches='tight')
    plt.close('all')
except Exception as e:
    print(f" -> PDPBox no disponible o incompatible ({str(e)}). Pasando a SHAP...")


# 6. EXPLICACIONES CON VALORES SHAP (Teoría de Juegos)
print("[PROCESANDO] Valores SHAP...")
try:
    import shap
    
    # Forzar a SHAP a usar el backend Agg de matplotlib
    explainer = shap.TreeExplainer(bst)
    shap_values = explainer.shap_values(Xpd)

    print("[GUARDANDO] 4/7: Resumen SHAP Global...")
    fig = plt.figure(figsize=(10, 5))
    shap.summary_plot(shap_values, Xpd, show=False)
    plt.title("Resumen SHAP Global (Impacto de Variables)", fontsize=12, fontweight='bold')
    plt.savefig(f"{output_dir}/interpretation_04_shap_summary.png", dpi=300, bbox_inches='tight')
    plt.close(fig)

    print("[GUARDANDO] 5/7: SHAP Dependence Plot (variable_0)...")
    fig = plt.figure(figsize=(8, 5))
    shap.dependence_plot("variable_0", shap_values, Xpd, show=False)
    plt.savefig(f"{output_dir}/interpretation_05_shap_dependence.png", dpi=300, bbox_inches='tight')
    plt.close(fig)

    # SHAP Interaction Values
    print("[PROCESANDO] Valores de Interacción SHAP...")
    shap_interaction_values = explainer.shap_interaction_values(Xpd)
    
    print("[GUARDANDO] 6/7: Resumen de Interacciones SHAP...")
    fig = plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_interaction_values, Xpd, show=False)
    plt.savefig(f"{output_dir}/interpretation_06_shap_interaction_summary.png", dpi=300, bbox_inches='tight')
    plt.close(fig)

    print("[GUARDANDO] 7/7: SHAP Interaction Dependence (0 v.s 1)...")
    fig = plt.figure(figsize=(8, 5))
    shap.dependence_plot(("variable_0", "variable_1"), shap_interaction_values, Xpd, show=False)
    plt.savefig(f"{output_dir}/interpretation_07_shap_interaction_dependence.png", dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    print(" -> Todos los gráficos SHAP exportados con éxito.")
except Exception as e:
    print(f" -> Error al procesar SHAP ({str(e)}). Revisa la instalación de 'shap'.")

print("\n" + "="*70)
print("¡PROCESO DE INTERPRETACIÓN COMPLETADO!")
print(f"Verifica la carpeta '{output_dir}/'. Allí deben estar tus imágenes .png listas.")
print("="*70 + "\n")