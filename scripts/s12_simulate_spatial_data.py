# -*- coding: utf-8 -*-
"""
Módulo S12: Simulación de Coordenadas y Proceso Gaussiano Espacial (Matérn 1.5)
"""

import numpy as np

# 1. FUNCIÓN NO LINEAL PURA PARA EL COMPONENTE FIJO
def f1d(x):
    return 1.7 / (1. + np.exp(-10. * (x - 0.5))) - 0.85

print("\n" + "="*70)
print("[SIMULACIÓN] Generando datos geoespaciales...")
print("="*70)

# 2. GENERACIÓN DE COORDENADAS (Entrenamiento y Test)
ntrain = 500  
np.random.seed(4)

# Ubicaciones de entrenamiento aleatorias (Coordenadas X, Y)
coords_train = np.column_stack((np.random.uniform(size=ntrain), np.random.uniform(size=ntrain)))
# Excluimos la esquina superior derecha para simular una zona sin datos (barrera)
excl = ((coords_train[:, 0] >= 0.6) & (coords_train[:, 1] >= 0.6))
coords_train = coords_train[~excl, :]
ntrain = coords_train.shape[0]

# Grilla regular de 30x30 para el mapa de predicción final (Test)
nx = 30  
coords_aux = np.arange(0, 1, 1 / nx)
coords_test_x1, coords_test_x2 = np.meshgrid(coords_aux, coords_aux)
coords_test = np.column_stack((coords_test_x1.flatten(), coords_test_x2.flatten()))

coords_all = np.vstack((coords_train, coords_test))
ntest = nx * nx
n = ntrain + ntest

# 3. SIMULACIÓN DE EFECTOS FIJOS Y MATRIZ DE DISTANCIAS
X_train = np.random.rand(ntrain, 2)
X_test = np.column_stack((np.linspace(0, 1, ntest), np.zeros(ntest)))
X_all = np.vstack((X_train, X_test))
f_fixed = f1d(X_all[:, 0])

# Creación de la matriz de covarianza espacial usando distancias euclidianas
sigma2_1 = 0.25  # Varianza del Proceso Gaussiano
rho = 0.1        # Rango de alcance espacial
D = np.zeros((n, n))
for i in range(n):
    for j in range(i + 1, n):
        D[i, j] = np.linalg.norm(coords_all[i, :] - coords_all[j, :])
        D[j, i] = D[i, j]

# Estructura de covarianza Matérn 1.5
D_scaled = np.sqrt(3) * D / rho
Sigma = sigma2_1 * (1. + D_scaled) * np.exp(-D_scaled) + np.diag(np.zeros(n) + 1e-10)
C = np.linalg.cholesky(Sigma)
b_spatial = C.dot(np.random.normal(size=n))
b_spatial -= np.mean(b_spatial)

# Variable objetivo final (Y) con ruido gaussiano
y_all = f_fixed + b_spatial + np.random.normal(scale=0.1, size=n)

y_train = y_all[0:ntrain]
y_test = y_all[ntrain:n]
b_test = b_spatial[ntrain:n]

print(f"-> Simulación completada. Muestras de entrenamiento: {ntrain}, Muestras de test: {ntest}")
print("="*70 + "\n")

