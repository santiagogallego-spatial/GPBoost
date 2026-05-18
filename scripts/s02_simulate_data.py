import numpy as np
import matplotlib.pyplot as plt

# 2. Importar las funciones y variables desde el script 01_functions
# Nota: Quitamos el ".py" al importar
from s01_functions import f1d, simulate_response_variable, likelihood

n = 5000  # number of samples
m = 500  # number of groups
np.random.seed(1)

# Simulate grouped random effects
group = np.arange(n)  # grouping variable
for i in range(m):
    group[int(i * n / m):int((i + 1) * n / m)] = i
b1 = np.sqrt(0.25) * np.random.normal(size=m)  # simulate random effects
rand_eff = b1[group]
rand_eff = rand_eff - np.mean(rand_eff)

# Simulate fixed effects
p = 5 # number of predictor variables
X = np.random.rand(n, p)
f = f1d(X[:, 0])
y = simulate_response_variable(lp=f, rand_eff=rand_eff, likelihood=likelihood)

hst = plt.hist(y, bins=20)  # visualize response variable
plt.show(block=False)