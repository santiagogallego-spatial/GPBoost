cat <<EOF > README.md
# Pipeline Avanzado de Machine Learning con GPBoost

Este repositorio contiene la solución modular y reproducible para el **Parcial de Reconocimiento de Patrones**. La arquitectura implementa el algoritmo **GPBoost** (Gradient Boosting + Modelos Mixtos/Procesos Gaussianos) enfocado en dos vertientes: Efectos Aleatorios Agrupados y Geoestadística Estructural Espacial.

## Arquitectura del Proyecto
El proyecto está completamente modularizado en scripts secuenciales dentro de \`scripts/\`:
- \`s01\` a \`s04\`: Simulación base, entrenamiento y evaluación del Baseline.
- \`s05\` a \`s07\`: Optimización Bayesiana avanzada (Optuna), Grid Search y Validación Cruzada final.
- \`s08\` a \`s09\`: Curvas de aprendizaje, importancia de variables y explicabilidad local/global mediante **SHAP**.
- \`s10\` a \`s11\`: Persistencia del modelo (Serialización JSON) e inferencia en tiempo real para despliegue en producción.
- \`s12\` a \`s13\`: Modelado avanzado continuo mediante **Procesos Gaussianos Espaciales** (Función de covarianza Matérn 1.5).

## Requisitos y Ejecución
Este proyecto utiliza **Pixi** como gestor de entornos virtuales y paquetes, garantizando la reproducibilidad exacta dentro del contenedor Docker.

Para ejecutar cualquier módulo, utiliza el entorno aislado:
\`\`\`bash
pixi run python scripts/s11_model_deployment.py
pixi run python scripts/s13_spatial_model.py
\`\`\`
EOF


## Referencias y Créditos

Este desarrollo metodológico y la simulación de los experimentos se basan en el trabajo y la documentación oficial del autor de la librería **GPBoost**:

* **Artículo Técnico:** Sigrist, F. (2021). *Tree-Boosting for Spatial Data*. Towards Data Science (TDS Archive). [Enlace al artículo](https://medium.com/data-science/tree-boosting-for-spatial-data-789145d6d97d).
* **Paper Científico Oficial:** Sigrist, F. (2022). *Gaussian Process Boosting*. Journal of Machine Learning Research (JMLR), 23(232), 1-46.
* **Repositorio Oficial:** [GitHub - FabioSigrist/GPBoost](https://github.com/fabsig/GPBoost)