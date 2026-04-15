# 🧬 Algoritmo Genético — Visualización Paso a Paso

Proyecto educativo que implementa y visualiza de forma interactiva el proceso de un **algoritmo genético** en Python, mostrando cada etapa con detalle: población inicial, cruce, mutación, selección y evolución del fitness.

## 🚀 Características

- Visualización animada paso a paso de cada generación
- Representación de cromosomas binarios con colores por rol
- Gráfica de evolución del fitness (mejor, promedio, peor)
- Controles interactivos: Anterior / Siguiente / Auto Play / Reiniciar
- Navegación con teclado (← → Espacio Home End)
- Interfaz de estilo oscuro inspirada en GitHub

## 📁 Archivos

| Archivo | Descripción |
|---|---|
| `genetico.py` | Script principal — simulación + visualización con Matplotlib |
| `visualizacion.html` | Visualización alternativa interactiva en el navegador |

## 🛠️ Requisitos

```bash
pip install numpy matplotlib
```

## ▶️ Ejecución

```bash
python genetico.py
```

## ⚙️ Parámetros configurables

En la parte superior de `genetico.py`:

```python
CHROM_LENGTH  = 4      # Bits por cromosoma
POP_SIZE      = 2      # Tamaño de la población
CROSSOVER_PROB = 0.7   # Probabilidad de cruce
MUTATION_PROB  = 0.3   # Probabilidad de mutación por gen
GENERATIONS   = 8      # Número de generaciones
```

## 🧠 Etapas del algoritmo

1. **Datos iniciales** — Se genera un conjunto de datos aleatorio
2. **Población inicial** — Cromosomas binarios generados aleatoriamente
3. **Cruce (Crossover)** — Intercambio de material genético entre padres
4. **Mutación** — Inversión de bits con cierta probabilidad
5. **Selección** — Se conservan los 2 individuos con mayor fitness
6. **Resultado final** — Mejor solución encontrada tras todas las generaciones
7. **Evolución del fitness** — Gráfica histórica por generación

## 📸 Vista previa

El algoritmo busca el cromosoma cuyo valor decodificado minimiza la diferencia con la media de los datos. La función de fitness es:

```
fitness(x) = 1 / (1 + |media - x|)
```

---

Desarrollado con Python, NumPy y Matplotlib.
