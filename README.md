# El equilibrio entre deuda y liquidez

**Gestión adaptativa de deuda personal mediante aprendizaje reforzado**

Mike Emilly Medina Rivera · Maestría en Cómputo Estadístico · CIMAT Unidad Monterrey · Diciembre de 2026

## Dashboard interactivo

[**Explorar el dashboard en Tableau Public**](https://public.tableau.com/views/GestininteligentededeudapersonalmedianteAprendizajereforzado/Anlisisdeestrategias)

El tablero compara siete estrategias de pago bajo cuatro escenarios financieros mediante cinco indicadores: deuda final, intereses acumulados, liquidez media, tasa de liquidación y retorno promedio. También permite explorar la relación entre deuda y liquidez.

## Objetivo y metodología

Evaluar si el aprendizaje reforzado permite mejorar el equilibrio entre reducir una deuda y conservar efectivo ante ingresos inciertos y gastos extraordinarios.

- Proceso de decisión de Markov con horizonte de 12 meses, ingresos y emergencias simulados y posibilidad de reendeudamiento.
- Comparación de cinco reglas tradicionales, Q-Learning y Deep Q-Network (DQN), con trayectorias de prueba compartidas.
- Evaluación de generalización y sensibilidad a la recompensa.
- Extensión de DQN condicionada a preferencias financieras y comparación con agentes especializados.

| Escenario | Gasto indispensable mensual | Excedente de referencia |
| --- | ---: | ---: |
| Favorable | $12,000 | $3,000 |
| Moderado | $13,000 | $2,000 |
| Complicado | $14,000 | $1,000 |
| Crítico | $15,000 | $0 |

Importes en MXN; ingreso mensual medio de referencia de $15,000.

## Resultados principales

Ejemplo del escenario moderado (resultados agregados de prueba):

| Estrategia | Deuda final (MXN) | Liquidez media (MXN) | Retorno promedio | Liquidación |
| --- | ---: | ---: | ---: | ---: |
| Pago agresivo | 6,629.91 | 458.84 | -38.51 | 34.30% |
| Reserva fija 5000 | 11,184.24 | 4,145.24 | -25.28 | 11.80% |
| Q-Learning | 9,517.38 | 4,885.71 | -24.99 | 14.28% |
| DQN | 9,359.49 | 4,685.32 | -24.86 | 22.33% |

El pago agresivo reduce más la deuda, pero conserva menos liquidez. DQN alcanza el mayor retorno promedio en el escenario moderado bajo la recompensa definida. En el escenario crítico ninguna estrategia liquida la deuda al terminar el horizonte; el pago mínimo obtiene el mayor retorno promedio. Los agentes no dominan sistemáticamente las reglas tradicionales.

![Retorno mensual de las estrategias](figuras/retorno_mensual.png)

## Archivos del proyecto

| Archivo | Contenido |
| --- | --- |
| [Notebook integrado](Proyecto_RL_Definitivo_01_11.ipynb) | Consulta de resultados y reproducción selectiva de las once etapas. |
| `01_*.ipynb`, `05_*.ipynb` a `11_*.ipynb` | Notebooks seleccionados, con comentarios simplificados. |
| `resultados_*.zip` | Seis paquetes de resultados, configuraciones y modelos entrenados. |
| [CSV del dashboard](dashboard/Tabla_Resumen_RL.csv) | 28 combinaciones escenario-estrategia; tasas en escala de 0 a 1. |
| `figuras/`, `curvas_entrenamiento.csv`, `retorno_mensual.csv` | Diagnósticos de recompensa. |
| `generar_curvas.py` | Script para regenerar las gráficas de recompensa sin entrenar. |
| [Reporte académico](reporte/Reporte_RL.pdf) | Metodología, resultados, discusión y referencias. |

## Cómo consultar los resultados sin reentrenar

Descargar el repositorio (Code → Download ZIP) y extraerlo. Desde la carpeta que contiene el notebook integrado y los seis ZIP de resultados:

```bash
python -m pip install -r requirements.txt
jupyter notebook
```

Abrir `Proyecto_RL_Definitivo_01_11.ipynb`. Con la configuración predeterminada, todas las etapas de entrenamiento están desactivadas y se consultan los resultados guardados.

En Google Colab, abrir el notebook integrado y subir los seis archivos `resultados_*.zip` al directorio de trabajo. Para reproducir experimentos, activar únicamente las etapas correspondientes en `EJECUTAR`. El modo piloto reduce el presupuesto de algunas etapas y no sustituye la evaluación completa. Se recomienda GPU para entrenar DQN; no se necesita para consultar los resultados guardados. Los notebooks individuales 05, 08 y 10 vuelven a entrenar si se ejecutan completos.

Para regenerar las figuras de recompensa desde la raíz: `python generar_curvas.py`.

## Alcance y limitaciones

Los datos y parámetros son sintéticos; no corresponden a clientes reales ni a contratos bancarios específicos. El entorno supone acceso ilimitado al crédito adicional a una misma tasa y sin comisiones. Las conclusiones dependen del simulador, la recompensa y los modelos evaluados; no constituyen recomendaciones financieras. Las dependencias se enumeran sin fijar versiones exactas y no se han repetido los entrenamientos al preparar el repositorio.
