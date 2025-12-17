# Data Understanding – Home Credit Default Risk

## Objetivo del Análisis Exploratorio

El objetivo del análisis exploratorio de datos (EDA) es comprender la estructura del dataset Home Credit Default Risk, identificar el desbalance de clases, entender la naturaleza de las variables disponibles y detectar desafíos relevantes antes de la etapa de preparación y modelado.

Este análisis permite justificar las decisiones posteriores de ingeniería de características, selección de métricas y modelado.

---

## Dataset Principal

La tabla principal utilizada es `application_train`, la cual contiene información sociodemográfica, financiera y crediticia de los solicitantes.

Cada registro representa una solicitud de crédito única, identificada por el campo `SK_ID_CURR`.

La variable objetivo es:

- **TARGET**
  - 0: El cliente paga su crédito (no default)
  - 1: El cliente incurre en incumplimiento de pago (default)

---

## Distribución de la Variable Objetivo (TARGET)

El dataset presenta un **fuerte desbalance de clases**, típico en problemas reales de riesgo crediticio.

- La gran mayoría de los solicitantes pertenece a la clase **0 (no default)**.
- Una fracción minoritaria corresponde a la clase **1 (default)**.

Este desbalance justifica:
- el uso de métricas robustas como **ROC AUC**,
- la aplicación de **class_weight = balanced** en el modelado,
- y la validación cruzada estratificada.

---

## Variables Disponibles

El dataset incluye:

- Variables numéricas:
  - ingresos, montos de crédito, edades, días de empleo, ratios financieros.
- Variables categóricas:
  - tipo de contrato, educación, estado civil, ocupación, tipo de vivienda.
- Variables con valores faltantes:
  - especialmente en datos históricos y de buró de crédito.

La presencia de múltiples variables categóricas justifica el uso de **OneHotEncoder**, mientras que los valores faltantes se manejan mediante imputación estadística.

---

## Múltiples Fuentes de Información

Además de la tabla principal, el proyecto utiliza múltiples tablas secundarias que contienen información histórica relevante:

- Historial de buró de crédito (`bureau`, `bureau_balance`)
- Solicitudes de crédito previas (`previous_application`)
- Historial de pagos (`installments_payments`)
- Créditos de consumo (`credit_card_balance`)
- Créditos POS (`POS_CASH_balance`)

Estas tablas no se utilizan directamente, sino que se agregan a nivel de cliente mediante estadísticas descriptivas (promedios, conteos, sumas), generando nuevas variables informativas para el modelado.

---

## Principales Desafíos Identificados

- **Desbalance severo de la variable objetivo**
- **Alta dimensionalidad** tras la integración de múltiples fuentes
- **Valores faltantes** en varias tablas
- **Variables categóricas de alta cardinalidad**

Estos desafíos guían las decisiones tomadas en las siguientes etapas del pipeline.

---

## Conclusión del EDA

El análisis exploratorio confirma que el problema de riesgo crediticio presenta características reales y complejas, lo que requiere:

- una preparación cuidadosa de los datos,
- ingeniería de características agregadas,
- modelos robustos al desbalance,
- y métricas de evaluación adecuadas al contexto del negocio.

Este entendimiento fundamenta las decisiones implementadas en las etapas posteriores del proyecto.
