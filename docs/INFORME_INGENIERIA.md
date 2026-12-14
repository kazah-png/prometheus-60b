# Informe de ingeniería: PROMETHEUS-60B v0.1.0 → v0.3.0

Fecha: 2026-12-11. Máquina de desarrollo: Windows 11, Intel i5-12400F (6C/12T,
AVX2/FMA/F16C, sin AVX-512), 32 GB de RAM, NVIDIA RTX 4060 de 8 GB (sm_89,
driver 610.88). Herramientas: Python 3.11, PyTorch 2.15 (CPU), MSVC 19.44,
CMake 4.5, Rust 1.98.

Etiquetas que se usan en todo el informe:

- **Medido**: salido de un comando o test de este repositorio en esa máquina.
- **Derivado**: aritmética sobre recuentos exactos y anchos de banda medidos.

No hay pesos del modelo de 60B entrenados. Por eso ninguna cifra del 60B es
una medición.

## 1. Resumen ejecutivo

El repositorio implementa de punta a punta:

- La arquitectura MoE dispersa de 60.465.563.664 parámetros totales y
  3.510.061.072 activos por token. El recuento se verifica de tres formas
  independientes.
- Un bucle de preentrenamiento con FSDP2 × paralelismo de expertos que funciona
  de verdad.
- Post-entrenamiento GRPO con recompensas verificables.
- Un runtime GGUF en C++20 con caché LRU de expertos en VRAM.
- Un orquestador agéntico en Rust con sandbox.

Toda la funcionalidad está probada a escala pequeña: 183 tests de Python, 187
comprobaciones de C++ y 31 tests de Rust, todos en verde.

## 2. Decisiones de diseño relevantes

1. **Corrección de la arquitectura.** Las dimensiones literales del encargo
   (64 expertos × 2.048) dan 80,03B totales y 9,32B activos, no 60B y 3,5B.
   - Mantuve todas las demás dimensiones y cambié solo la granularidad de los
     expertos: 312 × 320. El total escala con E·m y los activos con k·m, así
     que ese es el único parámetro que mueve los dos por separado.
   - La especificación literal se conserva como `SPEC_LITERAL`, con un test
     que fija su recuento.
2. **Balanceo sin pérdida auxiliar con error relativo.** La regla
   proporcional pasó a ser `γ·(E·carga − 1)`. Antes era `γ·(carga − 1/E)`, cuyo
   paso se encogía con 1/E y con E=12 y γ=1e-3 no hacía casi nada. Así γ queda
   en la misma escala que la regla de signo de DeepSeek-V3.
3. **CUDA sin toolchain.** El backend carga el driver y NVRTC en tiempo de
   ejecución y compila los kernels JIT. No hace falta nvcc para compilar, y si
   no hay GPU informa de que no está disponible.
4. **Disposición distribuida estilo torchtitan.** Malla `[dp_shard, ep]`:
   - expertos repartidos por EP y fragmentados con FSDP2 sobre `dp_shard`;
   - el resto, fragmentado sobre todo el mundo;
   - embedding y LM head como unidades FSDP propias.

## 3. Trabajo de esta sesión

### 3.1 Funcionalidad nueva

- **Bucle de preentrenamiento** (`prometheus/training/pretrain.py`):
  - batching determinista por rank, enmascarado de objetivos entre documentos
    y acumulación de gradiente;
  - bf16 (autocast en una GPU, `MixedPrecisionPolicy` en FSDP2) y
    checkpointing selectivo por capa;
  - recorte de la norma global, Muon/AdamW con warmup + coseno, y
    actualización sincronizada del sesgo del router;
  - métricas en JSONL y checkpoints por rank con reanudación bit a bit.
- **Paralelismo de expertos real**
  (`expert_parallel_forward` y `parallelize_model`):
  - all-to-all diferenciable, sin descarte de tokens;
  - corrección 1/ep de los gradientes de expertos y norma global consciente
    de EP;
  - Muon correcto con DTensor (Newton–Schulz sobre la matriz completa para
    shards 2-D y local para pilas de expertos).
- **Checkpointing selectivo por capa** en el modelo. Antes era todo o nada.
- **Modelo de memoria por rank** coherente con la disposición ejecutada.
  Incluye pico de all-gather, gradientes y logits.
- **Métrica `zero_variance_groups`** en GRPO.

### 3.2 Errores reales encontrados y corregidos (todos con test de regresión)

| error | efecto | corrección |
|---|---|---|
| `HybridMuonAdamW` guardaba `grad_clip` pero nunca recortaba | sin protección ante picos de gradiente | recorte de la norma global en `step()` (DTensor + EP) |
| fila de atención de padding con todo `-inf` | softmax daba NaN y `0·NaN` contaminaba todos los gradientes (NaN en el paso 2 del bucle EP) | cada consulta de padding se atiende a sí misma |
| padding de GRPO por grupo y no por lote | `torch.stack` fallaba si dos prompts tenían completions de distinta longitud | padding global |
| regla proporcional del sesgo escalada con 1/E | balanceo casi inoperante | error relativo al objetivo |
| `estimate_rank_memory` modelaba una disposición antigua | sobreestimaba los pesos por rank ×4 e ignoraba gradientes y logits | reescrito según `parallelize_model` |
| llamada directa a `experts._forward_bucketed` en EP | se saltaba el hook de FSDP2 y mezclaba DTensor con Tensor | llamada al módulo |
| campo privado sin usar en `engine.hpp` | warning en clang | accesor público documentado |

### 3.3 Rendimiento

- **Kernel GEMV Q4_0/Q8_0 en GPU.** Cada lane procesaba un bloque entero
  (stride de 18/34 bytes, lecturas sin coalescer). Ahora 4 lanes cooperan por
  bloque y `x` se lee con `float4`. Resultado: **31,6 → 228–235 GB/s** en la
  RTX 4060, ≈85 % del pico teórico (medido, 3 repeticiones). El error frente a
  la CPU es 2,7e-7.
- **Caída de tok/s en la CPU** (240 → 133) investigada. Con 1 hilo el
  resultado es igual que antes, y con varios hilos la misma configuración
  varía 77–176 tok/s. La causa es carga externa (~68 % de CPU en segundo
  plano), no una regresión: el pool de hilos se revisó y es correcto. Con menos
  carga se midieron 204–209 tok/s.

## 4. Verificación final (medida)

| suite | resultado |
|---|---|
| `scripts/verify_60b_math.py` | PASS |
| `pytest tests` | 183 passed (incluye CUDA y multiproceso) |
| C++ `prometheus-tests` | 187 comprobaciones, 0 fallos (con GPU) |
| CTest | 3/3 |
| Rust: fmt, clippy `-D warnings`, test | limpio; 27 + 4 tests |
| GitHub Actions (Ubuntu + Windows) | todo en verde. C++ con GCC, Clang y MSVC más CTest, y compilación cruzada para aarch64 (NEON). pytest: 182 pasados y 1 saltado en v0.1.0; 186 pasados y 1 saltado en v0.2.0 (CUDA; los runners no tienen GPU) en ambos sistemas. Rust: fmt, clippy y 27 + 4 tests en ambos |

Equivalencia distribuida: procesos gloo reales en CPU, comparados con una
referencia de un solo proceso.

| malla | Δ pérdida | Δ gradientes (rel.) | Δ parámetros tras Muon+AdamW (rel.) |
|---|---:|---:|---:|
| dp 2 × ep 1 | 0 | 0 | 1,5e-6 |
| dp 1 × ep 2 | 0 | 5,3e-7 | 1,6e-5 |
| dp 2 × ep 2 | 4,8e-7 | 5,5e-7 | 4,8e-5 |

Aprendizaje (medido, CPU):

- **Modelo tiny**: pérdida 6,26 → 0,47 en 60 pasos.
- **Bucle distribuido** (EP=2, bf16 FSDP2, y 2×2 con checkpointing): 6,25 →
  3,1–3,7 en 12 pasos, con todos los ranks de acuerdo.
- **Balanceo a los 150 pasos**: desviación de carga 0,112 sin balanceo, 0,051
  con γ=1e-3 y 0,029 con γ=1e-2, sin cambio en la pérdida.
- **GRPO** en una tarea verificable de juguete: recompensa media 0,03 → 0,99.

## 5. Conclusiones para el dimensionado (derivado)

- **Entrenamiento.** Un único nodo de 8×H100 no basta para entrenar todos los
  parámetros del 60B con esta disposición: hacen falta ≈121 GiB por GPU con
  secuencia de 8.192. Con 32 GPU son ≈57 GiB y con 64 GPU ≈46 GiB.
- **Contexto de 32k o más en entrenamiento.** Requiere paralelismo de contexto
  y entropía cruzada por bloques. Ninguno está implementado.
- **Inferencia local.**
  - Una RTX 4060 con 64 GB de RAM puede alojar el modelo en Q4_0. El techo
    teórico del diseño objetivo es ≈36 tok/s a 4k y ≈24 tok/s a 32k.
  - Con 32 GB de RAM, los 29,6 GiB de expertos no caben junto al sistema y
    habrá paginación desde el SSD.

## 6. Limitaciones reconocidas

- Sin pesos entrenados del 60B, sin benchmarks y sin mediciones de 60B.
- FSDP2/EP verificado solo con gloo en CPU (≤4 procesos). No se ha probado
  NCCL ni varios nodos.
- PP, TP y paralelismo de contexto están planificados pero no se ejecutan.
- El kernel Triton no se ha ejecutado (no hay wheel para Windows); su fallback
  en PyTorch está probado.
- El runtime ejecuta la atención y los expertos compartidos en la CPU. La GPU
  solo aloja la caché de expertos enrutados, aunque el planificador ya calcula
  el reparto objetivo.

## 7. Próximos pasos recomendados

1. Atención, expertos compartidos y KV en la GPU dentro del runtime.
2. Política de fallos de la caché de expertos: calcular los fallos en la CPU y
   admitir un experto en su segundo acceso.
3. Paralelismo de contexto y entropía cruzada por bloques, para la extensión a
   262k.
4. Offload a CPU del estado del optimizador, para poder hacer fine-tuning en
   un solo nodo.
5. Validación con NCCL en un nodo multi-GPU, comparando las cifras derivadas
   con mediciones reales.

## 8. Actualización v0.2.0 (2026-12-14)

Se completan dos puntos del roadmap. Los dos se han medido en la máquina de
desarrollo.

**Entropía cruzada por bloques con recomputación** (`LMHead`,
`loss_chunk_size`):

- Los logits `[tokens, vocab]` no llegan a materializarse.
- Pérdida y gradientes coinciden con la versión completa, también con
  FSDP2 × EP y checkpointing selectivo: la curva de pérdida del caso 2×2 es
  idéntica a la de antes hasta el cuarto decimal.
- Medido en el modelo debug (4 × 4.096 tokens, CPU): el pico de memoria baja
  de 24,8 a 17,5 GB.
- Derivado para el 60B con bloques de 2.048: los logits pasan de 9,3 a
  2,3 GiB por rank, así que el plan de 16 × H100 baja de 78,1 a 71,2 GiB y
  ahora cabe con margen. Con 32k tokens siguen haciendo falta 111 GiB por
  rank por las activaciones, de modo que el paralelismo de contexto sigue
  pendiente.

**Admisión "second-touch" en la caché de expertos** (`--admit second`):

- El primer fallo se calcula en la CPU y solo se anota la clave en una lista
  fantasma acotada. El segundo fallo admite el experto en la caché.
- Medido en el modelo debug con 8 MiB de caché en VRAM (contadores
  deterministas):

| | always | second |
|---|---:|---:|
| subidas por PCIe | 400,1 MiB | 180,6 MiB |
| expulsiones | 1.653 | 728 |
| tasa de aciertos | 34,1 % | 39,1 % |

- Con 32 MiB, donde todo cabe, solo añade un calentamiento: 117 ejecuciones
  en CPU y la tasa de aciertos pasa del 95,4 % al 91,0 %.
- Los tok/s del modelo debug oscilan entre 88 y 137 con ambas políticas, por
  la sobrecarga de lanzamiento y la carga de fondo. No se afirma ninguna
  mejora de velocidad.
- Los logits son idénticos bit a bit con las dos políticas.

**Verificación**:

- C++: 206 comprobaciones, 0 fallos (antes 187).
- Python: suite completa en verde, con 4 tests nuevos de entropía cruzada por
  bloques y el caso multiproceso 2×2 ejecutándola.

## 9. Actualización v0.3.0 (2026-12-14): paralelismo de contexto

Se completa el segundo punto del roadmap. Hasta ahora, con 32k tokens las
activaciones exigían 111 GiB por GPU incluso con 64 GPUs. El paralelismo de
contexto (CP) reparte cada secuencia entre `cp` ranks.

**Diseño** (`prometheus/training/context_parallel.py`). Es el CP por
all-gather descrito en *The Llama 3 Herd of Models*, no ring attention:

- La secuencia se corta en `2·cp` trozos y el rank `c` se queda con los trozos
  `c` y `2cp−1−c`. Con máscara causal, cada rank hace exactamente el mismo
  trabajo de atención (test `cp_causal_work`). Un reparto contiguo daría al
  último rank unas `2cp−1` veces el trabajo del primero.
- Cada capa calcula Q/K/V solo para sus tokens, aplica RoPE con las
  posiciones *globales* y hace all-gather de K y V en el grupo `cp`. El
  backward es un all-reduce del gradiente reunido, del que cada rank se queda
  con su trozo.
- Las claves llegan en orden rank-major, no en orden de secuencia. Como la
  atención es invariante a permutar las claves junto con la máscara, basta
  con construir la máscara de documentos `[B, 1, T/cp, T]` a partir de las
  posiciones globales.
- Los objetivos se desplazan antes de repartir (`labels_shifted=True`).
  `cp_scaled_loss` escala la pérdida de cada rank para que la media de FSDP
  sobre el mundo coincida con el gradiente sin repartir. Un rank sin
  objetivos válidos aporta 0, no NaN.
- `parallelize_model` construye la malla `[dp_shard, cp, ep]`, con los
  expertos repartidos por FSDP sobre `dp_shard·cp`. El bucle acepta `--cp`.

**Verificación** (medida; gloo en CPU, modelo tiny, filas empaquetadas con
varios documentos y relleno):

| malla dp × cp × ep | pérdida | gradientes (máx. rel.) | parámetros tras un paso |
|---|---:|---:|---:|
| 1 × 2 × 1 | 4,8e-7 | 9,8e-7 | 4,1e-5 |
| 2 × 2 × 1 | 9,5e-7 | 6,3e-7 | 4,8e-6 |
| 1 × 2 × 2 | 9,5e-7 | 5,8e-7 | 6,9e-6 |
| 1 × 4 × 1 | 4,8e-7 | 6,5e-7 | 3,6e-5 |

- El bucle de entrenamiento con `cp = 2` reproduce la pérdida por paso del
  proceso único hasta el quinto decimal.
- Con `cp 2 × ep 2` y checkpointing selectivo (la recomputación repite el
  all-gather de K/V y el all-to-all de tokens), todos los ranks coinciden y la
  pérdida baja de 6,25 a 3,70 en 12 pasos.
- Python: 205 tests pasan (antes 187), 18 de ellos nuevos de CP.

**Dimensionado del 60B** (derivado de `estimate_rank_memory`, GiB por GPU):

| contexto | malla dp × cp × ep | total |
|---|---|---:|
| 32k | 8 × 1 × 8 (64 GPUs) | 111,3 |
| 32k | 2 × 4 × 8 (64 GPUs) | 45,3 |
| 262k | 1 × 16 × 8 (128 GPUs) | 106,0 |
| 262k | 1 × 32 × 8 (256 GPUs) | 79,3 |

- La etapa de 32k cabe en 64 × 80 GB con `cp = 4`.
- A 262k aparece el límite propio de este diseño: cada capa guarda el K/V
  reunido de toda la secuencia para el backward, 48 GiB por GPU, y esa
  cantidad no baja al subir `cp`. Para 262k hará falta recomputar ese K/V en
  el backward o usar ring attention. Queda como siguiente punto del roadmap.

**Otros cambios**:

- La atención con máscara aditiva explícita pasa por
  `scaled_dot_product_attention` (kernels eficientes en GPU) en lugar del
  camino eager en fp32. La suite completa sigue en verde.
- Las figuras son deterministas (`svg.hashsalt` fijo), de modo que regenerarlas
  sin cambios en los datos no produce diffs.
- Hay una figura nueva, `context_parallel_memory`, en el README.
- Limitación reconocida: la máscara de documentos es un tensor denso fp32
  (1 GiB por fila a 32k con `cp = 4`). Las máscaras dentro del kernel
  (FlexAttention) no están implementadas.
