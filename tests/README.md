# Pruebas del proyecto (`tests/`)

Suites de pruebas automáticas, unitarias y de integración del proyecto: **`test_environment.py`** (CUDA real) + **41 módulos `unittest`** (`271` casos formales) en `tests/`, junto con **8 suites pedagógicas** (`96` casos) en `understanding/` y los tests C99 standalone en [`c_imp/tests/test_runtime.c`](../c_imp/tests/test_runtime.c) y [`c_imp/tests/test_streaming.c`](../c_imp/tests/test_streaming.c).

---

## Comandos de ejecución (PowerShell desde carpeta `code/`)

```powershell
# 1. Verificación del entorno y aceleración CUDA real
.\.venv\Scripts\python.exe tests/test_environment.py

# 2. Pruebas de preprocesamiento (letterboxing, máscaras e inversión)
.\.venv\Scripts\python.exe -m unittest tests/test_preprocessing.py
.\.venv\Scripts\python.exe -m unittest tests/test_kolektorsdd2.py

# 3. Pruebas de exportación CSV (esquema tabular, streaming y atomicidad)
.\.venv\Scripts\python.exe -m unittest tests/test_csv_export.py
.\.venv\Scripts\python.exe -m unittest tests/test_kolektorsdd2_csv_export.py

# 4. Pruebas de mapas de entropía, kernel C99 y características regionales (x85)
.\.venv\Scripts\python.exe -m unittest tests/test_entropy_maps.py
.\.venv\Scripts\python.exe -m unittest tests/test_native_entropy.py
.\.venv\Scripts\python.exe -m unittest tests/test_entropy_csv.py

# 5. Pruebas de anexado de asimetrías de entropía (x85 -> x94)
.\.venv\Scripts\python.exe -m unittest tests/test_asymmetry_maps.py
.\.venv\Scripts\python.exe -m unittest tests/test_asymmetry_csv.py

# 6. Pruebas de clasificación supervisada, ablación y explicabilidad (x94)
.\.venv\Scripts\python.exe -m unittest tests/test_descriptor_classifier.py

# 7. Pruebas de redes convolucionales ligeras (CNNs) y comparación
.\.venv\Scripts\python.exe -m unittest tests/test_cnn_architectures.py
.\.venv\Scripts\python.exe -m unittest tests/test_cnn_config.py
.\.venv\Scripts\python.exe -m unittest tests/test_cnn_data.py
.\.venv\Scripts\python.exe -m unittest tests/test_cnn_train.py
.\.venv\Scripts\python.exe -m unittest tests/test_cnn_evaluate.py
.\.venv\Scripts\python.exe -m unittest tests/test_cnn_cli.py

# 8. Pruebas de comparación 100 % CPU justa y profiling científico (task_08 / task_10)
.\.venv\Scripts\python.exe -m unittest tests/test_profiling_config.py
.\.venv\Scripts\python.exe -m unittest tests/test_profiling_timing.py
.\.venv\Scripts\python.exe -m unittest tests/test_profiling_descriptor_stages.py
.\.venv\Scripts\python.exe -m unittest tests/test_profiling_classifier.py
.\.venv\Scripts\python.exe -m unittest tests/test_profiling_cnn_layers.py
.\.venv\Scripts\python.exe -m unittest tests/test_benchmark_cpu_fair_cli.py

# 9. Pruebas pedagógicas de laboratorios locales
.\.venv\Scripts\python.exe understanding/03_entropy_benchmark/test_entropy.py
.\.venv\Scripts\python.exe understanding/04_lightweight_cnns/tests/test_models.py
.\.venv\Scripts\python.exe understanding/05_symmetry_features/tests/test_symmetry_features.py
.\.venv\Scripts\python.exe understanding/06_entropy_pyramid_descriptor/tests/test_descriptor.py
$env:PYTHONPATH = (Get-Location).Path; .\.venv\Scripts\python.exe understanding/07_descriptor_behavior/tests/test_behavior_helpers.py
.\.venv\Scripts\python.exe understanding/07_entropy_maps_vectorized/explain_entropy_maps.py
.\.venv\Scripts\python.exe understanding/13_entropy_maps_optimization/tests/test_entropy_variants.py
.\.venv\Scripts\python.exe -m unittest understanding/14_ml_classifiers_mcu/tests/test_ml_classifiers_mcu.py -v

# 10. Pruebas de exportación C99, punto fijo Q15, paridad y visualización (task_11)
.\.venv\Scripts\python.exe -m unittest understanding/15_c_migration_fixed_point/tests/test_c_migration_fixed_point.py -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_c_*.py" -v

# 11. Pruebas del banco de pruebas en microcontrolador (task_12: protocolo, sesión mock, cabida, CLI y clean)
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_hw_*.py" -v

# 12. Pruebas de controles de rigor científico y pares handcrafted (Var94/Std94/Sobel94)
.\.venv\Scripts\python.exe -m unittest tests/test_handcrafted_peers.py tests/test_rigor_tabular.py tests/test_rigor_cnn.py -v
```

---

## Inventario de suites de pruebas

| Suite | Ámbito / Qué demuestra | Requisitos / Notas |
|---|---|---|
| `test_environment.py` | Imports, asignación/transferencia CUDA, matmul GPU y forward de red mínima | Entorno local y GPU NVIDIA (Pascal/GTX 1050); falla sin CUDA real |
| `test_preprocessing.py` | Letterbox centrado, conversión a grises, preservación binaria de máscaras (`{0, 255}`), inversión y orquestación CLI | Cobertura integral de `src/preprocessing/mvtec_ad.py` |
| `test_kolektorsdd2.py` | Emparejamiento `_GT`, descarte de huérfanos/copias, clasificación binaria, letterbox 128x128, grises, inversión y CLI | Cobertura integral de `src/preprocessing/kolektorsdd2.py` |
| `test_csv_export.py` | Lectura de TOML, nombres de columnas (16391 cols), aplanado row-major, streaming temporal seguro, conteos y CLI | Cobertura integral de `src/datasets/mvtec_ad_csv.py` |
| `test_kolektorsdd2_csv_export.py` | Lectura de TOML, nombres de columnas (16389 cols), aplanado row-major, streaming temporal seguro, conteos y CLI | Cobertura integral de `src/datasets/kolektorsdd2_csv.py` |
| `test_entropy_maps.py` | Validación de niveles/bins, cotas $[0, 1]$, determinismo, partición espacial, paridad exacta entre los 5 backends (`numpy_baseline`, `numpy_finest_pyramid`, `numpy_fused_entropy`, `c_single_pass`, `auto`) y oráculo `06` ($< 10^{-12}$) | Cobertura matemática de `src/features/entropy_maps.py` |
| `test_native_entropy.py` | Carga `native_entropy.toml`, verificación estructural (anidamiento, $g \le 16$, $B \le 256$), ausencia de DLL y paridad C99 vs oráculo ($< 10^{-12}$) | Cobertura de `src/features/native_entropy.py` y `entropy_pyramid.dll` |
| `test_entropy_csv.py` | Carga TOML, validación de cabecera, preservación de metadatos, `--backend`, escritura atómica `.tmp`, sidecar y CLI | Cobertura integral de `src/features/entropy_csv.py` y CLI |
| `test_asymmetry_maps.py` | Validación de escalas/tipos, cotas $[0, 1]$, invariancia simétrica, desigualdades triangulares y paridad con oráculo `05` ($< 10^{-12}$) | Cobertura matemática de `src/features/asymmetry_maps.py` |
| `test_asymmetry_csv.py` | Carga TOML, validación de cabecera, copia byte a byte de metadatos, atomicidad `.tmp`, sidecar y CLI | Cobertura integral de `src/features/asymmetry_csv.py` y CLI |
| `test_descriptor_classifier.py` | Carga TOML, exclusión de `ground_truth`, partición `presplit` vs `stratified` sin mutar CSVs, RF, k-NN, DT, LR y núcleo plegado `lr_dot` (`LinearDotCoreClassifier`), ablación `x85/x9/x94`, explicabilidad 2D y CLI | Cobertura integral de `src/models/` y `experiments/evaluate_descriptors.py` |
| `test_cnn_architectures.py` | Verificación exacta de parámetros en 7 CNNs, salida `[B, 2]`, resolución multiescala (32/64/128) y backward | Cobertura de `src/models/cnn/architectures/` |
| `test_cnn_config.py` | Carga TOML de KolektorSDD2 y MVTec-AD, validación de claves requeridas y resolución dinámica de rutas | Cobertura de `src/models/cnn/config.py` |
| `test_cnn_data.py` | Ingesta directa de PNGs, exclusión de `ground_truth`, paridad de split con baseline y validación de 128x128 | Cobertura de `src/models/cnn/data.py` |
| `test_cnn_train.py` | Smoke test de entrenamiento (convergencia de pérdida), determinismo de semillas y early stopping | Cobertura de `src/models/cnn/train.py` |
| `test_cnn_evaluate.py` | Cálculo de métricas compatibles con `ClassificationMetrics` (Acc, BalAcc, F1, ROC, PR) y probabilidades | Cobertura de `src/models/cnn/evaluate.py` |
| `test_cnn_cli.py` | Validación CLI dry-run para ambos datasets, manejo de errores y reporte comparativo aislado en `TemporaryDirectory` | Cobertura de `experiments/evaluate_cnn.py` y `compare_baseline_vs_cnn.py` |
| `test_profiling_config.py` | Carga TOML de profiling, validación fail-fast ante claves faltantes/dispositivo `cuda`/`entropy_backend` inválido, resolución dinámica de rutas y listado de objetos | Cobertura de `src/profiling/config.py` |
| `test_profiling_timing.py` | Mediana/IQR/p95/IC95% con datos conocidos, medición no negativa, restauración garantizada de `gc` y pinning de hilos (`torch`/`threadpoolctl`) | Cobertura de `src/profiling/timing.py` |
| `test_profiling_descriptor_stages.py` | Equivalencia numérica exacta ($< 10^{-12}$) por etapas en backends base, NumPy piramidal y C99 frente a `src/features/`, suma porcentual $\approx 100\,\%$, forma `[N, 94]` y escalabilidad | Cobertura de `src/profiling/descriptor_stages.py` |
| `test_profiling_classifier.py` | Paridad numérica, conteo real de parámetros (`scaler_params=0`), FLOPs/MACs analíticos y profiling de `lr_dot` frente a `lr` sklearn | Cobertura de `src/profiling/classifier_profile.py` |
| `test_profiling_cnn_layers.py` | Reporte completo de módulos hoja en CNN sintética en CPU sin CUDA, overhead de *hooks* acotado, `torch.profiler` ATen y *cold start* | Cobertura de `src/profiling/cnn_layers.py` |
| `test_benchmark_cpu_fair_cli.py` | Ejecución `--dry-run` de Fase A/B (código `0`), imposición estricta de `device=cpu`, rechazo fail-fast de `--device cuda` y errores por checkpoints faltantes | Cobertura CLI de `benchmark_cpu_fair.py` y `profile_pipelines.py` |
| `test_c_export_*.py` (`config`, `fixed_point`, `luts`, `linear`, `cnn_graph`, `visualize`) y `test_c_pipeline_parity.py` | Carga TOML C99 + `[c_imp.visualization]`, redondeo Q15, LUTs Shannon, clasificadores plegados (`lr_dot`, `mlp_16_dot`), grafo/cuantización CNN, paridad E2E MSVC C99-vs-Python y renderizado de figuras/tablas resumen | Cobertura formal de `src/c_export/`, `src/models/mlp_dot.py` y `experiments/*_c_pipeline.py` en `TemporaryDirectory` |
| `test_hw_*.py` (`config`, `protocol`, `session`, `cli`, `fit`, `visualize`) y `c_imp/tests/test_streaming.c` | Carga `boards.toml` (incl. `esp32c3`) / `secrets.toml` / `hw_test.toml`, CRC-16/CCITT-FALSE (`"123456789" -> 0x29B1`), framing binario con ruido/fragmentación, `MockMcuTransport` E2E (`HELLO -> CHUNK_DATA -> RESULT_VECT`), paridad exacta entre `cimp_extract_x94_q15` y `CIMP_DescStream` por strips (`1, 2, 4, 8, 16` filas, `sizeof <= 1200 B`), matriz de cabida, renderizado MDPI de las 5 figuras MCU y CLI (`boards`, `images`, `build --dry-run`, `send --dry-run`, `report`, `clean`) | Cobertura formal de `src/hw_test/`, `experiments/hw_test.py`, `experiments/visualize_hw_test.py` y streaming C99 sin requerir MCU físico conectado |
| `test_handcrafted_peers.py`, `test_rigor_tabular.py`, `test_rigor_cnn.py` | Validación exacta $D_2 / C_4 / Z_2$ y paridad `Q15` de `var94`/`std94`/`sobel94`/`sobel_l2_94`, paridad de splits `85/15` con `load_cnn_partition`, referencia one-class MVTec, guarda `val_f1_guarded`, normalización ImageNet de `PretrainedMobileNetV3` y `PolarityAugmentedDataset` (`I -> -I`) | Cobertura formal de `src/features/handcrafted_peers.py`, `src/models/{handcrafted_peers_eval,rigor_tabular,rigor_cnn}.py` y CLIs `experiments/evaluate_{handcrafted_peers,tabular_controls,cnn_controls}.py` |
| `test_sci_plots.py`, `test_visualize_methodology.py`, `test_generate_paper_report.py` | Estilo MDPI (`Agg`/Type-42/repulsión de etiquetas Pareto), generación CLI `visualize_methodology` y ensamblado TOML/dry-run/overwrite de `results/FINAL_PAPER_REPORT.md` | Cobertura formal de `src/visualization/sci_plots.py`, `experiments/visualize_methodology.py` y `experiments/generate_paper_report.py` |
| `03/test_entropy.py` | 5 tests: formulaciones Shannon E1–E5, cotas, LUTs y rankings | Utiliza artefactos cacheados de 01 |
| `04/tests/test_models.py` | 8 tests: shapes, backward/Adam, parámetros y capas depthwise en 7 CNNs | CPU obligatorio, CUDA probado en hardware compatible |
| `05/tests/test_symmetry_features.py` | 20 tests: simetrías LR/TB/R180, desigualdades y rangos de asimetría | Verificación matemática de residuos espaciales |
| `06/tests/test_descriptor.py` | 25 tests: vector canónico x94, pirámide espacial 1/2/4/8 e inmutabilidad | Valida esquema `x94-v1` |
| `07/tests/test_behavior_helpers.py` | 15 tests: respuesta de x94 ante ruido, desenfoque, contraste y defectos sintéticos | Caracterización de límites y sensibilidad (invocar con `PYTHONPATH` en `code/`) |
| `13/tests/test_entropy_variants.py` | 13 tests: paridad numérica `V0–V3` ($\le 10^{-12}$), pirámides anidadas, `bins` arbitrarios y C99 zero-alloc | Valida `numpy_finest_pyramid`, `numpy_fused_entropy` y `entropy_pyramid.dll` |
| `14/tests/test_ml_classifiers_mcu.py` | 6 tests: paridad algebraica `float64/float32/C99`, determinismo de MLPs, contabilidad exacta de Flash/MAC y borde L1 `nnz=0` | Valida clasificadores plegados (`ml_classifiers_mcu`) y `mcu_classifiers.c` sin tocar `src/` |
| `15/tests/test_c_migration_fixed_point.py` | 4 tests: saturación/redondeo `Q15`, cotas de error de los 3 modos de LUT Shannon, plegado analítico `Conv2d + BatchNorm2d` y recuantización con acumuladores `int64_t` | Valida fundamentos numéricos pre-C en `15_c_migration_fixed_point/` |
