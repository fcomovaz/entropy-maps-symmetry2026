# RESUME.md — project state for any agent

- **Last reviewed:** 2026-12-07
- **Provisional project name:** *Entropy-Aware Region Selection for Efficient Embedded Vision* (`2026-10-Symmetry-Entropy`)
- **Repository root:** `code/` (`D:\Publications\2026-10-Symmetry-Entropy\code`)

Read [AGENTS.md](AGENTS.md) first: it holds the binding operating rules (Windows 10, PowerShell, Python 3.11, venv at `.venv`, PyTorch `cu126`, no global installs, no TensorFlow, TOML-only configuration, scientific-integrity and performance-fairness rules). Then read [README.md](README.md) (environment setup, verification, and full end-to-end reproduction commands), [HYPOTHESIS.md](HYPOTHESIS.md) (current hypothesis verdicts and pre-MCU Python vs. C99 vs. CNNs synthesis), and [understanding/README.md](understanding/README.md) (pedagogical lab map).

---

## 1. Research goal

Classify defects/errors in industrial images using compact hand-crafted entropy and spatial-asymmetry descriptors ($\mathbf{x}_{94}$) as a lightweight alternative (or complement) to CNNs, aiming toward efficient region selection and embedded execution on microcontrollers (MCUs).

Core claim evaluated: describing images / selecting informative regions via multiscale Shannon entropy + spatial asymmetry can match or beat lightweight CNNs on structural defects at orders-of-magnitude lower parameter count and CPU latency, while quantifying where spatial-resolution limits require finer grids or CNNs.

---

## 2. Current state in one paragraph

Fifteen pedagogical laboratories exist under `understanding/` (`01`–`15`, plus `07_entropy_maps_vectorized/`). Labs `01`–`04` cover primitives (patch partitioning, histograms, Shannon entropy benchmarks, and 7 lightweight CNNs). Labs `05`–`07` define and stress-test the canonical 94-feature descriptor `image -> x94` (`schema x94-v1`: 85 multiscale entropies + 9 spatial asymmetry residuals across 279 synthetic scenes). Labs `08`–`12` validate dataset standardization, pixel CSV round-trips, spatial visualizations, and stage/layer CPU bottlenecks, Lab `13` proves single-pass bottom-up histogram summation and Shannon LUTs in pure NumPy (`9.40x`) and heap-free C99 (`92.65x`, `0.024 ms` for `x85`), Lab `14` benchmarks MCU-portable folded C99 classifiers (`mlp_16_dot`, `mlp_16_skip_dot`, `mlp_32_16_dot`, `lr_l1_dot`, `lda_shrink_dot`, `lsvc_dot`, `gnb_quad`, `dt_core`, `gbdt_tiny_core`) against unmodified `src/` baselines (`lr_dot`, `dt`, `rf`), and Lab `15` (`15_c_migration_fixed_point/`) validates `Qm.n` arithmetic, compact Shannon LUT modes (`log2_mantissa` 514 B), analytical Conv+BN folding, and `int64_t` accumulators prior to portable C99 codegen. Formal production modules live in `src/` (`preprocessing/`, `datasets/`, `features/` with 5 entropy backends + `handcrafted_peers.py`, `models/` with `dt`, `knn`, `lr`, folded `lr_dot`, `mlp_16_dot`, `rf`, 7 CNNs, `rigor_tabular.py`, `rigor_cnn.py`, and `handcrafted_peers_eval.py`, `profiling/`, `c_export/` incl. `peer_verification.py`, `hw_test/`, and `visualization/` MDPI 300-DPI helpers). CLI entry points in `experiments/` cover both the canonical `seed=42` pipeline (orchestrated end-to-end by `reproduce_paper_pipeline.ps1`, plus `notebooks/Entropy_Maps_Full_Run.ipynb`) and the post-review rigor & peer verification suites (`configs/rigor/`, `results/rigor/{tabular,cnn,peers,supplements,q2_controls}/`: 3-seed `42..44` evaluations, `val_f1_guarded` threshold guard, ImageNet-pretrained `MobileNetV3-Small`, INT8 PTQ, matched-grid handcrafted peers `Var94`/`Std94`/`Sobel94`/`SobelL2_94`, `16x16` finer-grid ablation `x353`, C99 Q15 peer kernels in `c_imp/peers/`, live MCU runs on `ESP32-C3` `COM8` + `ultra_tiny_64x64`, and updated `../paper-v2/figures/`). Automated verification comprises **367 Python tests + real CUDA environment check + standalone C99 runtime & streaming checks** (`271` formal tests across `41` `unittest` modules in `tests/` + `96` lab tests across 8 suites in `understanding/`, plus `c_imp/tests/test_runtime.c` and `c_imp/tests/test_streaming.c`).

---

## 3. Repository layout (relative to `code/`)

```text
code/
├── AGENTS.md                        binding engineering & scientific rules (read first)
├── README.md                        environment, CUDA check, end-to-end reproduction CLI & replay guide
├── HYPOTHESIS.md                    verified hypothesis verdicts & Python vs. C99 pre-MCU synthesis
├── RESUME.md                        this file (project architecture & state summary)
├── reproduce_paper_pipeline.ps1     sequential collaborator script (commented Sec. 0 + active Sec. 1-7)
├── requirements.txt                 pinned Python dependencies (install cu126 torch/torchvision first)
├── .gitignore                       excludes data/, heavy results/*, .venv/, native build artifacts, memory/
├── configs/                         declarative TOML configs (no hardcoded defaults in src/)
│   ├── base.toml                    dataset roots, object lists, splits, CSV paths
│   ├── logging.py                   centralized rotating logging setup
│   ├── features/native_entropy.toml MSVC C99 DLL build flags & paths
│   ├── optimization/entropy_maps.toml Lab 13 benchmark & sweep configuration
│   ├── reporting/paper_report.toml  canonical FINAL_PAPER_REPORT.md inputs & settings
│   ├── visualization/methodology.toml, hw_test.toml MDPI methodology & embedded MCU figure configs
│   ├── c_imp/                         kolektorsdd2.toml, mvtec_ad.toml (ESP32-CAM budgets, Q15/LUT/parity & visualization)
│   ├── hw_test/                       boards.toml (nano, uno, nodemcu, esp32cam, esp32c3), secrets.example.toml
│   ├── rigor/                         tabular_controls.toml, cnn_controls.toml, handcrafted_peers.toml, supplements.toml
│   ├── understanding/                 ml_classifiers_mcu.toml (Lab 14), c_migration_fixed_point.toml (Lab 15)
│   ├── preprocessing/               mvtec_ad.toml, kolektorsdd2.toml
│   ├── csv/                         mvtec_ad.toml (16391 cols), kolektorsdd2.toml (16389 cols)
│   ├── entropy/                     mvtec_ad.toml, kolektorsdd2.toml (x85 + backend selection)
│   ├── asymmetry/                   mvtec_ad.toml, kolektorsdd2.toml (x85 -> x94)
│   ├── classification/              mvtec_ad.toml, kolektorsdd2.toml (dt, knn, lr, lr_dot, mlp_16_dot, rf)
│   ├── cnn/                         mvtec_ad.toml, kolektorsdd2.toml, colab.toml (7 CNNs, AdamW, val_f1)
│   └── profiling/                   mvtec_ad.toml, kolektorsdd2.toml (100% CPU-fair & deep profiling)
├── src/                             formal reusable pipeline modules
│   ├── preprocessing/               letterbox.py, mvtec_ad.py, kolektorsdd2.py
│   ├── datasets/                    mvtec_ad_csv.py, kolektorsdd2_csv.py
│   ├── features/
│   │   ├── entropy_maps.py          5 backends (auto, c_single_pass, numpy_finest_pyramid, numpy_fused_entropy, numpy_baseline)
│   │   ├── native_entropy.py        ctypes wrapper & zero-alloc NativeEntropyPlan
│   │   ├── build_native.py          MSVC C99 DLL builder -> src/features/native/build/entropy_pyramid.dll
│   │   ├── native/                  entropy_pyramid.h, entropy_pyramid.c (pure C99, stack-only on B=1)
│   │   ├── entropy_csv.py           streaming CSV extractor for x85 entropy maps
│   │   ├── asymmetry_maps.py        2D reconstruction & 9 spatial asymmetry residuals (LR, TB, R180)
│   │   ├── asymmetry_csv.py         streaming CSV appender (x85 -> x94, schema x94-v1)
│   │   └── handcrafted_peers.py     matched-grid Var94, Std94, Sobel94, SobelL2_94 (f64 + Q15)
│   ├── models/
│   │   ├── descriptor_classifier.py dt, knn, lr, LinearDotCoreClassifier (lr_dot), mlp_16_dot, rf, ablation, explainability
│   │   ├── mlp_dot.py               MlpDotCoreClassifier (promoted from Lab 14)
│   │   ├── handcrafted_peers_eval.py, rigor_tabular.py, rigor_cnn.py (3-seed, val_f1_guarded, MobileNetV3 ImageNet, one-class & peers)
│   │   ├── classification_plots.py  CM+ROC/PR, ablation, importance breakdown, 2D heatmaps
│   │   └── cnn/                     architectures/ (7 CNNs + common/registry), config.py, data.py, train.py, evaluate.py, benchmark.py, report.py
│   ├── profiling/                   config.py, timing.py, environment.py, descriptor_stages.py, classifier_profile.py, cnn_layers.py, report.py
│   ├── c_export/                    config, fixed_point, c_writer, luts, descriptor_reference, test_vectors, linear_export, cnn_{graph,quantize,codegen}, memory_plan, toolchain, build_c, parity, peer_verification, visualize_{data,plots}
│   ├── hw_test/                     config, protocol, transport, images, firmware, session, report, fit_report
│   └── visualization/               sci_plots.py (MDPI 300-DPI, Type-42 font, collision-free Pareto label placement)
├── c_imp/                           portable zero-malloc C99 desktop/MCU pipeline (f32 + q15 + streaming Q15)
│   ├── runtime/                     cimp_fixed_point.h, cimp_tensor.h, cimp_platform.{h,c}, cimp_descriptor.{h,c}, infra_{sklearn,pytorch}.{h,c}, cimp_pipeline.{h,c}
│   ├── app/desktop_main.c           desktop parity & timing CLI
│   ├── tests/                       test_runtime.c, test_streaming.c (standalone C99 unit & streaming tests)
│   ├── peers/                       cimp_peers.{h,c}, peer_bench_main.c (Var94/Std94/Sobel94 Q15 streaming & MSVC bench)
│   └── generated/                   auto-generated headers, golden CSVs & CNN sources (generated/ & build/ gitignored)
├── hw_test/                         PC -> MCU -> PC test bench (README.md, img2send/, firmware/{common,hw_avr,hw_esp8266,hw_esp32}/)
├── experiments/                     CLI entry points (`python -m experiments.<name>`)
│   ├── preprocess_{mvtec_ad,kolektorsdd2}.py
│   ├── export_{mvtec_ad,kolektorsdd2}_csv.py
│   ├── export_entropy_maps.py
│   ├── append_asymmetry_features.py
│   ├── evaluate_descriptors.py
│   ├── evaluate_cnn.py
│   ├── benchmark_cpu_fair.py        Phase A: 100% CPU-fair ML vs. CNN benchmark (--entropy-backend)
│   ├── profile_pipelines.py         Phase B: stage/layer/ATen/Mann-Whitney U & ablation profiling
│   ├── export_c_pipeline.py         C99 LUT/vector/classifier/CNN codegen & test vector export
│   ├── verify_c_pipeline.py         MSVC compile + Python-vs-C bit-exact parity & desktop timing
│   ├── visualize_c_pipeline.py      6 diagnostic PNG figures & readable summary CSV/Markdown reports
│   ├── visualize_methodology.py     MDPI 300-DPI x94 walkthrough & polarity-invariance verification plots
│   ├── generate_paper_report.py     Aggregates all fresh CSV/JSON/TOML outputs into results/FINAL_PAPER_REPORT.md
│   ├── hw_test.py                   MCU test bench CLI (boards, images, build, flash, send, bench, report, clean)
│   ├── visualize_hw_test.py         MDPI 300-DPI cross-board & per-MCU figures (results/hw_test/figures/)
│   ├── evaluate_{tabular_controls,cnn_controls,rigor_supplements,handcrafted_peers}.py, verify_peer_c99.py, bench_peers_hw.py
│   ├── eval_{kolektor_padding_control,p1a_pareto_sweep,q2_cnn_tuned,q2_cpu_controls,q2_round2_cpu,q2_round2_gpu,q2_round3_cpu}.py
│   ├── run_ultratiny64_live_esp32.py, generate_paper_v2_figures.py
│   └── compare_baseline_vs_cnn.py   legacy mixed-device generator (deprecated for CPU latency claims)
├── notebooks/
│   └── Entropy_Maps_Full_Run.ipynb  full Colab execution notebook (from preprocessed datasets)
├── tests/                           42 test files: test_environment.py (CUDA) + 41 unittest modules (271 cases)
│   ├── test_{preprocessing,kolektorsdd2,csv_export,kolektorsdd2_csv_export}.py
│   ├── test_{entropy_maps,native_entropy,entropy_csv,asymmetry_maps,asymmetry_csv,descriptor_classifier}.py
│   ├── test_cnn_{architectures,config,data,train,evaluate,cli}.py
│   ├── test_profiling_{config,timing,descriptor_stages,classifier,cnn_layers}.py, test_benchmark_cpu_fair_cli.py
│   ├── test_c_export_{config,fixed_point,luts,linear,cnn_graph,visualize}.py, test_c_pipeline_parity.py
│   ├── test_hw_{config,protocol,session,cli,fit,visualize}.py
│   ├── test_{handcrafted_peers,rigor_cnn,rigor_tabular}.py
│   └── test_{sci_plots,visualize_methodology,generate_paper_report}.py
├── data/                            raw/, preprocessed/, csv/ (datasets gitignored; .gitkeep & README.md tracked)
├── results/                         FINAL_PAPER_REPORT.md, methodology/, environment_debug.md, classification/, cnn/, comparison_cpu/, profiling/, rigor/, c_imp/README.md, hw_test/README.md (heavy outputs gitignored), comparison/ (deprecated)
├── memory/                          NotebookLM README exporter (export_readmes.ps1, run_canonical_experiments.ps1, archive_and_reset.ps1)
├── tasks/                           historical planning specifications (task_01..task_12, task_12_review, review_01)
└── understanding/                   15 pedagogical laboratories (`01`..`15`) + `07_entropy_maps_vectorized/`
```

---

## 4. Dependency graph (imports)

```text
Understanding laboratories:
  01_patch_partition  --data-->  02_histogram_benchmark, 03_entropy_benchmark
  03_entropy_benchmark.e1  --->  05_symmetry_features, 06_entropy_pyramid_descriptor
  05_symmetry_features     --->  06_entropy_pyramid_descriptor
  06_entropy_pyramid       --->  07_descriptor_behavior (via importlib)
  04_lightweight_cnns      (standalone; shares 7 architectures design with src/models/cnn)
  08..11                   (QA verification scripts over data/preprocessed/ and data/csv/)
  12_profiling_stages      --->  src.features, src.models.cnn
  13_entropy_maps_opt      --->  src.features, src.models
  14_ml_classifiers_mcu    --->  src.models.descriptor_classifier, src.profiling, src.features.build_native (read-only over src/)
  15_c_migration_fixed_pt  --->  src.features, src.models.{descriptor_classifier, cnn} (read-only pre-C99 numerical study)

Formal pipeline (`src/`, `experiments/` & `c_imp/`):
  src.preprocessing.letterbox             --->  src.preprocessing.{mvtec_ad, kolektorsdd2}
  src.datasets.mvtec_ad_csv               --->  src.datasets.kolektorsdd2_csv
  src.features.native_entropy             --->  src.features.{entropy_maps, entropy_csv, build_native}
  src.features.asymmetry_maps             --->  src.features.asymmetry_csv, src.models.descriptor_classifier
  src.models.mlp_dot                      --->  src.models.descriptor_classifier, src.c_export.linear_export
  src.models.descriptor_classifier       <--->  src.models.classification_plots
  src.models.descriptor_classifier        --->  src.models.cnn.{evaluate, report}
  src.features.* + src.models.*           --->  src.profiling.{config, descriptor_stages, classifier_profile, cnn_layers}
  src.{features, models.*} + c_imp/       --->  src.c_export.*
  src.c_export.* + c_imp/ + hw_test/      --->  src.hw_test.*
  configs.logging + src.*                 --->  experiments/*
```

Cross-lab imports in `understanding/` use `importlib.import_module("understanding.<name>...")` after inserting `code/` into `sys.path`.

---

## 5. Canonical descriptor (`x94-v1`)

Frozen reference specification in `understanding/06_entropy_pyramid_descriptor/feature_names.py`; vectorized & C99 production implementation in `src/features/`:

```text
input: uint8 grayscale image (Pillow mode 'L'), width,height >= 8 (128x128 in formal pipeline)
per level g in (1,2,4,8): partition into g*g half-open boxes (floor division)
per cell: counts[b] = #{pixels with pixel*B//256 == b}, B in [2,256], default 16
          p = counts/N,  H = -sum(p*log2(p)),  E = H / log2(B) in [0,1] (no clipping)
feature 0:      E of 1x1 (global)
features 1-84:  E of 2x2 (4), 4x4 (16), 8x8 (64), row-major
features 85-93: A_T(g) = sum |E[i,j] - T(E)[i,j]| / g^2  for T in {LR, TB, R180}, g in {2,4,8}
```

---

## 6. What each understanding lab established (evidence, not claims)

* **01** — Patch geometry works: coordinates, three edge policies (`DROP`/`PARTIAL`/`PAD`), pixel-exact reconstruction.
* **02** — Exact 256-bin histogram is $\Omega(N)$; direct-address indexing is optimal ($\Theta(N+256)$).
* **03** — Shannon reference `e1` + `e2` + LUTs (`e3`/`e4`) + sparse `e5`. Equivalence $\le 10^{-12}$; Q30 preserves top-k ranking.
* **04** — Seven lightweight CNNs (`ultra_tiny` to `torchvision_mobilenet`; 1.15k–1.52M params) and isolated CPU vs. GTX 1050 benchmarks.
* **05** — Nine spatial asymmetry residuals defined and bounded ($A \in [0, 1]$, triangle inequalities); same-histogram/different-structure collisions yield $A = 0$.
* **06** — Canonical extractor + `x94-v1` schema, SHA-256 pixel tracking, 25 tests.
* **07** — Controlled behavior study (`15` experiments, `279` rows): defect response localizes to affected cells, additive noise inflates $E$ and flattens $A$, intra-cell collisions produce exact identical $\mathbf{x}_{94}$, peak sensitivity occurs at cell boundaries (`07_entropy_maps_vectorized/` also visualizes vectorized $\mathbf{x}_{85}$).
* **08** — MVTec-AD QA: `128x128` `'L'`, `{0, 255}` mask preservation via `NEAREST`, visual matrix.
* **09** — MVTec-AD CSV QA: `16,391` columns, `6,612` rows, deterministic row-major order, bit-exact round-trip (`diff = 0`).
* **10** — KolektorSDD2 QA: binary labeling via native-resolution mask (`mask.max() > 0`), exact counts (`2,085/246` train, `894/110` test), zero masks in output.
* **11** — KolektorSDD2 CSV QA: `16,389` columns, `3,335` rows, bit-exact round-trip (`diff = 0`).
* **12** — Stage-by-stage CPU dissection: reveals Python 85-region slice/`bincount` loop, inter-stage dispatch gap, and `sklearn` wrapper overhead vs. PyTorch `ATen`.
* **13** — Single-pass bottom-up histogram pyramid + Shannon LUTs: `9.40x–10.49x` speedup in pure NumPy (`V1/V2`) and **`92.65x` in C99 (`V3`, `0.024 ms` for `x85`)** with $\le 1.89\times 10^{-15}$ parity (`13` tests).
* **14** — MCU-portable folded MLPs & alternative classifiers (`mlp_16_dot`, `mlp_16_skip_dot`, `mlp_32_16_dot`, `lr_l1_dot`, `lda_shrink_dot`, `lsvc_dot`, `gnb_quad`, `dt_core`, `gbdt_tiny_core`) in pure `float32` C99 (`0 malloc`, `0 <math.h>` at threshold) without touching `src/`: folded MLPs reach `0.6905` mean F1 across 15 MVTec-AD objects (vs `0.6486` `lr_dot`, `0.5178` `rf`) and `0.5000` F1 / `0.5936` PR-AUC on `kolektorsdd2` (`< 6.4 KB` Flash, `0.019–4.02 us` C99, `100%` prediction parity, `6` tests).
* **15** — Fixed-point `Qm.n` saturation/rounding (`half_up`), compact Shannon LUT modes (`nlogn_full` ~64 KB vs `term_per_level` ~44 KB vs `log2_mantissa` 514 B), analytical `Conv2d + BatchNorm2d` folding (`< 1e-6`), and `int64_t` accumulators preventing `int32_t` overflow past 2 Q15 MACs (`4` tests).

---

## 7. Completed vs. open gaps (priority order; see `HYPOTHESIS.md §4`)

**Completed on `main` (verified 2026-11-26 canonical + 2026-11-26..2026-12-07 rigor extensions):**
* Supervised ML (`dt`, `knn`, `lr`, folded `lr_dot`, promoted `mlp_16_dot`, `rf`) and 7-subset ablations (`x85_only`, `x9_only`, `x94_full`, `E_1x1..E_8x8`) across `kolektorsdd2` and **all 15 MVTec-AD categories** (normal + inverted = `192` runs).
* All 7 lightweight CNNs trained and evaluated on identical `seed=42` splits across `kolektorsdd2` and **all 15 MVTec-AD categories** (normal + inverted = `224` fresh checkpoints).
* Strictly fair 100% CPU end-to-end benchmarking (`T_total = T_descriptor + T_model`, `threads=1`, `B=1/32`) with C99 `x85` backend across all 32 targets (`results/comparison_cpu/`), granular Phase B profiling across all 32 targets (`results/profiling/`), and isolated pure-Python pre-MCU CPU comparison (`results/comparison_cpu_python/`).
* Full standalone portable C99 migration (`f32` + `Q15`/`int8_per_channel`, zero `malloc`, `514 B` `log2_mantissa` LUT) covering `x94`, `lr_dot`, `mlp_16_dot`, and all 7 CNNs across **16/16 targets** (`kolektorsdd2` + all 15 MVTec-AD categories), verified bit-exact (`0` raw `Q15` LSB diff, global max `f32` diff `4.364e-05` < `1e-4`), with MDPI 300-DPI diagnostics (`src/visualization/sci_plots.py`, collision-free Pareto label placement, `q31` label fix) consolidated in `results/c_imp/README.md` and `results/FINAL_PAPER_REPORT.md §6`.
* Reproducible **PC → MCU → PC** microcontroller hardware test bench (`src/hw_test/`, `experiments/hw_test.py`, `experiments/visualize_hw_test.py`, `hw_test/firmware/`, `configs/hw_test/boards.toml`) with 25/25 fresh `2026-11-26` `arduino-cli` builds across AVR (`nano`, `uno`), ESP8266 (`nodemcu`), and ESP32-CAM (`esp32cam`), **live physical execution** on ESP32-CAM (`COM5`, 12 runs, `96/96` images, `100.0%` parity), Arduino Nano (`COM4`, 2 runs, `16/16` parity), and Arduino Uno (`COM6`, 2 runs, `16/16` parity), plus **5 MDPI 300-DPI hardware figures** (`results/hw_test/figures/fig1..fig5`, see `hw_test/README.md`, `results/hw_test/README.md`, and `results/FINAL_PAPER_REPORT.md §6D–6F`).
* **Post-review rigor, handcrafted peers & RISC-V ESP32-C3 extensions (`results/rigor/`, `c_imp/peers/`):** 3-seed (`42..44`) matched `85/15` tabular/CNN controls, non-degenerate `val_f1_guarded` threshold selection, ImageNet-pretrained `MobileNetV3-Small` + `pol_aug` + `batch_size=16` + INT8 PTQ + polarity canonicalization controls (`eval_p1a_*`, `eval_q2_*`), official one-class MVTec AD reference (`LedoitWolf`, 5-NN), empirical Proposition 1 ($D_2/C_4/\mathbb{Z}_2$) verification + `16×16` finer-grid (`x353`) ablation, matched-grid handcrafted peers (`Var94`, `Std94`, `Sobel94`, `SobelL2_94`) with bit-exact Q15 C99 verification and live UART runs across **ESP32-C3 (`COM8`)**, **ESP32-CAM (`COM5`)**, **Nano (`COM4`)**, and **Uno (`COM6`)**, live **`ultra_tiny_64x64`** internal-DRAM runs on `esp32c3`/`esp32cam`, and 4 refreshed figures in `../paper-v2/figures/` (`experiments.generate_paper_v2_figures`).
* Automated publication deliverables: 3 methodology/polarity-invariance figures (`experiments.visualize_methodology` -> `results/methodology/`), complete paper-ready Markdown synthesis (`experiments.generate_paper_report` -> `results/FINAL_PAPER_REPORT.md`), and full collaborator reproduction script ([reproduce_paper_pipeline.ps1](reproduce_paper_pipeline.ps1)).

**Remaining gaps (in priority order):**
1. **Remaining physical board/transport measurements:** Measure physical `nodemcu` over UART (compile-verified 4/4; host `COM5` UART blocked by `ch341ser.sys 3.9.2024.9`), `nodemcu`/`esp32cam`/`esp32c3` over `WiFi/TCP` (with `secrets.toml`), and optionally the remaining 5 `f32` PSRAM CNNs on `esp32cam`.
2. **Legacy `results/FINAL_PAPER_REPORT.md` vs `results/rigor/` consolidation & `dt` determinism:** Pass `random_state=cfg.seed` in `build_classifier` (`src/models/descriptor_classifier.py`) for canonical single-seed runs (already enabled in `rigor_tabular.py` via `dt_pass_seed=true`); `results/FINAL_PAPER_REPORT.md` captures the `2026-11-26` single-seed snapshot while `2026-12-07` multi-seed/peer results live in `results/rigor/`.
3. **Dynamic region selection:** Extend static pyramid scoring into entropy-aware top-$k$/threshold region selectors feeding downstream cropped classifiers (`T_total = T_selector + T_model`).

---

## 8. Reproducibility rules that bite (see `README.md` for all CLI commands)

* **Seeds & overwrites:** `20260928` (labs `02`/`03`), `20261001` (labs `05`/`06`/`07`), `42` (canonical ML/CNN/profiling). Always pass `--seeds 42` in `evaluate_cnn.py` when targeting canonical single-seed folders because multi-seed loops overwrite the same output folder.
* **`dt` tie-breaking:** `DecisionTreeClassifier` currently omits `random_state` in `build_classifier`, causing small variance across retrains (e.g. `bottle_dt` `0.6364` vs. `0.5714`).
* **Lab locks:** Never edit files inside `understanding/07_descriptor_behavior/` (SHA-256 locked; run with `$env:PYTHONPATH = (Get-Location).Path`) or edit hashes/`run1/` in `02`/`03`. For re-running Labs `01–03`, follow [README.md](README.md#repetir-01-03-sin-sobrescribir-evidencia).
* **Legacy deprecation:** Never cite `results/comparison/` (`compare_baseline_vs_cnn.py`) for latency claims — it mixes GPU CNN latency with CPU ML latency. Use `results/comparison_cpu/` and `results/profiling/` only.
