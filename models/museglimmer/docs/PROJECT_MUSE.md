> **Imported into Project-Neo on 2026-12-28.** This is the historical
> Project-Muse (v18) README, kept for its measurement and design record. Commands
> and paths below refer to the original `/root/neo/Project-Muse` checkout; in
> this repository use `models/museglimmer/` and see `models/museglimmer/README.md`
> for the integrated build, server and service paths.

# Project Muse (motor propio para Muse Glimmer 1.5 30B Q4_K)

Motor C++/CUDA independiente para Muse Glimmer 1.5 30B Q4_K en 2× Tesla P100-PCIE-16GB
(CT126). **No enlaza ggml ni llama.cpp**; usa su propio loader GGUF, kernels y scheduler. Puede
usar ideas/implementaciones propias inspiradas en el fork de llama.cpp y en Project Neo (MIT).

## Estado actual (2026-12-24)

- `muse_probe`:
  - `probe`: lee el GGUF y valida metadatos/tensores. Verificado contra el parser Python:
    731 tensores, `data_start=13123680`, 418 tensores Q4_K (15 667 531 776 B) y 313 F32
    (5 617 664 B), shapes y offsets exactos.
  - `testraw`: GEMM Q4_K sintético contra referencia Python. Error medio absoluto 0,041 sobre
    valores de referencia con máximo 401 (K=512, M=130, N=31).
  - `bench`: benchmark de un tensor Q4_K real con N tokens.
  - `optest`: self-test CPU-vs-GPU de las ops Muse (RMSNorm, QK-norm, RoPE, FWHT 128/64,
    SwiGLU, gate, softcap, add): errores ≤1e-6, PASS.
  - `embedtest <model> <out.bin>`: valida `embedding_q4k_rows` con 4 tokens reales;
    comparado con Python da error 0 exacto.
  - `attntest`: self-test CPU-vs-GPU de la caché KV q8_0 y atención prefill (full y SWA con
    anillo, posición inicial >0, GQA y varios bloques de queries: casos N=5 y N=128): error
    máximo ≤1.2e-7, PASS.
  - `prefill <model> <ids.bin> <N> <max_ctx> <max_chunk> <logits.bin>`: forward completo
    (52 capas, layer split 26/26, KV q8_0 con rotación obligatoria, logits del último token).
    `prefillbench <model> <N> <max_ctx> <max_chunk> <reps>` mide prefill end-to-end.
    `prefillab <model> <N> <max_ctx> <max_chunk> <reps> <varA> <varB>` hace A-B-B-A de dos
    variantes GEMM dentro de una sola carga de modelo.
  - `ppl <model> <tokens.bin> <n_ctx> <max_ctx> <max_chunk> <n_chunks>`: NLL sobre la segunda
    mitad de cada chunk (posiciones n_ctx/2..n_ctx-2), replicando `llama-perplexity` (BOS al
    inicio de cada chunk). `logitsall` vuelca los logits de todas las filas del último chunk
    interno para depuración.
- Motor completo (`src/engine.{h,cpp}`): carga pesos Q4_K/F32 a GPU0/GPU1 (capas 0-25/26-51),
  token_embd en GPU0, output/output_norm en GPU1; workspace, KV y transferencia de residual por
  pinned host; **pipeline de 2 etapas** (hilo productor GPU0 / consumidor GPU1, 2 buffers pinned
  y mutex/condition_variable). `MUSE_NO_PIPELINE=1` permite el camino secuencial de depuración.
  - **Calidad/PPL**: ruta PPL propia implementada (tokenización exacta con helper de test,
    forward por subchunks, NLL por fila con kernel GPU). **PPL completa de 27 chunks (fold):
    2,73121 vs 2,7315 ± 0,02314 de referencia** (55.269 tokens). El build half2 anterior daba
    2,73148; n_ctx=512 con fold 3,035 y con GQA8+half2 3,03146. Un primer intento daba 8,35 y
    se debió a un bug semántico: Muse aplica RoPE **solo en capas SWA**
    (`has_rope(il) = rope_pattern[il] = is_swa_impl`); el motor la aplicaba en las 52 capas. La
    corrección en `engine.cpp` restauró la calidad. El GEMM half2 no necesita más precisión:
    el modo diagnóstico F32 (`MUSE_GEMM_PRECISE=1`, cuBLAS + dequant temporal) da logits
    equivalentes y la divergencia no era numérica.
    Logs: `/tmp/muse_test/ppl_fold27.log` y `/tmp/muse_test/ppl_engine27.log` (copias durables en
    `muse-engine/quality/ppl_fold27_20261224.log` y `.../ppl_engine27_20261224.log`).
  - **Prefill con pipeline y fold (default), `max_ctx=262144`**: N=2048, `max_chunk=384` →
    **7.005 s, 292.4 tps**; N=2048 chunk 512 → 7.139 s / 286.9 tps, chunk 256 → 7.404 s /
    276.6 tps, chunk 192 → 7.691 s / 266.3 tps, chunk 1024 → 7.893 s / 259.5 tps. N=512,
    chunk 256 → **2.133 s, 240.1 tps** (chunk192 2.178 s / 235.1). Baseline de referencia:
    ~245 tps pp2048 y 207-216 tps pp512. N=2048 y N=512 superan el baseline medido.
  - **Camino fold (default)**: `dequantize_q4k_half` (Q4_K→half con d/m aplicados),
    `prescale_activations_fold` (una escala 2^e por fila) y `gemm_fold_half` (`narrow64/128`,
    8×TN salidas por hilo, half2 con plegado a fp32 cada 256 K). En `foldbench`: ffn_gate
    N=192 12.2 TFLOPS (total 5.11 ms vs 7.66 del kernel half2), N=256 13.3 TFLOPS; diff
    relativo 0.27 % frente al camino half2. El dequant se repite por chunk, de ahí que chunks
    mayores ganen hasta 384. `MUSE_GEMM_FOLD=0` vuelve al kernel half2 (`128×64`).
  - Fallback half2 (`MUSE_GEMM_FOLD=0`), chunk192: N=2048 9.988 s / 205.0 tps; N=512 2.947 s /
    173.7 tps. Se probaron tiles 128×128 (spill), 64×128, 128×64/1024, 64×64/2 bloques,
    RM2/RT4 y staging WPT=8; el 128×64/512/128 regs sigue siendo el mejor de ese camino.
    Knobs: `MUSE_GEMM_VARIANT`, `MUSE_GEMM_KP`, `MUSE_FOLD_BN` (32/64/128) y `MUSE_ATTN_GQA`
    (8 por defecto). La atención GQA8/PASS y BTQ/Key-tiling probados sin mejora.
  - **Optimización 2026-12-26/27** (ABBA R=3 vs build 2026-12-24, `neo-server` parado,
    temperaturas 39–48 °C): v12 pp2048 chunk384 **292.45 → 405.29 tps (+38.53 %)**;
    pp512 chunk128 **238.47 → 338.13 tps (+41.79 %)**; v13 final (ronda 20, ABBA R=3 vs v12):
    pp2048 **405.69 → 414.52 tps (+2.18 %)**; pp512 **338.14 → 349.33 tps (+3.31 %)**.
    Cambios acumulados:
    1. dequant Q4_K v2 (un warp por bloque, 8 bloques/CTA, escalas sin ramas y store
       vectorial 16 B; `MUSE_DEQUANT_V2=0` vuelve al antiguo);
    2. selector automático de tile fold por ondas de SM (BNN 32/64/128; `MUSE_FOLD_BN`
       sigue forzando el ancho), orden de bucles j-exterior (foldbench 13.37 → 13.54 TFLOPS)
       y fast-path de tiles completos sin chequeos de bordes cuando M%128==0 y N%BNN==0
       (13.54 → 13.95 TFLOPS; bit-exacto); **mapeo de hilos `tx=t>>4, ty=t&15` y ejes de grid
       con N en x** (epílogo coalescido y mejor L2; ffn_gate N384 7.31 → 7.12 ms, ~2,7 %);
       bit-exacto;
    3. proyecciones Q/K/V/gate concatenadas en un solo GEMM Q4_K y reparto con
       `split_qkvg_f32` (pesos y buffer combinados; elimina las ondas vacías de K/V);
    4. FFN gate/up concatenados en un GEMM cuando ahorra una onda, con epílogo partido
       (`gemm_fold_half_split`, sin buffer extra ni repack); `whalf` pasa a 2×FFN×H×2;
    5. atención: `MUSE_ATTN_KTB` (default 16; 8/4/2/1 disponibles), slot incremental sin
       módulo por clave, direccionamiento por puntero, `exp2` aproximado con escala log2(e),
       layout G=16 (16 cabezas × 2 sub-lanes, 1 shuffle por dot) con especialización
       `IS_SWA`; **doble buffer shared de K/V** (prefetch del siguiente grupo a registros
       durante el cómputo actual, un solo `__syncthreads` por grupo); **K/V/q y acumulador
       de salida en half2** (dot con 4 acumuladores half2 y suma final FP32; `m`, `lsum` y
       softmax en FP32). `MUSE_ATTN_G16=0` y `MUSE_ATTN_G8=0` vuelven a layouts anteriores.
       `MUSE_ATTN_BTQ` sigue disponible (16 es más lento). **`tile_tokens` adaptativo**
       (7 en N384, 6 en N256, 5 en N128; `MUSE_ATTN_TT` lo fuerza) para llenar ondas de SM.
       Fast-path warp-uniforme
       `__any_sync(sc > m)`: cuando ninguna de las 16 cabezas del warp renueva su máximo se
       salta el reescalado `o*=alpha` y la segunda exponencial.
    6. **cache de pesos half en VRAM**: hasta 7 capas por GPU (923 MiB/capa) se dequantizan
       una vez al cargar y se reutilizan en todos los chunks; asignación adaptativa según
       memoria libre con reserva de 300 MiB y **7/7 capas** en el prefill normal (los buffers
       `norm`, `gated`, `glu`, `post`, `post_ffn`, `ffn_norm`, `xh` ya no se asignan en la ruta
       fold fusionada; `logits_all` solo con `MuseEngineOptions::need_all_logits`, usado por
       PPL/logitsall, y la cabeza reutiliza `ffn_inp`/`ffn_gate`). `MUSE_WEIGHT_CACHE=0` lo
       desactiva y `MUSE_WEIGHT_CACHE_MAX` limita capas. Bit-exacto; ahorra el dequant
       repetido.
    7. **fusiones elementwise**: `RMSNorm+prescale` (atención/FFN), `sigmoid_gate+prescale`
       (wo), `SwiGLU+prescale` (FFN down) y `RMSNorm(post)+add residual` en los dos saltos
       residuales; eliminan kernels y buffers intermedios (`MUSE_GEMM_FOLD=0` y
       `MUSE_GEMM_PRECISE=1` mantienen las rutas separadas).
    8. **v13 (ronda 20, 2026-12-27)**: los componentes cacheados liberan sus pesos Q4 tras
       el dequant (coste neto 663 MiB/capa en vez de 923) y el cache half crece hasta
       **10/10 capas** (43/40 componentes; quedan 151/165 MiB libres) en vez de 7/7; se añaden
       fusiones `RMSNorm(post)+add` → `RMSNorm+prescale` (cadena entre capas), `FWHT64(attn)`
       → `sigmoid_gate+prescale`, FWHT de K/V dentro de `kv_cache_store`, `SwiGLU`/`sigmoid`
       vectorizados y fast-path de grupos KTB completos en atención. Bit-exacto: logits
       N=128/N=256 con sha256 `1f74d4a0…`/`6a62a242…`; hereda PPL 27 chunks **2.73137**.
    9. **v14 (ronda 24, 2026-12-28)**: carga de pesos en paralelo por GPU (un hilo por
       dispositivo) y `madvise(MADV_SEQUENTIAL)` sobre el mmap del GGUF. No cambia kernels ni
       asignaciones de VRAM por GPU; logits N=128/N=256 bit-idénticos
       (`1f74d4a0…`/`6a62a242…`). ABBA (4 cargas): `load_ms` **67,5 → 57,2 s (−15,2 %)**;
       prefill sin cambios: pp2048 414,76 → 414,70 tps; pp512 349,55 → 349,53 tps.
   10. **v15 (ronda 27, 2026-12-28)**: `token_embd` se carga por filas bajo demanda
       (`embed_chunk`, host mmap → buffers por chunk; se marcan esas páginas `MADV_RANDOM`
       para que `MADV_SEQUENTIAL` no las descarte) y `output.weight` se carga de forma
       perezosa en el primer `final_logits`/`nll_last_chunk`, evictando componentes del cache
       de GPU1 y restaurando sus Q4 desde el GGUF. Libera ~721 MiB por GPU para el cache half
       (11/11 capas, 47/47 componentes en N=512). Logits N=128/N=256 bit-idénticos. ABBA R=3:
       prefill pp2048 **414,86 → 416,04 tps (+0,28 %)**, pp512 **349,86 → 352,27 tps
       (+0,69 %)**; carga **60,14 → 54,04 s (−10,1 %)**. El camino con logits paga la carga
       de la cabeza y la evicción en la primera llamada; el prefill puro no.
    Calidad: v13 es bit-exacto respecto a v12 (logits N=128 y N=256 con sha256 `1f74d4a0…` y
    `6a62a242…`); v12 era bit-exacto respecto a v11 (mismos logits; PPL de 27 chunks **2.73137**
    heredada, baseline 2.73121; referencia 2.7315 ± 0.02314). v11 no era bit-exacto frente a
    v10 por la atención half2 (dif. máx.
    0.0676, mismo argmax); v10 era bit-exacto respecto a v9 (`a1565d67…`, PPL 2.73144);
    v9 no lo era frente a v8 (dif. 0.0661); v7/v8 eran bit-exactos entre sí (`c90afe15…`).
    Descartados por no ganar: prefetch de FFN gate/up en stream auxiliar (solo ~0,6 % de
    solape real, resultado neto negativo), dot con 8 acumuladores, intercambio de operandos
    FMA, `launch_bounds` sin `minBlocks`, solapado async dequant/GEMM, rasterizado L2, fold
    de 512 hilos, fusión dequant→GEMM, `st.global.cs`, rama de un solo `exp`, BTQ16,
    `fold_k2=256` (ruido y cambia precisión), KV f16 (el camino de carga no domina el kernel
    de atención y añade VRAM), tile BM64/2 bloques (más tráfico y 3–4 % más lento), KTB32
    half (presión de regs), transposición `h[TN][8]` (3,5 % más lenta), tile i-exterior y
    chunks 320/448/512 en N=2048; split-K de cola (foldbench: máximo +1,5 % en el GEMM
    `qkvg` y +0,5 % en `ffn_down`, negativo en el FFN combinado; descartado sin integrar en
    motor). Chunks recomendados: **384**
    para N=2048 y **128** para N=512. Logs y detalle en
    `/root/neo/vision/muse-optim-20261226/REPORT.md`.
  - Validación del pipeline: N=512, chunk 256, pipeline vs secuencial
    (`MUSE_NO_PIPELINE=1`) → logits byte a byte idénticos (MD5 `f9adb2c074db033d476bb61ce0fbc0d1`).
- KV cache q8_0 propia (`src/attn.{h,cu}`): bloques de 32 valores con escala fp16; en capas
  SWA anillo de `window + max_chunk` posiciones, en capas full almacenamiento lineal hasta
  `max_ctx`; `kv_cache_store` cuantiza K/V y `attention_prefill` implementa GQA causal con
  softmax online (bloque de 8 tokens, un warp por query; cada warp procesa G qheads que
  comparten KV head y el bloque comparte K/V entre G×8 queries; G=8 por defecto, ajustable con
  `MUSE_ATTN_GQA` a 1/2/4/8). Se validó que el PPL a n_ctx=512 no cambia (3,03146 vs 3,0316
  tensor; 3,0291 layer).
  K/V se almacenan **ya rotados** (H128 en K, H64 en V); la salida se rota H64 antes del gate.
- Ops Muse implementadas en `src/ops.{h,cu}`: dequant de filas de embedding Q4_K, RMSNorm con/sin
  peso, QK RMSNorm por cabeza, RoPE tipo **NORM** (pares consecutivos, freq_base 500000) **solo
  en capas SWA**, FWHT normalizada (n=128 para Q/K; n=64 para V/salida), SwiGLU
  (`silu(gate)*up`), gate sigmoide (`x*sigmoid(gate)`), logit_scale/softcap y add. Semántica
  Muse confirmada en `reference/muse-glimmer.cpp`: embedding RMSNorm sin peso; normas post con
  eps=1e-8; pre-norms eps=1e-5; `attn_gate` desde el input pre-attn normalizado; Q/K:
  RMSNorm→(RoPE solo en SWA)→H128(Q,K); V→H64 y salida de atención→H64 antes del gate; FFN
  up/gate con `silu(gate)*up`. En el loader `hparams.rope_pattern = is_swa_impl`, por lo que
  las capas full no llevan RoPE.
- Kernel de prefill actual: `k_gemm_q4k_h2kp`, k-paired half2, 512 hilos, tile 128×64,
  BK=32, 128 registros, 33 792 B shared. Pesos Q4_K se leen directamente (uint4), con escalas
  d/m en fp32 y suma half2 que se vuelca a fp32 cada 32 k; activaciones preparadas por
  `k_xprep` con escala de potencia de dos y sumas por 16.
- Rendimiento medido (GPU0, `blk.0.ffn_gate.weight`, M=19968, K=6656):
  - N=64: 6,45 TFLOPS; N=128: 6,46; N=256: 6,46; N=512: 6,75; N=2048: 6,92.
  - `blk.0.attn_q.weight` (M=4096): N=64 3,90; N=128 3,99; N=256 5,29; N=512 6,37
    (la caída es ondulación de bloques: 32/64/128 bloques sobre 56 SMs; falta split-K).
- Referencia cuBLAS en la misma P100 (M=19968,K=6656,N=2048): SGEMM 8,30 TFLOPS; HGEMM
  half-in/F32-out 32F 7,46; HGEMM half-in/out 16F 12,44. Límite de potencia observado:
  ~170 W sobre 175 W, SM 1328 MHz.

## Compilar y ejecutar

```bash
CUDA_HOME=/usr/local/cuda-12.8
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++ \
  -DCMAKE_CXX_COMPILER=/usr/bin/clang++ \
  -DCMAKE_CUDA_ARCHITECTURES=60
cmake --build build -j4

MODEL=/opt/muse-models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf
build/muse_probe $MODEL probe
build/muse_probe $MODEL bench blk.0.ffn_gate.weight 2048 3
# validación sintética:
build/muse_probe testraw w.bin M K x.bin N y.bin
# self-test de ops y dequant de embedding:
build/muse_probe optest
build/muse_probe attntest
build/muse_probe embedtest /opt/muse-models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf /tmp/emb.bin
# forward completo (necesita ids.bin int32 y parar Neo):
build/muse_probe prefill $MODEL ids.bin 4 262144 64 logits.bin
build/muse_probe prefillbench $MODEL 2048 262144 384 3
build/muse_probe prefillbench $MODEL 512 262144 256 3
build/muse_probe prefillab $MODEL 2048 262144 256 2 1 4
build/muse_probe foldbench $MODEL blk.0.ffn_gate.weight 192 5
# calidad: PPL estándar (corpus pinneado, 27 chunks de 4096, NLL en la 2ª mitad):
#   tokenizar una vez con reference/ref_tokenize.cpp (vocab-only, add_special=true)
build/muse_probe ppl $MODEL /tmp/muse_test/ppl_tokens.bin 4096 262144 256 27
# logits de todas las filas del último chunk internos (p. ej. 256 tokens finales):
build/muse_probe logitsall $MODEL ids512.bin 512 262144 256 all512.bin
# decode greedy target (N=1) y decode especulativo exacto con drafter DFlash2:
build/muse_probe decode $MODEL ids.bin 128 128 4096 128 decode.bin
build/muse_probe specdecode $MODEL /opt/muse-models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
  ids.bin 128 128 4096 128 spec.bin 15
# captura de features target [2,14,26,38,50] para depuración del drafter:
build/muse_probe capture $MODEL ids.bin 128 4096 128 feats.bin
```

Modo de diagnóstico de precisión: `MUSE_GEMM_PRECISE=1` sustituye las GEMMs de capas y output
head por dequant Q4_K→F32 + cuBLAS SGEMM (temporal; no es la ruta por defecto). Se usó para
descartar que la divergencia de calidad viniera del GEMM half2. `MUSE_NO_PIPELINE=1` fuerza el
camino secuencial. `MUSE_GEMM_FOLD=0` vuelve al GEMM half2 antiguo; por defecto (sin variable) se
usa el camino fold. `MUSE_ATTN_GQA` (1/2/4/8) elige el agrupamiento de qheads de atención,
`MUSE_FOLD_BN` (32/64/128) el ancho de tile del fold y `MUSE_GEMM_VARIANT` (1..8) las variantes
del GEMM half2. Defaults validados: fold on, GQA=8; chunk 384 para N=2048 y 128 para N=512.
`MUSE_ATTN_KTB` (default 8), `MUSE_ATTN_G8` (default 1), `MUSE_ATTN_G16` (default 1),
`MUSE_DEQUANT_V2` (default 1) y `MUSE_WEIGHT_CACHE` (default 1) controlan las optimizaciones
de atención/dequant/cache descritas arriba; `MUSE_WEIGHT_CACHE_VERBOSE=1` informa el número
de capas cacheadas por GPU.
`reference/ref_tokenize.cpp`, `reference/ref_logits.cpp` y
`reference/muse-glimmer.cpp` son helpers de test; el motor no enlaza llama.cpp.

Depuración de estados: `MUSE_DUMP_DIR=<dir>` en el motor volca `muse_l_out_<il>.bin` (y nodos
de capa 0); `REF_DUMP_DIR=<dir>` en `reference/ref_logits.cpp` captura los nodos homólogos de
llama.cpp para comparar (con `REF_ALL_LOGITS=1` vuelca todas las filas de logits). El helper de
referencia se compila aparte enlazando `libllama.so` del fork (solo test; el motor no enlaza
llama.cpp).

Antes de usar las GPUs, parar `neo-server` y restaurarlo después (`/health` 200). No medir con
Neo activo.

## Arquitectura planificada (prefill)

- **Layer split 26/26**: GPU0 capas 0-25, GPU1 capas 26-51; sin allreduce.
- **Pipeline por chunks + GEMM fold** entre las dos etapas: con el camino fold el chunk óptimo
  medido es **384** para N=2048 (351,7 tps) y **128** para N=512 (300,5 tps); chunks 320/448/512
  (N=2048) y 256/512 (N=512) son peores. El fold dequantiza pesos por chunk y usa tile
  automático 32/64/128; el dequant es un coste repetido. El productor GPU0 y el consumidor GPU1
  se solapan con doble buffer pinned. La atención usa GQA=8 con layout especializado 16×2,
  KTB=8, dot de 4 acumuladores, exp2 y `IS_SWA`; BTQ16 y GQA16 antiguos descartados.
- **Grafo Muse denso propio**: embedding; por capa pre-attn RMSNorm, Q/K/V, QK-norm, RoPE solo
  en capas SWA, rotación FWHT **obligatoria** de K/V (y Q/salida correspondientes), atención
  SWA/full q8_0, gate sigmoid*attn, wo, post-attn RMSNorm+residual, pre-FFN RMSNorm, gate/up,
  SwiGLU, down, post-FFN RMSNorm+residual; logit scale/softcap.
- KV cache q8_0 propia; rotación FWHT activada siempre (la instrucción del operador prohíbe
  desactivarla).
- Calidad: PPL estándar (corpus pinneado) medida en la ruta propia; decode greedy y
  especulativo validados token a token (ver sección de decode v16). Queda integrar el sampler
  y el servidor.

## Decode especulativo con drafter DFlash2 (v17, 2026-12-28)

- **`decode`**: greedy target N=1 con `MuseEngineOptions::decode_mode` (GEMM Q4_K GEMV
  `gemv_q4k`, sin cache half). 13,88 tps en prompt 128 / 128 pasos (`ppl_tokens.bin`).
- **`specdecode`**: el target captura las features de entrada de las capas
  `[2,14,26,38,50]`; el drafter DFlash2 (5 capas, hidden 6656, FFN 19968, 32 q / 8 kv,
  block 16, conv kernel 2, selector rank 256/top_k 16) inyecta sus K/V, propone 15 tokens
  con un bloque de ruido no causal y el target verifica el lote de 16. La aceptación se
  comprueba con el argmax greedy del target y se aplica la corrección; la salida es idéntica
  token a token al decode greedy target.
- **Requisitos del drafter**: `/opt/muse-models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`.
  Comparte `token_embd` y `output.weight` del target. El drafter usa RoPE **NeoX** (pares
  `j` y `j+64`), a diferencia del target Muse (pares consecutivos); el K/V q8_0 del drafter
  es propia y su ventana SWA es 2048.
- **Mediciones** (prompt 128 `ppl_tokens.bin`, 128 pasos, `max_ctx=4096`, chunk 128,
  `n_draft=15`, neo-server parado): **32,57 tps** frente a 13,88 tps del decode greedy
  (**2,35×**); 17 rondas, 255 borradores, 113 aceptados (6,65/ronda). Tokens idénticos al
  decode greedy (128/128). En `max_ctx=262144` arranca y genera con los mismos tokens.
  v16 (sin cabeza partida) medía 31,27 tps.
- **Optimizaciones de decode**:
  - GEMM q/k/v/gate concatenado y FFN gate/up concatenado con epílogo `swiglu_split`;
    bloque BT16 por defecto BM32/BT16/RM2/RT2/128 hilos/minBlocks 6
    (`MUSE_GEMM_BT16=13`, modo 2 disponible).
  - top-k y argmax **en GPU** (`topk_rows_f32`, `argmax_rows_f32`) para evitar el D2H
    lento de la GPU1 (1,63 GB/s frente a 6,06 GB/s de GPU0).
  - Cabeza **del drafter** repartida en dos mitades (101024 filas en GPU0 y 101024 en GPU1),
    dos hilos, top-k por mitad y mezcla exacta; 13,2 → 7,1 ms/ronda. La cabeza del verify
    sigue completa en GPU1 para solaparse con la inyección en GPU0 (partirla también dio
    9,55 vs 8,98 ms por contención).
  - `token_embd` se copia a RAM de host en `specdecode` (`MuseEngineOptions::preload_emb_ram`
    / `MUSE_EMB_RAM`, 756 MB) para eliminar los page faults del mmap y las oscilaciones de
    21→29 ms (y paradas de disco aisladas); el coste es +2,6 s de carga target (66,0→68,6 s).
  - Inyección de todas las filas del verify en GPU0 solapada con el argmax del target en
    GPU1 (las filas no aceptadas se sobrescriben con el siguiente bloque de ruido).
- **Calidad**: PPL de 1 chunk idéntica a v15 (`PPL=5,52149`, `nll=3497,6`, 2047 tokens);
  la ruta de prefill no se modificó (la copia de embeddings a RAM es solo de `specdecode`).
- **KV/contexto**: KV q8_0 con FWHT obligatoria; `max_ctx=262144` validado (solo 13 capas
  full, el resto SWA 2048). No se tocó voltaje/potencia.


## Servidor OpenAI para Hermes (v18, 2026-12-28)

- `server/muse_http.py`: front-end OpenAI-compatible (`/health`, `/v1/models`,
  `/v1/chat/completions` con SSE). Renderiza el `tokenizer.chat_template` del GGUF con
  Jinja2, tokeniza con `server/muse_tok` (librería de vocabulario de llama.cpp; no carga
  pesos), traduce el formato Muse/Atem a `tool_calls` OpenAI y devuelve `content`,
  `reasoning_content` y `tool_calls`.
- Motor: `muse_probe serve <model> <drafter> <max_ctx> <max_chunk> <n_draft>`
  (proceso persistente, protocolo `GEN`/`TOK`/`END` por stdin/stdout). Carga target y
  drafter una vez; generación greedy con el drafter DFlash2. Para prompts largos captura
  sólo los últimos 2064 tokens de features del target (la ventana SWA del drafter es 2048)
  y hace prefill de prefijo (sin captura) + sufijo (con captura); `token_embd` en RAM.
- Servicio: `server/muse-server.service` (puerto **8090**, **no habilitado** para no
  competir con neo-server). En una ventana manual:
  `systemctl stop neo-server && systemctl start muse-server`; para volver:
  `systemctl stop muse-server && systemctl start neo-server`. Mismos pasos en
  `server/muse-on.sh` / `server/muse-off.sh`. **No hay auto-swap ni auto-unload.**
- Hermes: proveedor custom `muse` añadido en `/mnt/data/hermes/config.yaml` y en
  `/mnt/data/hermes/profiles/uncensored/config.yaml`: `api: http://192.168.10.26:8090/v1`,
  `api_key: local` (dummy), `discover_models: false` (catálogo estático; el modelo se lista
  aunque `muse-server` esté parado), modelo `Muse-Glimmer-1.5-30B`, `context_length: 262144`.
  Qwen4/Bifrost sigue siendo el default; se selecciona con
  `/model Muse-Glimmer-1.5-30B --provider muse` o
  `hermes chat -m Muse-Glimmer-1.5-30B --provider muse`. **Bifrost no se tocó.**
- Límites actuales: generación **greedy** (`temperature`/`top_p`/`seed` no cambian el
  muestreo), sin visión; tool calls se parsean del bloque Atem y se devuelven como
  `tool_calls` con `arguments` JSON; el SSE se emite al terminar la generación (no token a
  token); una petición concurrente (cola con lock); sin prefix cache (cada petición
  re-prefilla el prompt completo); carga ~85 s target+drafter y VRAM exclusiva (~20 GB entre
  ambas GPUs), por lo que Qwen4/neo-server debe estar parado mientras Muse esté cargado.
- El `config.yaml` de Hermes está renderizado desde Ansible; este cambio es vivo y puede
  desaparecer en el próximo `site.yml`. Backup en
  `hermes_backup_20261228/` (sin tocar `.env`, memoria, presets ni Ansible).

## Inspiración / atribución

El esquema de GEMM half2 con escalas fp32 por bloque (pesos d*q-m con q entero, activaciones
escaladas por potencia de dos, volcado a fp32 en cada bloque de escala) está inspirado en el
diseño de Project Neo (MIT). La implementación de este repositorio es propia y solo para Q4_K
en Muse.
