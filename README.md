# LoKr & LoRA Spectral Compressor

[English](#english) | [Español](#español)

---

## English

Python tools to **inspect and compress LoKr and LoRA adapters (`.safetensors`)** on Linux (with CUDA GPU and CPU support), drastically reducing disk size with minimal visual quality loss.

Originally designed to shrink **unconstrained-rank LoKr models** (for example, from ~600 MB down to 125–250 MB on models like MOSS-Image, Flux, SDXL, etc.) and **high-rank LoRAs** (`dim 64`, `128`, `256`+), while preserving their native format and effective scale (`alpha`) for ComfyUI, LyCORIS, Kohya, and Diffusers.

### Key Features

* **Adaptive spectral energy compression (SVD):** instead of forcing the same fixed rank across every layer, it computes each layer's singular values and allocates higher ranks where core visual information lives (facial features, structure, fine details) and lower ranks where training noise dominates.
* **Native LoKr preservation:** decomposes only the full `lokr_w2` matrices into `lokr_w2_a` / `lokr_w2_b`, keeping the multiplicative Kronecker product structure ($W_1 \otimes W_2$) intact.
* **QR-accelerated SVD for LoRA:** applies QR decomposition to `lora_up` and `lora_down` so SVD runs only on a tiny $r \times r$ core. Mathematically identical to decomposing the full matrix, but significantly faster and with minimal VRAM usage.
* **Automatic target-size solver (`--target-mb`):** uses binary search to find the exact spectral energy threshold needed to hit your desired file size in MB.
* **Numerical balancing ($\sqrt{S}$):** splits singular values evenly across both low-rank matrices to minimize quantization error when saving in `bf16` or `fp16`.
* **Inspection mode (`--inspect`):** analyzes a single file or an entire folder to report adapter type, precision (`fp32`/`bf16`/`fp16`), ranks, and size breakdown before compressing.

### Included Scripts

| Script | Recommended Use |
|---|---|
| **`compress_adapters.py`** | **Main unified tool.** Automatically detects whether each `.safetensors` file is LoKr, standard LoRA, or hybrid, and supports both single files and **batch folder processing**. |
| **`compress_lokr.py`** | Standalone script focused exclusively on single **LoKr** files (includes a detailed per-role breakdown for `lokr_w1` / `lokr_w2` / `alpha` in `--inspect`). |
| **`compress_lora.py`** | Standalone script focused exclusively on single **standard LoRA** files (supports Kohya/ComfyUI `lora_up`/`lora_down` and Diffusers/PEFT `lora_B`/`lora_A`, 2D linear and Conv2D layers). |

### Requirements & Installation

* **Python 3.10+**
* **PyTorch** (CUDA support optional but recommended)
* **safetensors**

```bash
git clone [https://github.com/your-username/your-repo.git](https://github.com/your-username/your-repo.git)
cd your-repo
pip install torch safetensors
```

*(You can also run these scripts directly inside your trainer's or ComfyUI's existing `venv`.)*

### Quick Start

#### 1. Inspect files before compressing

```bash
# Single file (unified tool)
python3 compress_adapters.py character.safetensors --inspect

# Entire folder (including subfolders)
python3 compress_adapters.py ./my_models --inspect -r
```

#### 2. Compress to a target size (`--target-mb`)

Ideal when you have unconstrained LoKr files and want to bring them down to a specific size (e.g., 125 MB or 250 MB):

```bash
# Single file
python3 compress_adapters.py character.safetensors -o character_125mb.safetensors --target-mb 125 --dtype bf16

# Batch process a whole folder
python3 compress_adapters.py ./my_lokr -o ./my_lokr_125mb --target-mb 125 --dtype bf16
```

#### 3. Compress by fixed spectral energy (`--energy`)

Recommended for mixed folders (LoKr + LoRAs of varying ranks), ensuring consistent visual fidelity across all files regardless of their original size:

```bash
python3 compress_adapters.py ./my_models -o ./compressed --energy 0.95 --dtype bf16 -r
```

#### 4. Using the standalone scripts

```bash
# LoKr only
python3 compress_lokr.py character.safetensors -o character_250mb.safetensors --target-mb 250 --dtype bf16

# Standard LoRA only
python3 compress_lora.py my_lora.safetensors -o my_lora_e96.safetensors --energy 0.96 --dtype bf16
```

### Command-Line Arguments

| Argument | Scripts | Description |
|---|---|---|
| `input` | All | Input `.safetensors` file (or folder in `compress_adapters.py`). |
| `-o`, `--output` | All | Output file or folder path. |
| `--inspect` | All | Analyze and display stats without modifying anything. |
| `--dtype` | All | Output precision: `bf16` (default), `fp16`, or `fp32`. |
| `--target-mb` | All | Approximate target file size in MB per file. |
| `--energy` | All | Fixed spectral energy ratio to retain, between `0` and `1` (e.g., `0.95`). |
| `--max-rank` | All | Maximum allowed rank per layer. |
| `--min-rank` | All | Minimum guaranteed rank per layer (default: `1`). |
| `--device` | All | Device used for SVD: `cuda` (default, falls back to CPU) or `cpu`. |
| `-r`, `--recursive` | `compress_adapters.py` | Recursively scan subfolders for `.safetensors` files. |
| `--suffix` | `compress_adapters.py` | Append a suffix to output filenames (e.g., `--suffix _125mb`). |
| `--overwrite` | `compress_adapters.py` | Overwrite existing output files (skipped by default so interrupted batches can resume). |

### Spectral Energy Reference Guide

When compressing with `--target-mb`, the script reports the percentage of spectral energy ($\sum \sigma_i^2$) retained for each file:

| Retained Energy | Expected Visual Result |
|---|---|
| **97% – 99.9%** | Virtually indistinguishable from the original at a fixed seed; can occasionally smooth out minor overfitting artifacts. |
| **92% – 97%** | Sweet spot for compression. Character likeness, style, and proportions remain intact with negligible micro-texture differences. |
| **85% – 92%** | Slight softening of fine details (eyes, intricate accessories, or complex textures). |
| **< 85%** | Aggressive compression; consider raising `--target-mb` or using `--energy 0.92`+. |

### Technical Notes

* **`alpha` scaling:** when truncating a layer to rank $r$, the original scaling factor is absorbed into the factorized matrices and `alpha = float(r)` is saved so the effective multiplier (`alpha / r = 1.0`) keeps adapter strength unchanged at weight `1.0`.
* **Full-matrix fallback in LoKr:** if a layer's required rank $r$ satisfies $r(m+n) \ge m \cdot n$, the script keeps `lokr_w2` as a full matrix instead of decomposing it to avoid wasting space.
* **Precision (`dtype`) compatibility:** for modern DiT-based models (MOSS-Image, Flux, etc.), `bf16` is generally more numerically stable than `fp16` and prevents overflow issues.

### License

This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.

---

## Español

[English](#english) | [Español](#español)

Herramientas en Python para **inspeccionar y comprimir adaptadores LoKr y LoRA (`.safetensors`)** en Linux (compatible con GPU CUDA y CPU), reduciendo drásticamente su tamaño en disco con una pérdida visual mínima.

Diseñado originalmente para reducir modelos **LoKr entrenados sin restricción de dimensiones** (por ejemplo, de ~600 MB a 125–250 MB en modelos como MOSS-Image, Flux, SDXL, etc.) y **LoRAs de rango alto** (`dim 64`, `128`, `256`+), preservando siempre su formato nativo y la escala efectiva (`alpha`) para ComfyUI, LyCORIS, Kohya y Diffusers.

### Características principales

* **Compresión adaptativa por energía espectral (SVD):** en lugar de recortar todas las capas al mismo rango fijo, calcula los valores singulares de cada capa y asigna más rango allí donde se concentra la información relevante (rasgos faciales, estructura, detalles) y menos donde solo hay ruido de entrenamiento.
* **Preservación nativa de LoKr:** descompone únicamente las matrices completas `lokr_w2` en `lokr_w2_a` / `lokr_w2_b`, manteniendo intacta la estructura multiplicativa del producto de Kronecker ($W_1 \otimes W_2$).
* **SVD acelerada por QR para LoRA:** aplica descomposición QR sobre `lora_up` y `lora_down` para ejecutar la SVD sobre un núcleo reducido $r \times r$. Es matemáticamente equivalente a reconstruir la matriz completa, pero mucho más rápida y con un consumo mínimo de VRAM.
* **Ajuste automático por tamaño objetivo (`--target-mb`):** busca mediante bisección el umbral exacto de energía espectral para clavar el peso en MB que necesites.
* **Balanceo numérico ($\sqrt{S}$):** reparte los valores singulares de forma simétrica entre ambas matrices de bajo rango para minimizar errores de cuantización al guardar en `bf16` o `fp16`.
* **Modo inspección (`--inspect`):** analiza un archivo o una carpeta entera para ver tipo de adaptador, precisión (`fp32`/`bf16`/`fp16`), rangos y distribución de peso por bloques antes de comprimir.

### Scripts incluidos

| Script | Uso recomendado |
|---|---|
| **`compress_adapters.py`** | **Herramienta principal unificada.** Detecta automáticamente si cada `.safetensors` es LoKr, LoRA estándar o híbrido, y soporta tanto archivos individuales como **carpetas completas en lote**. |
| **`compress_lokr.py`** | Script independiente enfocado únicamente en archivos **LoKr** individuales (incluye desglose detallado por rol `lokr_w1` / `lokr_w2` / `alpha` en `--inspect`). |
| **`compress_lora.py`** | Script independiente enfocado únicamente en **LoRAs estándar** individuales (compatible con formatos Kohya/ComfyUI `lora_up`/`lora_down` y Diffusers/PEFT `lora_B`/`lora_A`, capas lineales 2D y Conv2D). |

### Requisitos e instalación

* **Python 3.10+**
* **PyTorch** (con soporte CUDA opcional pero recomendado)
* **safetensors**

```bash
git clone [https://github.com/tu-usuario/tu-repositorio.git](https://github.com/tu-usuario/tu-repositorio.git)
cd tu-repositorio
pip install torch safetensors
```

*(También puedes ejecutarlos directamente dentro del entorno virtual `venv` de tu entrenador o de ComfyUI).*

### Uso rápido

#### 1. Inspeccionar archivos antes de comprimir

```bash
# Un archivo concreto (con la herramienta unificada)
python3 compress_adapters.py personaje.safetensors --inspect

# Una carpeta completa (incluyendo subcarpetas)
python3 compress_adapters.py ./mis_modelos --inspect -r
```

#### 2. Comprimir por tamaño objetivo (`--target-mb`)

Ideal cuando tienes varios LoKr sin límite de rango y quieres llevarlos a un tamaño concreto (por ejemplo, 125 MB o 250 MB):

```bash
# Un solo archivo
python3 compress_adapters.py personaje.safetensors -o personaje_125mb.safetensors --target-mb 125 --dtype bf16

# Carpeta entera en lote
python3 compress_adapters.py ./mis_lokr -o ./mis_lokr_125mb --target-mb 125 --dtype bf16
```

#### 3. Comprimir por energía espectral fija (`--energy`)

Recomendado para carpetas mezcladas (LoKr + LoRAs de distintos rangos), ya que garantiza una fidelidad visual consistente en todos los archivos sin importar su tamaño original:

```bash
python3 compress_adapters.py ./mis_modelos -o ./comprimidos --energy 0.95 --dtype bf16 -r
```

#### 4. Uso de los scripts individuales

```bash
# Solo LoKr
python3 compress_lokr.py personaje.safetensors -o personaje_250mb.safetensors --target-mb 250 --dtype bf16

# Solo LoRA estándar
python3 compress_lora.py mi_lora.safetensors -o mi_lora_e96.safetensors --energy 0.96 --dtype bf16
```

### Parámetros de línea de comandos

| Parámetro | Scripts | Descripción |
|---|---|---|
| `input` | Todos | Archivo `.safetensors` (o carpeta en `compress_adapters.py`). |
| `-o`, `--output` | Todos | Archivo o carpeta de salida. |
| `--inspect` | Todos | Solo analiza y muestra estadísticas sin modificar nada. |
| `--dtype` | Todos | Precisión de salida: `bf16` (por defecto), `fp16` o `fp32`. |
| `--target-mb` | Todos | Tamaño objetivo aproximado en MB por archivo. |
| `--energy` | Todos | Fracción de energía espectral a retener, entre `0` y `1` (ej. `0.95`). |
| `--max-rank` | Todos | Techo máximo de rango permitido por capa. |
| `--min-rank` | Todos | Rango mínimo garantizado por capa (por defecto `1`). |
| `--device` | Todos | Dispositivo para la SVD: `cuda` (por defecto, con fallback a CPU) o `cpu`. |
| `-r`, `--recursive` | `compress_adapters.py` | Busca archivos `.safetensors` recursivamente en subcarpetas. |
| `--suffix` | `compress_adapters.py` | Añade un sufijo al nombre de salida (ej. `--suffix _125mb`). |
| `--overwrite` | `compress_adapters.py` | Sobrescribe archivos existentes en destino (por defecto se omiten para poder reanudar lotes). |

### Guía orientativa de energía espectral

Al comprimir con `--target-mb`, el script indica qué porcentaje de energía espectral ($\sum \sigma_i^2$) ha podido retener cada archivo:

| Energía retenida | Resultado visual esperado |
|---|---|
| **97% – 99.9%** | Prácticamente idéntico al original con semilla fija; a veces suaviza ligeramente artefactos de sobreentrenamiento. |
| **92% – 97%** | Punto óptimo de compresión. Rasgos, estilo y proporciones intactos con diferencias mínimas en microtexturas. |
| **85% – 92%** | Ligera pérdida en detalles finos (ojos, accesorios complejos o texturas muy concretas). |
| **< 85%** | Compresión agresiva; conviene subir `--target-mb` o usar `--energy 0.92`+. |

### Notas técnicas

* **Escalado `alpha`:** al truncar el rango a $r$, la escala original se absorbe en las matrices factorizadas y se guarda `alpha = float(r)` para que el factor efectivo `alpha / r = 1.0` no altere la intensidad del adaptador al cargarlo con peso `1.0`.
* **Fallback a matriz completa en LoKr:** si para una capa concreta el rango necesario $r$ cumple $r(m+n) \ge m \cdot n$, el script mantiene `lokr_w2` completa en lugar de descomponerla para evitar desperdiciar espacio.
* **Compatibilidad de dtype:** para modelos modernos basados en DiT (MOSS-Image, Flux, etc.), `bf16` suele ser más estable que `fp16` y evita desbordamientos numéricos.

### Licencia

Este proyecto se distribuye bajo la licencia **MIT**. Consulta el archivo [LICENSE](LICENSE) para más detalles.