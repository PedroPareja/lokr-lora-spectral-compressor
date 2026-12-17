#!/usr/bin/env python3
"""
Inspecciona y comprime archivos LoKr y LoRA estándar (.safetensors) de forma
individual o en lote (carpetas completas).

Detecta automáticamente el tipo de adaptador en cada archivo y aplica:
  - Conversión de precisión (bf16 / fp16 / fp32)
  - SVD adaptativa por energía espectral (directa en lokr_w2; acelerada con QR en LoRA)
"""

import argparse
import gc
from collections import defaultdict
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file

LORA_PAIRS = (
    (".lora_up.weight", ".lora_down.weight"),
    (".lora_B.weight", ".lora_A.weight"),
    (".lora.up.weight", ".lora.down.weight"),
)

LOKR_SUFFIXES = (
    ".lokr_w1_a",
    ".lokr_w1_b",
    ".lokr_w2_a",
    ".lokr_w2_b",
    ".lokr_w1",
    ".lokr_w2",
    ".lokr_t2",
    ".alpha",
    ".dora_scale",
)

DTYPE_MAP = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}


def load_safetensors(path: Path):
    tensors = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        metadata = f.metadata() or {}
        for k in f.keys():
            tensors[k] = f.get_tensor(k)
    return tensors, metadata


def parse_adapter(tensors: dict[str, torch.Tensor]):
    """
    Separa automáticamente capas LoRA estándar, capas LoKr y otros tensores.
    """
    lora_groups = {}
    used = set()

    # 1. Detectar pares LoRA estándar primero (para asignarles su .alpha correctamente)
    for k in tensors:
        for up_suf, down_suf in LORA_PAIRS:
            if k.endswith(up_suf):
                prefix = k[: -len(up_suf)]
                down_k = prefix + down_suf
                if down_k in tensors:
                    alpha_k = prefix + ".alpha"
                    lora_groups[prefix] = {
                        "up_key": k,
                        "down_key": down_k,
                        "alpha_key": alpha_k if alpha_k in tensors else None,
                    }
                    used.add(k)
                    used.add(down_k)
                    if alpha_k in tensors:
                        used.add(alpha_k)
                break

    # 2. Detectar grupos LoKr en los tensores restantes
    lokr_groups = defaultdict(dict)
    others = {}

    for k, v in tensors.items():
        if k in used:
            continue
        matched = False
        for suf in LOKR_SUFFIXES:
            if k.endswith(suf):
                prefix = k[: -len(suf)]
                lokr_groups[prefix][suf[1:]] = v
                matched = True
                break
        if not matched:
            others[k] = v

    # Limpiar grupos que solo tuvieran un .alpha suelto sin tensores lokr_*
    clean_lokr = {}
    for prefix, g in lokr_groups.items():
        if any(role.startswith("lokr_") for role in g):
            clean_lokr[prefix] = g
        else:
            for role, t in g.items():
                others[f"{prefix}.{role}"] = t

    if clean_lokr and lora_groups:
        adapter_type = "Híbrido (LoKr + LoRA)"
    elif clean_lokr:
        adapter_type = "LoKr"
    elif lora_groups:
        adapter_type = "LoRA"
    else:
        adapter_type = "Desconocido"

    return adapter_type, clean_lokr, lora_groups, others


def inspect_file(path: Path):
    tensors, _ = load_safetensors(path)
    adapter_type, lokr_groups, lora_groups, others = parse_adapter(tensors)

    dtype_bytes = defaultdict(int)
    prefix_bytes = defaultdict(int)
    for k, v in tensors.items():
        nbytes = v.numel() * v.element_size()
        dtype_bytes[str(v.dtype)] += nbytes
        top = k.split(".")[0].split("_")[0]
        prefix_bytes[top] += nbytes

    total_mb = sum(dtype_bytes.values()) / (1024**2)
    print(f"\n[{adapter_type}] {path.name} ({total_mb:.2f} MB | {len(tensors)} tensores)")
    print(
        f"  Capas LoKr: {len(lokr_groups)} | Capas LoRA: {len(lora_groups)} | Otros: {len(others)}"
    )

    if lokr_groups:
        w2_full = sum(
            1 for g in lokr_groups.values() if "lokr_w2" in g and g["lokr_w2"].ndim == 2
        )
        w2_lr = sum(
            1
            for g in lokr_groups.values()
            if "lokr_w2_a" in g
            and "lokr_w2_b" in g
            and g["lokr_w2_a"].ndim == 2
            and g["lokr_w2_b"].ndim == 2
        )
        print(f"  LoKr -> w2 full 2D: {w2_full} | w2_a/b 2D: {w2_lr}")

    if lora_groups:
        ranks = [tensors[g["down_key"]].shape[0] for g in lora_groups.values()]
        print(f"  LoRA -> rangos actuales: min {min(ranks)}, max {max(ranks)}")

    dtypes_str = ", ".join(
        f"{dt}: {b / (1024**2):.1f} MB"
        for dt, b in sorted(dtype_bytes.items(), key=lambda x: -x[1])
    )
    print(f"  Precisión -> {dtypes_str}")


def extract_effective_w2(group: dict[str, torch.Tensor], device: torch.device):
    w1_decomposed = ("lokr_w1_a" in group) and ("lokr_w1_b" in group)
    alpha = group["alpha"].item() if "alpha" in group else None

    if "lokr_w2" in group:
        w2 = group["lokr_w2"]
        if w2.ndim != 2:
            return None, w1_decomposed
        return w2.to(device=device, dtype=torch.float32), w1_decomposed

    if "lokr_w2_a" in group and "lokr_w2_b" in group:
        w2_a = group["lokr_w2_a"]
        w2_b = group["lokr_w2_b"]
        if w2_a.ndim != 2 or w2_b.ndim != 2:
            return None, w1_decomposed
        w2 = w2_a.to(device=device, dtype=torch.float32) @ w2_b.to(
            device=device, dtype=torch.float32
        )
        if not w1_decomposed and alpha is not None:
            w2 = w2 * (alpha / w2_b.shape[0])
        return w2, w1_decomposed

    return None, w1_decomposed


def flatten_lora_pair(up: torch.Tensor, down: torch.Tensor):
    if up.ndim == 2 and down.ndim == 2:
        return up, down, up.shape, down.shape
    if up.ndim == 4 and down.ndim == 4 and up.shape[2] == 1 and up.shape[3] == 1:
        return up.reshape(up.shape[0], up.shape[1]), down.reshape(down.shape[0], -1), up.shape, down.shape
    return None, None, up.shape, down.shape


def rank_for_energy(
    s_sq_cum: torch.Tensor,
    total_energy: float,
    tau: float,
    min_rank: int,
    max_rank: int | None,
):
    if total_energy <= 0.0:
        return min_rank
    threshold = tau * total_energy
    idx = int(torch.searchsorted(s_sq_cum, threshold).item()) + 1
    r = max(min_rank, min(idx, len(s_sq_cum)))
    if max_rank is not None:
        r = min(r, max_rank)
    return r


def compress_file(
    in_path: Path,
    out_path: Path,
    target_dtype_str: str = "bf16",
    target_mb: float | None = None,
    energy: float | None = None,
    max_rank: int | None = None,
    min_rank: int = 1,
    device_str: str = "cuda",
):
    if in_path.resolve() == out_path.resolve():
        raise ValueError("La ruta de salida no puede ser idéntica a la de entrada.")

    device = torch.device(
        device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu"
    )
    target_dtype = DTYPE_MAP[target_dtype_str]
    elem_bytes = torch.tensor([], dtype=target_dtype).element_size()

    orig_mb = in_path.stat().st_size / (1024**2)
    tensors, metadata = load_safetensors(in_path)
    adapter_type, lokr_groups, lora_groups, others = parse_adapter(tensors)

    if adapter_type == "Desconocido":
        raise ValueError("No se detectaron capas LoKr ni LoRA compatibles.")

    print(f"\n[{adapter_type}] Procesando {in_path.name} ({orig_mb:.2f} MB) en {device}...")

    # --- PASADA 1: recopilar espectros singulares ---
    lokr_comp = {}
    lora_comp = {}
    fixed_bytes = 0

    for k, v in others.items():
        dt = torch.float32 if (v.ndim == 0 or k.endswith(".alpha")) else target_dtype
        fixed_bytes += v.numel() * torch.tensor([], dtype=dt).element_size()

    # Capas LoKr
    for prefix, g in lokr_groups.items():
        w2, w1_decomposed = extract_effective_w2(g, device)
        if w2 is not None:
            s = torch.linalg.svdvals(w2).cpu()
            s_sq = s.double().pow(2)
            lokr_comp[prefix] = {
                "shape": tuple(w2.shape),
                "s_sq_cum": torch.cumsum(s_sq, dim=0),
                "total_energy": float(s_sq.sum().item()),
                "w1_decomposed": w1_decomposed,
            }
            for role, t in g.items():
                if role in ("lokr_w2", "lokr_w2_a", "lokr_w2_b", "alpha"):
                    continue
                fixed_bytes += t.numel() * elem_bytes
            fixed_bytes += 4
        else:
            for role, t in g.items():
                dt = torch.float32 if role == "alpha" else target_dtype
                fixed_bytes += t.numel() * torch.tensor([], dtype=dt).element_size()

    # Capas LoRA estándar (QR + SVD del núcleo r x r)
    for prefix, g in lora_groups.items():
        up = tensors[g["up_key"]]
        down = tensors[g["down_key"]]
        up_2d, down_2d, _, _ = flatten_lora_pair(up, down)
        if up_2d is None:
            fixed_bytes += (up.numel() + down.numel()) * elem_bytes
            if g["alpha_key"] is not None:
                fixed_bytes += 4
            continue

        old_r = down_2d.shape[0]
        scale = (
            tensors[g["alpha_key"]].item() / old_r
            if g["alpha_key"] is not None
            else 1.0
        )
        up_f = up_2d.to(device=device, dtype=torch.float32)
        down_f = down_2d.to(device=device, dtype=torch.float32)

        _, r_u = torch.linalg.qr(up_f, mode="reduced")
        _, r_d = torch.linalg.qr(down_f.T, mode="reduced")
        core = (r_u @ r_d.T) * scale

        s = torch.linalg.svdvals(core).cpu()
        s_sq = s.double().pow(2)
        lora_comp[prefix] = {
            "out_dim": up_2d.shape[0],
            "in_dim": down_2d.shape[1],
            "old_r": old_r,
            "scale": scale,
            "s_sq_cum": torch.cumsum(s_sq, dim=0),
            "total_energy": float(s_sq.sum().item()),
        }
        if g["alpha_key"] is not None:
            fixed_bytes += 4

    header_overhead = int(0.5 * 1024 * 1024)

    # --- Determinar umbral de energía (tau) ---
    if target_mb is not None:
        target_bytes = int(target_mb * 1024 * 1024)

        def total_bytes_at_tau(tau: float) -> int:
            b = fixed_bytes + header_overhead
            for info in lokr_comp.values():
                m, n = info["shape"]
                r = rank_for_energy(
                    info["s_sq_cum"], info["total_energy"], tau, min_rank, max_rank
                )
                b += min(r * (m + n), m * n) * elem_bytes
            for info in lora_comp.values():
                r = rank_for_energy(
                    info["s_sq_cum"], info["total_energy"], tau, min_rank, max_rank
                )
                r = min(r, info["old_r"])
                b += r * (info["out_dim"] + info["in_dim"]) * elem_bytes
            return b

        min_possible = total_bytes_at_tau(0.0)
        max_possible = total_bytes_at_tau(1.0)

        if target_bytes >= max_possible:
            tau = 1.0
            print(
                f"  Aviso: en {target_dtype_str} ya ocupa ~{max_possible / (1024**2):.1f} MB "
                f"(por debajo del objetivo de {target_mb} MB)."
            )
        elif target_bytes <= min_possible:
            tau = 0.0
            print(
                f"  Aviso: el mínimo posible con min_rank={min_rank} es "
                f"~{min_possible / (1024**2):.1f} MB."
            )
        else:
            lo, hi = 0.0, 1.0
            for _ in range(35):
                mid = 0.5 * (lo + hi)
                if total_bytes_at_tau(mid) <= target_bytes:
                    lo = mid
                else:
                    hi = mid
            tau = lo
        print(f"  Energía espectral retenida: {tau * 100:.2f}%")
    elif energy is not None:
        tau = energy
        print(f"  Energía espectral fija: {tau * 100:.2f}%")
    else:
        tau = 1.0
        mode_msg = f"max_rank={max_rank}" if max_rank else f"solo conversión a {target_dtype_str}"
        print(f"  Modo: {mode_msg}")

    # --- PASADA 2: reconstrucción truncada ---
    new_sd = {}
    for k, v in others.items():
        if v.ndim == 0 or k.endswith(".alpha"):
            new_sd[k] = v.to(torch.float32).cpu().contiguous()
        else:
            new_sd[k] = v.to(target_dtype).cpu().contiguous()

    ranks_used = []

    # Reconstruir LoKr
    for prefix, g in lokr_groups.items():
        if prefix not in lokr_comp:
            for role, t in g.items():
                dt = torch.float32 if role == "alpha" else target_dtype
                new_sd[f"{prefix}.{role}"] = t.to(dt).cpu().contiguous()
            continue

        info = lokr_comp[prefix]
        m, n = info["shape"]
        r = rank_for_energy(
            info["s_sq_cum"], info["total_energy"], tau, min_rank, max_rank
        )
        should_decompose = r * (m + n) < m * n

        for role, t in g.items():
            if role in ("lokr_w2", "lokr_w2_a", "lokr_w2_b", "alpha"):
                continue
            new_sd[f"{prefix}.{role}"] = t.to(target_dtype).cpu().contiguous()

        w2, w1_decomposed = extract_effective_w2(g, device)
        if should_decompose:
            u, s, vh = torch.linalg.svd(w2, full_matrices=False)
            sqrt_s = torch.sqrt(s[:r])
            new_sd[f"{prefix}.lokr_w2_a"] = (
                (u[:, :r] * sqrt_s.unsqueeze(0)).to(target_dtype).cpu().contiguous()
            )
            new_sd[f"{prefix}.lokr_w2_b"] = (
                (sqrt_s.unsqueeze(1) * vh[:r, :]).to(target_dtype).cpu().contiguous()
            )
            if w1_decomposed:
                if "alpha" in g:
                    new_sd[f"{prefix}.alpha"] = g["alpha"].to(torch.float32).cpu()
            else:
                new_sd[f"{prefix}.alpha"] = torch.tensor(float(r), dtype=torch.float32)
            ranks_used.append(r)
        else:
            new_sd[f"{prefix}.lokr_w2"] = w2.to(target_dtype).cpu().contiguous()
            if w1_decomposed and "alpha" in g:
                new_sd[f"{prefix}.alpha"] = g["alpha"].to(torch.float32).cpu()

    # Reconstruir LoRA estándar
    for prefix, g in lora_groups.items():
        up = tensors[g["up_key"]]
        down = tensors[g["down_key"]]

        if prefix not in lora_comp:
            new_sd[g["up_key"]] = up.to(target_dtype).cpu().contiguous()
            new_sd[g["down_key"]] = down.to(target_dtype).cpu().contiguous()
            if g["alpha_key"] is not None:
                new_sd[g["alpha_key"]] = tensors[g["alpha_key"]].to(torch.float32).cpu()
            continue

        info = lora_comp[prefix]
        r = rank_for_energy(
            info["s_sq_cum"], info["total_energy"], tau, min_rank, max_rank
        )
        r = min(r, info["old_r"])

        if r >= info["old_r"]:
            new_sd[g["up_key"]] = up.to(target_dtype).cpu().contiguous()
            new_sd[g["down_key"]] = down.to(target_dtype).cpu().contiguous()
            if g["alpha_key"] is not None:
                new_sd[g["alpha_key"]] = tensors[g["alpha_key"]].to(torch.float32).cpu()
            ranks_used.append(info["old_r"])
            continue

        up_2d, down_2d, up_shape, down_shape = flatten_lora_pair(up, down)
        up_f = up_2d.to(device=device, dtype=torch.float32)
        down_f = down_2d.to(device=device, dtype=torch.float32)

        q_u, r_u = torch.linalg.qr(up_f, mode="reduced")
        q_d, r_d = torch.linalg.qr(down_f.T, mode="reduced")
        core = (r_u @ r_d.T) * info["scale"]

        u, s, vh = torch.linalg.svd(core, full_matrices=False)
        sqrt_s = torch.sqrt(s[:r])

        new_up_2d = (q_u @ u[:, :r]) * sqrt_s.unsqueeze(0)
        new_down_2d = sqrt_s.unsqueeze(1) * (vh[:r, :] @ q_d.T)

        if len(up_shape) == 4:
            new_up = new_up_2d.reshape(up_shape[0], r, 1, 1)
            new_down = new_down_2d.reshape(r, down_shape[1], down_shape[2], down_shape[3])
        else:
            new_up = new_up_2d
            new_down = new_down_2d

        new_sd[g["up_key"]] = new_up.to(target_dtype).cpu().contiguous()
        new_sd[g["down_key"]] = new_down.to(target_dtype).cpu().contiguous()
        if g["alpha_key"] is not None:
            new_sd[g["alpha_key"]] = torch.tensor(float(r), dtype=torch.float32)
        ranks_used.append(r)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(new_sd, str(out_path), metadata=metadata if metadata else None)
    final_mb = out_path.stat().st_size / (1024**2)

    if ranks_used:
        avg_r = sum(ranks_used) / len(ranks_used)
        rank_info = f" | rangos: min {min(ranks_used)}, media {avg_r:.1f}, max {max(ranks_used)}"
    else:
        rank_info = ""

    print(f"  Guardado -> {out_path} ({final_mb:.2f} MB{rank_info})")

    # Liberar memoria entre archivos en modo lote
    del tensors, new_sd
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return orig_mb, final_mb


def collect_files(input_path: Path, recursive: bool) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        pattern = "**/*.safetensors" if recursive else "*.safetensors"
        return sorted(p for p in input_path.glob(pattern) if p.is_file())
    raise FileNotFoundError(f"No existe la ruta: {input_path}")


def resolve_output_path(in_file: Path, input_root: Path, output_arg: Path, suffix: str) -> Path:
    stem = f"{in_file.stem}{suffix}" if suffix else in_file.stem
    filename = f"{stem}.safetensors"

    if input_root.is_file():
        if output_arg.exists() and output_arg.is_dir():
            return output_arg / filename
        return output_arg

    rel_parent = in_file.parent.relative_to(input_root)
    return output_arg / rel_parent / filename


def main():
    parser = argparse.ArgumentParser(
        description="Inspecciona y comprime LoKr y LoRA (.safetensors) por archivo o carpeta."
    )
    parser.add_argument("input", type=Path, help="Archivo .safetensors o carpeta de entrada")
    parser.add_argument("-o", "--output", type=Path, help="Archivo o carpeta de salida")
    parser.add_argument("--inspect", action="store_true", help="Solo inspecciona los archivos")
    parser.add_argument("-r", "--recursive", action="store_true", help="Buscar en subcarpetas")
    parser.add_argument("--suffix", type=str, default="", help="Sufijo para el nombre de salida (ej. _125mb)")
    parser.add_argument("--overwrite", action="store_true", help="Sobrescribir si el archivo de salida ya existe")
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--target-mb", type=float, default=None, help="Tamaño objetivo en MB por archivo")
    parser.add_argument("--energy", type=float, default=None, help="Energía retenida fija entre 0 y 1 (ej. 0.96)")
    parser.add_argument("--max-rank", type=int, default=None, help="Techo máximo de rango por capa")
    parser.add_argument("--min-rank", type=int, default=1, help="Rango mínimo por capa")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()

    files = collect_files(args.input, args.recursive)
    if not files:
        print(f"No se encontraron archivos .safetensors en {args.input}")
        return

    if args.inspect:
        for f in files:
            try:
                inspect_file(f)
            except Exception as e:
                print(f"\n[ERROR] {f.name}: {e}")
        return

    if args.output is None:
        parser.error("Debes especificar -o/--output si no usas --inspect")

    if args.input.is_dir() and args.output.exists() and args.output.is_file():
        parser.error("Si la entrada es una carpeta, -o/--output debe ser una carpeta.")

    total_orig_mb = 0.0
    total_final_mb = 0.0
    ok_count = 0
    skip_count = 0
    err_count = 0

    for f in files:
        out_file = resolve_output_path(f, args.input, args.output, args.suffix)
        if out_file.exists() and not args.overwrite:
            print(f"\n[OMITIDO] Ya existe: {out_file} (usa --overwrite para reemplazar)")
            skip_count += 1
            continue

        try:
            orig_mb, final_mb = compress_file(
                in_path=f,
                out_path=out_file,
                target_dtype_str=args.dtype,
                target_mb=args.target_mb,
                energy=args.energy,
                max_rank=args.max_rank,
                min_rank=args.min_rank,
                device_str=args.device,
            )
            total_orig_mb += orig_mb
            total_final_mb += final_mb
            ok_count += 1
        except Exception as e:
            print(f"\n[ERROR] {f.name}: {e}")
            err_count += 1

    if len(files) > 1:
        saved_mb = total_orig_mb - total_final_mb
        pct = (saved_mb / total_orig_mb * 100.0) if total_orig_mb > 0 else 0.0
        print("\n" + "=" * 60)
        print(f"Lote terminado -> OK: {ok_count} | Omitidos: {skip_count} | Errores: {err_count}")
        if ok_count > 0:
            print(
                f"Peso total: {total_orig_mb:.1f} MB -> {total_final_mb:.1f} MB "
                f"(ahorro de {saved_mb:.1f} MB, -{pct:.1f}%)"
            )
        print("=" * 60)


if __name__ == "__main__":
    main()