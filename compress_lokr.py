#!/usr/bin/env python3
"""
Comprime archivos LoKr (.safetensors) mediante conversión de dtype y
descomposición SVD adaptativa sobre las matrices lokr_w2 (o lokr_w2_a/b).
"""

import argparse
from collections import defaultdict
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file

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


def split_lokr_groups(tensors: dict[str, torch.Tensor]):
    groups = defaultdict(dict)
    others = {}
    for k, v in tensors.items():
        matched = False
        for suf in LOKR_SUFFIXES:
            if k.endswith(suf):
                prefix = k[: -len(suf)]
                groups[prefix][suf[1:]] = v
                matched = True
                break
        if not matched:
            others[k] = v
    return groups, others


def inspect_file(path: Path):
    tensors, _ = load_safetensors(path)
    groups, others = split_lokr_groups(tensors)

    dtype_bytes = defaultdict(int)
    role_bytes = defaultdict(int)
    prefix_bytes = defaultdict(int)

    for k, v in tensors.items():
        nbytes = v.numel() * v.element_size()
        dtype_bytes[str(v.dtype)] += nbytes
        top = k.split(".")[0].split("_")[0]
        prefix_bytes[top] += nbytes

    w2_full = 0
    w2_lowrank = 0
    w2_conv = 0
    for _, g in groups.items():
        for role, t in g.items():
            role_bytes[role] += t.numel() * t.element_size()
        if "lokr_w2" in g:
            if g["lokr_w2"].ndim == 2:
                w2_full += 1
            else:
                w2_conv += 1
        elif "lokr_w2_a" in g and "lokr_w2_b" in g:
            if g["lokr_w2_a"].ndim == 2 and g["lokr_w2_b"].ndim == 2:
                w2_lowrank += 1
            else:
                w2_conv += 1

    total_mb = sum(dtype_bytes.values()) / (1024**2)
    print(f"\nArchivo: {path.name} ({total_mb:.2f} MB | {len(tensors)} tensores)")
    print(f"Capas LoKr detectadas: {len(groups)} | Otros tensores: {len(others)}")
    print(
        f"  - lokr_w2 full 2D: {w2_full} | lokr_w2_a/b 2D: {w2_lowrank} | "
        f"conv/ND (>2D): {w2_conv}"
    )

    print("\nTamaño por precisión (dtype):")
    for dt, b in sorted(dtype_bytes.items(), key=lambda x: -x[1]):
        print(f"  {dt:18s}: {b / (1024**2):7.2f} MB")

    print("\nTamaño por rol LoKr:")
    for role, b in sorted(role_bytes.items(), key=lambda x: -x[1]):
        print(f"  {role:18s}: {b / (1024**2):7.2f} MB")

    print("\nTamaño por prefijo principal:")
    for pref, b in sorted(prefix_bytes.items(), key=lambda x: -x[1])[:10]:
        print(f"  {pref:18s}: {b / (1024**2):7.2f} MB")
    print()


def extract_effective_w2(group: dict[str, torch.Tensor], device: torch.device):
    """
    Devuelve (W2_float32, w1_is_decomposed).
    Respeta el escalado alpha/dim de ComfyUI/LyCORIS.
    """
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
        # Si w1 NO está descompuesta, el dim de la capa era w2_b.shape[0]
        if not w1_decomposed and alpha is not None:
            old_dim = w2_b.shape[0]
            w2 = w2 * (alpha / old_dim)
        return w2, w1_decomposed

    return None, w1_decomposed


def rank_for_energy(s_sq_cum: torch.Tensor, total_energy: float, tau: float, min_rank: int, max_rank: int | None):
    if total_energy <= 0.0:
        return min_rank
    threshold = tau * total_energy
    idx = int(torch.searchsorted(s_sq_cum, threshold).item()) + 1
    r = max(min_rank, min(idx, len(s_sq_cum)))
    if max_rank is not None:
        r = min(r, max_rank)
    return r


def estimate_w2_bytes(m: int, n: int, r: int, elem_bytes: int):
    # Si descomponer ocupa igual o más que la matriz completa, se deja completa
    if r * (m + n) < m * n:
        return r * (m + n) * elem_bytes, True
    return m * n * elem_bytes, False


def compress_lokr(
    in_path: Path,
    out_path: Path,
    target_dtype_str: str = "bf16",
    target_mb: float | None = None,
    energy: float | None = None,
    max_rank: int | None = None,
    min_rank: int = 1,
    device_str: str = "cuda",
):
    device = torch.device(
        device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu"
    )
    target_dtype = DTYPE_MAP[target_dtype_str]
    elem_bytes = torch.tensor([], dtype=target_dtype).element_size()

    print(f"Cargando {in_path} (dispositivo SVD: {device})...")
    tensors, metadata = load_safetensors(in_path)
    groups, others = split_lokr_groups(tensors)

    # Pasada 1: calcular valores singulares de todas las capas lokr_w2 2D
    compressible = {}
    fixed_bytes = 0

    for k, v in others.items():
        dt = torch.float32 if (v.ndim == 0 or k.endswith(".alpha")) else target_dtype
        fixed_bytes += v.numel() * torch.tensor([], dtype=dt).element_size()

    for prefix, g in groups.items():
        w2, w1_decomposed = extract_effective_w2(g, device)
        if w2 is not None:
            s = torch.linalg.svdvals(w2).cpu()
            s_sq = s.double().pow(2)
            compressible[prefix] = {
                "shape": tuple(w2.shape),
                "s_sq_cum": torch.cumsum(s_sq, dim=0),
                "total_energy": float(s_sq.sum().item()),
                "w1_decomposed": w1_decomposed,
            }
            # Contabilizar tensores fijos de este grupo (w1, dora_scale, alpha, etc.)
            for role, t in g.items():
                if role in ("lokr_w2", "lokr_w2_a", "lokr_w2_b", "alpha"):
                    continue
                fixed_bytes += t.numel() * elem_bytes
            fixed_bytes += 4  # espacio reservado para alpha en fp32
        else:
            for role, t in g.items():
                dt = torch.float32 if role == "alpha" else target_dtype
                fixed_bytes += t.numel() * torch.tensor([], dtype=dt).element_size()

    # Margen aproximado para la cabecera JSON de safetensors (~0.5 MB)
    header_overhead = int(0.5 * 1024 * 1024)

    # Determinar el umbral de energía (tau)
    if target_mb is not None:
        target_bytes = int(target_mb * 1024 * 1024)

        def total_bytes_at_tau(tau: float) -> int:
            b = fixed_bytes + header_overhead
            for info in compressible.values():
                m, n = info["shape"]
                r = rank_for_energy(
                    info["s_sq_cum"], info["total_energy"], tau, min_rank, max_rank
                )
                w2_b, _ = estimate_w2_bytes(m, n, r, elem_bytes)
                b += w2_b
            return b

        min_possible = total_bytes_at_tau(0.0)
        max_possible = total_bytes_at_tau(1.0)

        if target_bytes >= max_possible:
            tau = 1.0
            print(
                f"Aviso: con dtype={target_dtype_str} el archivo completo ya ocupa "
                f"~{max_possible / (1024**2):.1f} MB (menos de tu objetivo). No hace falta recortar."
            )
        elif target_bytes <= min_possible:
            tau = 0.0
            print(
                f"Aviso: el tamaño mínimo posible con min_rank={min_rank} es "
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
        print(f"Energía espectral seleccionada para ~{target_mb} MB: {tau * 100:.2f}%")
    elif energy is not None:
        tau = energy
        print(f"Usando energía espectral fija: {tau * 100:.2f}%")
    else:
        tau = 1.0
        print(f"Usando max_rank={max_rank} sin umbral de energía")

    # Pasada 2: reconstruir y aplicar SVD truncada capa a capa
    new_sd = {}
    for k, v in others.items():
        if v.ndim == 0 or k.endswith(".alpha"):
            new_sd[k] = v.to(torch.float32).cpu().contiguous()
        else:
            new_sd[k] = v.to(target_dtype).cpu().contiguous()

    ranks_used = []
    kept_full = 0
    decomposed_count = 0

    for prefix, g in groups.items():
        if prefix not in compressible:
            for role, t in g.items():
                dt = torch.float32 if role == "alpha" else target_dtype
                new_sd[f"{prefix}.{role}"] = t.to(dt).cpu().contiguous()
            continue

        info = compressible[prefix]
        m, n = info["shape"]
        r = rank_for_energy(
            info["s_sq_cum"], info["total_energy"], tau, min_rank, max_rank
        )
        _, should_decompose = estimate_w2_bytes(m, n, r, elem_bytes)

        # Copiar el resto de tensores del bloque (w1, t2, dora_scale, etc.)
        for role, t in g.items():
            if role in ("lokr_w2", "lokr_w2_a", "lokr_w2_b", "alpha"):
                continue
            new_sd[f"{prefix}.{role}"] = t.to(target_dtype).cpu().contiguous()

        w2, w1_decomposed = extract_effective_w2(g, device)

        if should_decompose:
            u, s, vh = torch.linalg.svd(w2, full_matrices=False)
            sqrt_s = torch.sqrt(s[:r])
            w2_a = (u[:, :r] * sqrt_s.unsqueeze(0)).to(target_dtype).cpu().contiguous()
            w2_b = (sqrt_s.unsqueeze(1) * vh[:r, :]).to(target_dtype).cpu().contiguous()

            new_sd[f"{prefix}.lokr_w2_a"] = w2_a
            new_sd[f"{prefix}.lokr_w2_b"] = w2_b

            if w1_decomposed:
                if "alpha" in g:
                    new_sd[f"{prefix}.alpha"] = g["alpha"].to(torch.float32).cpu()
            else:
                # Escala efectiva = alpha / r = 1.0 (ya absorbida en w2)
                new_sd[f"{prefix}.alpha"] = torch.tensor(float(r), dtype=torch.float32)

            ranks_used.append(r)
            decomposed_count += 1
        else:
            new_sd[f"{prefix}.lokr_w2"] = w2.to(target_dtype).cpu().contiguous()
            if w1_decomposed and "alpha" in g:
                new_sd[f"{prefix}.alpha"] = g["alpha"].to(torch.float32).cpu()
            kept_full += 1

    save_file(new_sd, str(out_path), metadata=metadata)
    final_mb = out_path.stat().st_size / (1024**2)

    print(f"\nGuardado: {out_path} ({final_mb:.2f} MB)")
    print(f"Capas w2 descompuestas: {decomposed_count} | Mantenidas completas: {kept_full}")
    if ranks_used:
        avg_r = sum(ranks_used) / len(ranks_used)
        print(f"Rango aplicado -> min: {min(ranks_used)}, media: {avg_r:.1f}, max: {max(ranks_used)}")


def main():
    parser = argparse.ArgumentParser(description="Inspecciona y comprime LoKr (.safetensors)")
    parser.add_argument("input", type=Path, help="Ruta al archivo LoKr .safetensors")
    parser.add_argument("-o", "--output", type=Path, help="Ruta de salida .safetensors")
    parser.add_argument("--inspect", action="store_true", help="Solo inspecciona el archivo")
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--target-mb", type=float, default=None, help="Tamaño objetivo en MB (ej. 125 o 250)")
    parser.add_argument("--energy", type=float, default=None, help="Energía retenida fija entre 0 y 1 (ej. 0.97)")
    parser.add_argument("--max-rank", type=int, default=None, help="Techo máximo de rango por capa")
    parser.add_argument("--min-rank", type=int, default=1, help="Rango mínimo por capa")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()

    if args.inspect:
        inspect_file(args.input)
        return

    if args.output is None:
        parser.error("Debes especificar -o/--output si no usas --inspect")

    compress_lokr(
        in_path=args.input,
        out_path=args.output,
        target_dtype_str=args.dtype,
        target_mb=args.target_mb,
        energy=args.energy,
        max_rank=args.max_rank,
        min_rank=args.min_rank,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()