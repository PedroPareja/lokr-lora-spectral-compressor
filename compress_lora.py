#!/usr/bin/env python3
"""
Inspecciona y comprime LoRAs estándar (.safetensors) mediante conversión de dtype
y SVD adaptativa por energía espectral (acelerada con descomposición QR).
Compatible con formatos Kohya/ComfyUI (lora_up/lora_down) y Diffusers (lora_B/lora_A).
"""

import argparse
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


def split_lora_groups(tensors: dict[str, torch.Tensor]):
    groups = {}
    used = set()

    for k in tensors:
        for up_suf, down_suf in LORA_PAIRS:
            if k.endswith(up_suf):
                prefix = k[: -len(up_suf)]
                down_k = prefix + down_suf
                if down_k in tensors:
                    alpha_k = prefix + ".alpha"
                    groups[prefix] = {
                        "up_key": k,
                        "down_key": down_k,
                        "alpha_key": alpha_k if alpha_k in tensors else None,
                    }
                    used.add(k)
                    used.add(down_k)
                    if alpha_k in tensors:
                        used.add(alpha_k)
                break

    others = {k: v for k, v in tensors.items() if k not in used}
    return groups, others


def inspect_file(path: Path):
    tensors, _ = load_safetensors(path)
    groups, others = split_lora_groups(tensors)

    dtype_bytes = defaultdict(int)
    prefix_bytes = defaultdict(int)
    ranks = []

    for k, v in tensors.items():
        nbytes = v.numel() * v.element_size()
        dtype_bytes[str(v.dtype)] += nbytes
        top = k.split(".")[0].split("_")[0]
        prefix_bytes[top] += nbytes

    for g in groups.values():
        ranks.append(tensors[g["down_key"]].shape[0])

    total_mb = sum(dtype_bytes.values()) / (1024**2)
    print(f"\nArchivo: {path.name} ({total_mb:.2f} MB | {len(tensors)} tensores)")
    print(f"Capas LoRA detectadas: {len(groups)} | Otros tensores: {len(others)}")
    if ranks:
        print(f"Rangos actuales -> min: {min(ranks)}, max: {max(ranks)}")

    print("\nTamaño por precisión (dtype):")
    for dt, b in sorted(dtype_bytes.items(), key=lambda x: -x[1]):
        print(f"  {dt:18s}: {b / (1024**2):7.2f} MB")

    print("\nTamaño por prefijo principal:")
    for pref, b in sorted(prefix_bytes.items(), key=lambda x: -x[1])[:10]:
        print(f"  {pref:18s}: {b / (1024**2):7.2f} MB")
    print()


def flatten_lora_pair(up: torch.Tensor, down: torch.Tensor):
    """Devuelve (up_2d, down_2d, up_shape, down_shape) si es 2D o Conv2D estándar."""
    if up.ndim == 2 and down.ndim == 2:
        return up, down, up.shape, down.shape
    if up.ndim == 4 and down.ndim == 4 and up.shape[2] == 1 and up.shape[3] == 1:
        up_2d = up.reshape(up.shape[0], up.shape[1])
        down_2d = down.reshape(down.shape[0], -1)
        return up_2d, down_2d, up.shape, down.shape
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


def compress_lora(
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
    groups, others = split_lora_groups(tensors)

    # Pasada 1: QR + valores singulares del núcleo r x r
    compressible = {}
    fixed_bytes = 0

    for k, v in others.items():
        dt = torch.float32 if (v.ndim == 0 or k.endswith(".alpha")) else target_dtype
        fixed_bytes += v.numel() * torch.tensor([], dtype=dt).element_size()

    for prefix, g in groups.items():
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
        compressible[prefix] = {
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

    # Búsqueda binaria del umbral de energía para clavar target_mb
    if target_mb is not None:
        target_bytes = int(target_mb * 1024 * 1024)

        def total_bytes_at_tau(tau: float) -> int:
            b = fixed_bytes + header_overhead
            for info in compressible.values():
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
                f"Aviso: con dtype={target_dtype_str} el archivo completo ya ocupa "
                f"~{max_possible / (1024**2):.1f} MB (menos de tu objetivo)."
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

    # Pasada 2: reconstrucción truncada capa a capa
    new_sd = {}
    for k, v in others.items():
        if v.ndim == 0 or k.endswith(".alpha"):
            new_sd[k] = v.to(torch.float32).cpu().contiguous()
        else:
            new_sd[k] = v.to(target_dtype).cpu().contiguous()

    ranks_used = []
    unchanged = 0

    for prefix, g in groups.items():
        up = tensors[g["up_key"]]
        down = tensors[g["down_key"]]

        if prefix not in compressible:
            new_sd[g["up_key"]] = up.to(target_dtype).cpu().contiguous()
            new_sd[g["down_key"]] = down.to(target_dtype).cpu().contiguous()
            if g["alpha_key"] is not None:
                new_sd[g["alpha_key"]] = tensors[g["alpha_key"]].to(torch.float32).cpu()
            continue

        info = compressible[prefix]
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
            unchanged += 1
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

    save_file(new_sd, str(out_path), metadata=metadata)
    final_mb = out_path.stat().st_size / (1024**2)

    print(f"\nGuardado: {out_path} ({final_mb:.2f} MB)")
    print(f"Capas comprimidas: {len(ranks_used) - unchanged} | Sin recorte: {unchanged}")
    if ranks_used:
        avg_r = sum(ranks_used) / len(ranks_used)
        print(f"Rango final -> min: {min(ranks_used)}, media: {avg_r:.1f}, max: {max(ranks_used)}")


def main():
    parser = argparse.ArgumentParser(description="Inspecciona y comprime LoRAs estándar (.safetensors)")
    parser.add_argument("input", type=Path, help="Ruta al archivo LoRA .safetensors")
    parser.add_argument("-o", "--output", type=Path, help="Ruta de salida .safetensors")
    parser.add_argument("--inspect", action="store_true", help="Solo inspecciona el archivo")
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--target-mb", type=float, default=None, help="Tamaño objetivo en MB")
    parser.add_argument("--energy", type=float, default=None, help="Energía retenida fija entre 0 y 1 (ej. 0.96)")
    parser.add_argument("--max-rank", type=int, default=None, help="Techo máximo de rango por capa")
    parser.add_argument("--min-rank", type=int, default=1, help="Rango mínimo por capa")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()

    if args.inspect:
        inspect_file(args.input)
        return

    if args.output is None:
        parser.error("Debes especificar -o/--output si no usas --inspect")

    compress_lora(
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