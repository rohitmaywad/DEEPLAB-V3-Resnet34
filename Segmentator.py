# ============================================================
# Stage 1 Microplastic Detection Pipeline
# Model   : DeepLabV3+ (ResNet34) | Framework: PyTorch + SMP
# Outputs : Masks, Overlays, Excel Reports, Analysis Graphs
# ============================================================

import os
import cv2
import torch
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")               # non-interactive backend for saving figs
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import segmentation_models_pytorch as smp
from torchvision import transforms
from pathlib import Path
from tqdm import tqdm
from datetime import datetime


# ─────────────────────────────────────────────────────────────
# 0. CONFIGURATION  —  edit these paths before running
# ─────────────────────────────────────────────────────────────
CONFIG = {
    "image_dir": "",                                      # input SEM images which will be provided by user at runtime 
    "model_path":        "best_deeplabv3plus_model.pth",  # trained checkpoint
    "output_dir":        "outputs",
    "img_size":          512,
    "threshold":         0.5,
    "min_particle_area": 50,          # px² — noise filter
    "overlay_alpha":     0.45,        # blending weight for overlay
    "overlay_color":     (0, 255, 0), # BGR green for particles
    "graph_dpi":         300,
    "device":            "cuda" if torch.cuda.is_available() else "cpu",
    # encoder config must match training
    "encoder":           "resnet34",
    "encoder_weights":   "imagenet",
    "in_channels":       3,
    "num_classes":       1,
}

# ─────────────────────────────────────────────────────────────
# 1. OUTPUT DIRECTORY SETUP
# ─────────────────────────────────────────────────────────────
def setup_output_dirs(base: str) -> dict:
    """
    Creates the full output directory tree and returns
    a dict of named Path objects for each sub-folder.
    """
    dirs = {
        "base":      Path(base),
        "masks":     Path(base) / "masks",
        "overlays":  Path(base) / "overlays",
        "graphs":    Path(base) / "analysis_graphs",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


# ─────────────────────────────────────────────────────────────
# 2. MODEL LOADING
# ─────────────────────────────────────────────────────────────
def load_model(cfg: dict) -> torch.nn.Module:
    """
    Builds DeepLabV3+ architecture and loads weights from
    a .pth checkpoint saved during training.
    Returns model in eval mode on the correct device.
    """
    model = smp.DeepLabV3Plus(
        encoder_name=cfg["encoder"],
        encoder_weights=None,           # weights will be loaded from .pth
        in_channels=cfg["in_channels"],
        classes=cfg["num_classes"],
        activation=None,                # raw logits — sigmoid applied later
    )

    checkpoint = torch.load(cfg["model_path"], map_location=cfg["device"])

    # Support both raw state_dict and wrapped checkpoint formats
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        saved_epoch = checkpoint.get("epoch", "unknown")
        saved_iou   = checkpoint.get("val_iou", "unknown")
        print(f"[INFO] Loaded checkpoint — epoch: {saved_epoch} | val IoU: {saved_iou}")
    else:
        model.load_state_dict(checkpoint)
        print("[INFO] Loaded raw state_dict checkpoint.")

    model.to(cfg["device"])
    model.eval()
    print(f"[INFO] Model ready on: {cfg['device'].upper()}")
    return model


# ─────────────────────────────────────────────────────────────
# 3. IMAGE PREPROCESSING
# ─────────────────────────────────────────────────────────────
def preprocess_image(image_path: str, img_size: int) -> tuple:
    """
    Reads an image, converts BGR→RGB, resizes, normalizes,
    and converts to a (1, 3, H, W) tensor.

    Returns:
        tensor      → model input
        original    → BGR image at original resolution (for overlay)
        resized_bgr → BGR image at 512×512 (for mask alignment)
    """
    original   = cv2.imread(str(image_path))
    if original is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    resized_bgr = cv2.resize(original, (img_size, img_size),
                             interpolation=cv2.INTER_LINEAR)
    rgb         = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)

    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std =[0.229, 0.224, 0.225]
    )
    tensor = transforms.ToTensor()(rgb)      # [3, H, W], float [0,1]
    tensor = normalize(tensor)
    tensor = tensor.unsqueeze(0)             # [1, 3, H, W]

    return tensor, original, resized_bgr


# ─────────────────────────────────────────────────────────────
# 4. SEGMENTATION INFERENCE
# ─────────────────────────────────────────────────────────────
@torch.no_grad()
def predict_mask(model: torch.nn.Module,
                 tensor: torch.Tensor,
                 device: str,
                 threshold: float = 0.5) -> np.ndarray:
    """
    Runs model inference and returns a binary uint8 mask.
    Pixel values: 0 = background, 255 = microplastic particle.
    """
    tensor  = tensor.to(device)
    logits  = model(tensor)                         # [1, 1, H, W]
    prob    = torch.sigmoid(logits)                 # sigmoid on logits
    binary  = (prob > threshold).squeeze().cpu().numpy()  # [H, W] bool
    mask_u8 = (binary * 255).astype(np.uint8)
    return mask_u8


# ─────────────────────────────────────────────────────────────
# 5. PARTICLE COUNTING & QUANTIFICATION
# ─────────────────────────────────────────────────────────────
def count_particles(mask: np.ndarray,
                    min_area: int = 50) -> tuple:
    """
    Uses cv2.connectedComponentsWithStats to label, filter,
    and measure individual particles in a binary mask.

    Args:
        mask     : uint8 binary mask (0 or 255)
        min_area : minimum pixel area to count as a real particle

    Returns:
        particles : list of dicts, one per valid particle
                    keys → particle_id, area, x, y, w, h
        count     : number of valid particles
        stats     : raw stats array (for debugging)
    """
    # connectedComponentsWithStats expects a binary (0/1) uint8 image
    binary = (mask > 127).astype(np.uint8)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=8, ltype=cv2.CV_32S
    )

    particles  = []
    particle_id = 1

    # Label 0 is background — skip it
    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])

        if area < min_area:     # discard noise
            continue

        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        w = int(stats[label, cv2.CC_STAT_WIDTH])
        h = int(stats[label, cv2.CC_STAT_HEIGHT])

        particles.append({
            "particle_id": particle_id,
            "area":        area,
            "bbox_x":      x,
            "bbox_y":      y,
            "bbox_w":      w,
            "bbox_h":      h,
        })
        particle_id += 1

    return particles, len(particles), stats


# ─────────────────────────────────────────────────────────────
# 6. OVERLAY GENERATION
# ─────────────────────────────────────────────────────────────
def generate_overlay(original_bgr: np.ndarray,
                     mask: np.ndarray,
                     alpha: float = 0.45,
                     color: tuple  = (0, 255, 0)) -> np.ndarray:
    """
    Blends the segmentation mask onto the original image using
    alpha compositing.

    Particle regions are tinted with `color` (BGR).
    Non-particle regions remain unchanged.

    Returns the overlaid BGR image at the same resolution as
    the input original.
    """
    # Resize mask to match the original image resolution
    orig_h, orig_w = original_bgr.shape[:2]
    mask_resized = cv2.resize(mask, (orig_w, orig_h),
                              interpolation=cv2.INTER_NEAREST)

    # Create a solid-color layer for the particle regions
    color_layer         = np.zeros_like(original_bgr, dtype=np.uint8)
    particle_pixels     = mask_resized > 127
    color_layer[particle_pixels] = color          # fill detected regions

    # Alpha blend only where mask is active
    overlay = original_bgr.copy().astype(np.float32)
    blend_region = particle_pixels
    overlay[blend_region] = (
        (1 - alpha) * original_bgr[blend_region].astype(np.float32)
        + alpha     * color_layer[blend_region].astype(np.float32)
    )

    return overlay.astype(np.uint8)


# ─────────────────────────────────────────────────────────────
# 7. EXCEL EXPORT
# ─────────────────────────────────────────────────────────────
def save_excel_outputs(all_particles: list,
                       summary_rows: list,
                       eval_metrics: dict,
                       output_dir: Path) -> None:
    """
    Writes three structured Excel files:

    1. quantified_particles.xlsx  — one row per particle
    2. quantified_summary.xlsx    — one row per image
    3. evaluation_metrics.xlsx    — dataset-level KPIs
    """

    # ── 1. Per-particle data ────────────────────────────────
    df_particles = pd.DataFrame(all_particles, columns=[
        "image_name", "particle_id", "area_px",
        "bbox_x", "bbox_y", "bbox_w", "bbox_h"
    ])
    particles_path = output_dir / "quantified_particles.xlsx"
    with pd.ExcelWriter(particles_path, engine="openpyxl") as writer:
        df_particles.to_excel(writer, sheet_name="Particles", index=False)
        _autofit_columns(writer, "Particles", df_particles)
    print(f"[SAVED] {particles_path}")

    # ── 2. Per-image summary ────────────────────────────────
    df_summary = pd.DataFrame(summary_rows, columns=[
        "image_name", "particle_count",
        "total_area_px", "avg_particle_size_px"
    ])
    summary_path = output_dir / "quantified_summary.xlsx"
    with pd.ExcelWriter(summary_path, engine="openpyxl") as writer:
        df_summary.to_excel(writer, sheet_name="Summary", index=False)
        _autofit_columns(writer, "Summary", df_summary)
    print(f"[SAVED] {summary_path}")

    # ── 3. Evaluation metrics ───────────────────────────────
    df_eval = pd.DataFrame([eval_metrics])
    eval_path = output_dir / "evaluation_metrics.xlsx"
    with pd.ExcelWriter(eval_path, engine="openpyxl") as writer:
        df_eval.to_excel(writer, sheet_name="Metrics", index=False)
        _autofit_columns(writer, "Metrics", df_eval)
    print(f"[SAVED] {eval_path}")


def _autofit_columns(writer: pd.ExcelWriter,
                     sheet_name: str,
                     df: pd.DataFrame) -> None:
    """Auto-adjusts column widths in an openpyxl worksheet."""
    ws = writer.sheets[sheet_name]
    for col_cells in ws.columns:
        max_len = max(
            len(str(cell.value)) if cell.value is not None else 0
            for cell in col_cells
        )
        ws.column_dimensions[col_cells[0].column_letter].width = max_len + 4


# ─────────────────────────────────────────────────────────────
# 8. ANALYSIS GRAPHS
# ─────────────────────────────────────────────────────────────
def generate_graphs(all_particles: list,
                    summary_rows: list,
                    graphs_dir: Path,
                    dpi: int = 300) -> None:
    """
    Generates and saves two publication-ready plots:

    1. Histogram of individual particle sizes (area in px²)
    2. Bar chart of particle count distribution per image
    """

    # ── Plot 1: Particle Size Histogram ─────────────────────
    areas = [p["area_px"] for p in all_particles]

    fig1, ax1 = plt.subplots(figsize=(9, 5))
    if areas:
        ax1.hist(areas, bins=40, color="#2196F3", edgecolor="white",
                 linewidth=0.6, alpha=0.88)
        ax1.axvline(np.mean(areas), color="#FF5722", linestyle="--",
                    linewidth=1.6, label=f"Mean = {np.mean(areas):.1f} px²")
        ax1.axvline(np.median(areas), color="#4CAF50", linestyle=":",
                    linewidth=1.6, label=f"Median = {np.median(areas):.1f} px²")
        ax1.legend(fontsize=10)
    else:
        ax1.text(0.5, 0.5, "No particles detected",
                 ha="center", va="center", transform=ax1.transAxes, fontsize=12)

    ax1.set_title("Particle Size Distribution (Area in px²)",
                  fontsize=13, fontweight="bold", pad=12)
    ax1.set_xlabel("Particle Area (px²)", fontsize=11)
    ax1.set_ylabel("Frequency",           fontsize=11)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    fig1.tight_layout()
    fig1.savefig(graphs_dir / "particle_size_histogram.png",
                 dpi=dpi, bbox_inches="tight")
    plt.close(fig1)
    print(f"[SAVED] {graphs_dir / 'particle_size_histogram.png'}")

    # ── Plot 2: Particle Count per Image ────────────────────
    image_names = [r["image_name"] for r in summary_rows]
    counts      = [r["particle_count"] for r in summary_rows]

    # Trim long filenames for legibility on x-axis
    short_names = [
        n[:18] + "…" if len(n) > 20 else n for n in image_names
    ]

    fig2, ax2 = plt.subplots(figsize=(max(10, len(counts) * 0.55), 5))
    bar_colors = ["#66BB6A" if c > 0 else "#EF5350" for c in counts]
    bars = ax2.bar(range(len(counts)), counts,
                   color=bar_colors, edgecolor="white",
                   linewidth=0.5, width=0.65)

    # Value labels on bars
    for bar, count in zip(bars, counts):
        if count > 0:
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.3,
                str(count),
                ha="center", va="bottom",
                fontsize=7.5, color="#333333"
            )

    ax2.set_xticks(range(len(short_names)))
    ax2.set_xticklabels(short_names, rotation=45,
                        ha="right", fontsize=8)
    ax2.set_title("Particle Count per Image",
                  fontsize=13, fontweight="bold", pad=12)
    ax2.set_xlabel("Image",            fontsize=11)
    ax2.set_ylabel("Particle Count",   fontsize=11)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    legend_patches = [
        mpatches.Patch(color="#66BB6A", label="Particles detected"),
        mpatches.Patch(color="#EF5350", label="No particles detected"),
    ]
    ax2.legend(handles=legend_patches, fontsize=9, loc="upper right")

    fig2.tight_layout()
    fig2.savefig(graphs_dir / "particle_count_distribution.png",
                 dpi=dpi, bbox_inches="tight")
    plt.close(fig2)
    print(f"[SAVED] {graphs_dir / 'particle_count_distribution.png'}")


# ─────────────────────────────────────────────────────────────
# 9. MAIN PIPELINE
# ─────────────────────────────────────────────────────────────
def run_pipeline(cfg: dict) -> None:
    """
    Full Stage 1 pipeline:
    Image → Preprocess → Inference → Mask → Count →
    Overlay → Excel Reports → Analysis Graphs
    """
    start_time = datetime.now()
    print("\n" + "="*60)
    print("   STAGE 1 — MICROPLASTIC DETECTION PIPELINE")
    print(f"   Started: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)

    # ── Setup ──────────────────────────────────────────────
    dirs   = setup_output_dirs(cfg["output_dir"])
    model  = load_model(cfg)

    image_dir = Path(cfg["image_dir"])
    image_paths = sorted([
        p for p in image_dir.iterdir()
        if p.suffix.lower() in ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp')
    ])
    assert len(image_paths) > 0, \
        f"No images found in: {image_dir}. Check your image_dir path."

    print(f"[INFO] Images to process: {len(image_paths)}\n")

    # ── Accumulators ───────────────────────────────────────
    all_particles = []    # flat list for quantified_particles.xlsx
    summary_rows  = []    # per-image rows for quantified_summary.xlsx

    # ── Per-image loop ─────────────────────────────────────
    for img_path in tqdm(image_paths, desc="Processing", unit="img",
                         ncols=80, colour="green"):
        fname = img_path.name
        stem  = img_path.stem

        try:
            # 1. Preprocess
            tensor, original_bgr, resized_bgr = preprocess_image(
                img_path, cfg["img_size"]
            )

            # 2. Predict mask
            mask = predict_mask(
                model, tensor,
                device=cfg["device"],
                threshold=cfg["threshold"]
            )

            # 3. Save binary mask
            cv2.imwrite(str(dirs["masks"] / f"{stem}_mask.png"), mask)

            # 4. Count & quantify particles
            particles, n_particles, _ = count_particles(
                mask, min_area=cfg["min_particle_area"]
            )

            # 5. Save overlay
            overlay = generate_overlay(
                original_bgr, mask,
                alpha=cfg["overlay_alpha"],
                color=cfg["overlay_color"]
            )
            cv2.imwrite(str(dirs["overlays"] / f"{stem}_overlay.png"), overlay)

            # 6. Accumulate particle records
            for p in particles:
                all_particles.append({
                    "image_name": fname,
                    "particle_id": p["particle_id"],
                    "area_px":     p["area"],
                    "bbox_x":      p["bbox_x"],
                    "bbox_y":      p["bbox_y"],
                    "bbox_w":      p["bbox_w"],
                    "bbox_h":      p["bbox_h"],
                })

            # 7. Build per-image summary row
            total_area   = sum(p["area"] for p in particles)
            avg_size     = (total_area / n_particles) if n_particles > 0 else 0.0

            summary_rows.append({
                "image_name":          fname,
                "particle_count":      n_particles,
                "total_area_px":       total_area,
                "avg_particle_size_px": round(avg_size, 2),
            })

        except Exception as e:
            tqdm.write(f"[WARNING] Skipped {fname}: {e}")
            summary_rows.append({
                "image_name":          fname,
                "particle_count":      -1,
                "total_area_px":       -1,
                "avg_particle_size_px": -1,
            })
            continue

    # ── Dataset-level evaluation metrics ──────────────────
    processed = [r for r in summary_rows if r["particle_count"] >= 0]
    total_particles    = sum(r["particle_count"] for r in processed)
    avg_per_image      = (total_particles / len(processed)) if processed else 0.0
    all_areas          = [p["area_px"] for p in all_particles]

    eval_metrics = {
        "run_timestamp":            start_time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_images_processed":   len(processed),
        "total_images_skipped":     len(image_paths) - len(processed),
        "total_particles_detected": total_particles,
        "avg_particles_per_image":  round(avg_per_image, 2),
        "min_particle_area_filter": cfg["min_particle_area"],
        "detection_threshold":      cfg["threshold"],
        "mean_particle_size_px":    round(float(np.mean(all_areas)), 2) if all_areas else 0.0,
        "median_particle_size_px":  round(float(np.median(all_areas)), 2) if all_areas else 0.0,
        "max_particle_size_px":     int(max(all_areas)) if all_areas else 0,
        "min_particle_size_px":     int(min(all_areas)) if all_areas else 0,
    }

    # ── Save Excel outputs ─────────────────────────────────
    print("\n[INFO] Saving Excel reports...")
    save_excel_outputs(all_particles, summary_rows, eval_metrics, dirs["base"])

    # ── Generate graphs ────────────────────────────────────
    print("[INFO] Generating analysis graphs...")
    generate_graphs(all_particles, summary_rows, dirs["graphs"],
                    dpi=cfg["graph_dpi"])

    # ── Final summary ──────────────────────────────────────
    elapsed = (datetime.now() - start_time).seconds
    print("\n" + "="*60)
    print("   PIPELINE COMPLETE")
    print("="*60)
    print(f"  Images processed       : {eval_metrics['total_images_processed']}")
    print(f"  Total particles found  : {eval_metrics['total_particles_detected']}")
    print(f"  Avg particles / image  : {eval_metrics['avg_particles_per_image']}")
    print(f"  Mean particle size     : {eval_metrics['mean_particle_size_px']} px²")
    print(f"  Elapsed time           : {elapsed}s")
    print(f"  Outputs saved to       : {dirs['base'].resolve()}")
    print("="*60 + "\n")


# ─────────────────────────────────────────────────────────────
# 10. ENTRY POINT
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # ── INPUT FOLDER ─────────────────────────────
    input_path = input("\nEnter the IMAGE FOLDER path: ").strip()

    if not os.path.exists(input_path):
        print("[ERROR] Input path does not exist.")
        exit()

    # ── OUTPUT FOLDER ────────────────────────────
    output_path = input("\nEnter the OUTPUT FOLDER path: ").strip()

    # If folder doesn't exist → create it
    if not os.path.exists(output_path):
        os.makedirs(output_path)
        print(f"[INFO] Created output folder: {output_path}")

    # ── UPDATE CONFIG ────────────────────────────
    CONFIG["image_dir"] = input_path
    CONFIG["output_dir"] = output_path

    print(f"\n[INFO] Using input : {input_path}")
    print(f"[INFO] Saving to   : {output_path}")

    run_pipeline(CONFIG)