# ============================================================
# DeepLabV3+ for Microplastic Segmentation (SEM Images)
# Architecture : DeepLabV3+ | Encoder: ResNet34 | Binary Seg.
# Fixed: Augmentation, Per-Image Metrics, Early Stopping
# ============================================================

import os
import random
import numpy as np
from PIL import Image
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms.functional as TF
from torchvision import transforms

import segmentation_models_pytorch as smp
from segmentation_models_pytorch.losses import DiceLoss

# ─────────────────────────────────────────────────────────────
# 0. REPRODUCIBILITY
# ─────────────────────────────────────────────────────────────
SEED = 42

def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False

set_seed()

# ─────────────────────────────────────────────────────────────
# 1. CONFIGURATION
# ─────────────────────────────────────────────────────────────
CONFIG = {
    "image_dir": r"C:\Users\rohit\Desktop\Major Project\Dataset total\augmented\images",
    "mask_dir":  r"C:\Users\rohit\Desktop\Major Project\Dataset total\augmented\masks",
    "img_size":        512,
    "in_channels":     3,
    "num_classes":     1,
    "encoder":         "resnet34",
    "encoder_weights": "imagenet",
    "batch_size":      4,
    "num_epochs":      50,
    "learning_rate":   1e-4,
    "train_split":     0.75,
    "val_split":       0.15,
    "test_split":      0.10,
    "device":          "cuda" if torch.cuda.is_available() else "cpu",
    "save_path":       "best_deeplabv3plus_model.pth",
    "num_workers":     2,
    "early_stop_patience": 10,   # ← NEW
}

print(f"[INFO] Using device: {CONFIG['device']}")

# ─────────────────────────────────────────────────────────────
# 2. DATASET CLASS
# ─────────────────────────────────────────────────────────────
class MicroplasticDataset(Dataset):
    """
    Reusable dataset class for binary segmentation.
    Compatible with U-Net++ and DeepLabV3+ pipelines.
    Set augment=True only for the training split.
    """
    def __init__(self, image_dir: str, mask_dir: str,
                 filenames: list,
                 img_size: int = 512,
                 augment: bool = False):
        self.image_dir = Path(image_dir)
        self.mask_dir  = Path(mask_dir)
        self.filenames = filenames          # pre-split filenames passed in
        self.img_size  = img_size
        self.augment   = augment

        assert len(self.filenames) > 0, "No filenames provided."

        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std =[0.229, 0.224, 0.225]
        )

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fname = self.filenames[idx]

        image = Image.open(self.image_dir / fname).convert("RGB")
        mask  = Image.open(self.mask_dir  / fname).convert("L")

        image = image.resize((self.img_size, self.img_size), Image.BILINEAR)
        mask  = mask.resize( (self.img_size, self.img_size), Image.NEAREST)

        # ── FIX 1: augmentation applied only when self.augment is True ──
        if self.augment:
            image, mask = self._augment(image, mask)

        image = TF.to_tensor(image)
        mask  = TF.to_tensor(mask)

        image = self.normalize(image)
        mask  = (mask > 0.5).float()       # strictly binary: 0 or 1

        return image, mask

    def _augment(self, image: Image.Image, mask: Image.Image):
        """Consistent geometric augmentations for image–mask pairs."""
        if random.random() > 0.5:
            image, mask = TF.hflip(image), TF.hflip(mask)
        if random.random() > 0.5:
            image, mask = TF.vflip(image), TF.vflip(mask)
        if random.random() > 0.5:
            angle = random.choice([90, 180, 270])
            image, mask = TF.rotate(image, angle), TF.rotate(mask, angle)
        return image, mask


# ─────────────────────────────────────────────────────────────
# 3. DATA SPLIT  ← FIX 1 CORE: separate dataset instances
# ─────────────────────────────────────────────────────────────
def get_dataloaders(cfg: dict):
    """
    Split filenames first, then instantiate separate Dataset objects
    so augmentation applies ONLY to the training set.
    """
    image_dir = Path(cfg["image_dir"])
    all_files = sorted([
        f.name for f in image_dir.iterdir()
        if f.suffix.lower() in ('.png', '.jpg', '.jpeg', '.tif', '.tiff')
    ])

    total   = len(all_files)
    n_train = int(total * cfg["train_split"])
    n_val   = int(total * cfg["val_split"])
    n_test  = total - n_train - n_val

    # Reproducible shuffle
    rng = random.Random(SEED)
    shuffled = all_files.copy()
    rng.shuffle(shuffled)

    train_files = shuffled[:n_train]
    val_files   = shuffled[n_train : n_train + n_val]
    test_files  = shuffled[n_train + n_val :]

    print(f"[INFO] Split → Train: {len(train_files)} | "
          f"Val: {len(val_files)} | Test: {len(test_files)}")

    # ── Separate instances with correct augment flags ──
    train_dataset = MicroplasticDataset(
        cfg["image_dir"], cfg["mask_dir"],
        filenames=train_files, img_size=cfg["img_size"],
        augment=True           # ✅ augmentation ON for training
    )
    val_dataset = MicroplasticDataset(
        cfg["image_dir"], cfg["mask_dir"],
        filenames=val_files,  img_size=cfg["img_size"],
        augment=False          # ✅ augmentation OFF for validation
    )
    test_dataset = MicroplasticDataset(
        cfg["image_dir"], cfg["mask_dir"],
        filenames=test_files, img_size=cfg["img_size"],
        augment=False          # ✅ augmentation OFF for test
    )

    train_loader = DataLoader(train_dataset, batch_size=cfg["batch_size"],
                              shuffle=True,  num_workers=cfg["num_workers"],
                              pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=cfg["batch_size"],
                              shuffle=False, num_workers=cfg["num_workers"],
                              pin_memory=True)
    test_loader  = DataLoader(test_dataset,  batch_size=cfg["batch_size"],
                              shuffle=False, num_workers=cfg["num_workers"],
                              pin_memory=True)

    return train_loader, val_loader, test_loader


# ─────────────────────────────────────────────────────────────
# 4. MODEL
# ─────────────────────────────────────────────────────────────
def build_model(cfg: dict) -> nn.Module:
    model = smp.DeepLabV3Plus(
        encoder_name    = cfg["encoder"],
        encoder_weights = cfg["encoder_weights"],
        in_channels     = cfg["in_channels"],
        classes         = cfg["num_classes"],
        activation      = None,    # raw logits → BCEWithLogitsLoss handles sigmoid
    )
    return model.to(cfg["device"])


# ─────────────────────────────────────────────────────────────
# 5. HYBRID LOSS
# ─────────────────────────────────────────────────────────────
class HybridLoss(nn.Module):
    """
    Loss = DiceLoss + BCEWithLogitsLoss
    DiceLoss    → optimizes region overlap (handles class imbalance)
    BCEWithLogits → stable pixel-level binary classification
    """
    def __init__(self):
        super().__init__()
        self.dice_loss = DiceLoss(mode="binary", from_logits=True)
        self.bce_loss  = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
        return self.dice_loss(logits, targets) + self.bce_loss(logits, targets)


# ─────────────────────────────────────────────────────────────
# 6. METRICS  ← FIX 2: per-image computation, then batch average
# ─────────────────────────────────────────────────────────────
def compute_metrics(logits: torch.Tensor,
                    targets: torch.Tensor,
                    threshold: float = 0.5) -> dict:
    """
    Compute IoU and Dice per image in the batch, then return the mean.
    This is standard for research reporting and avoids large-batch bias.
    """
    preds = (torch.sigmoid(logits) > threshold).float()  # [B, 1, H, W]

    batch_iou  = []
    batch_dice = []

    for pred, target in zip(preds, targets):     # iterate per image
        tp = (pred * target).sum()
        fp = (pred * (1 - target)).sum()
        fn = ((1 - pred) * target).sum()

        iou  = (tp + 1e-7) / (tp + fp + fn + 1e-7)
        dice = (2 * tp + 1e-7) / (2 * tp + fp + fn + 1e-7)

        batch_iou.append(iou.item())
        batch_dice.append(dice.item())

    return {
        "iou":  np.mean(batch_iou),
        "dice": np.mean(batch_dice),
    }


# ─────────────────────────────────────────────────────────────
# 7. TRAINING LOOP
# ─────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0

    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss   = criterion(logits, masks)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss  = 0.0
    all_iou     = []
    all_dice    = []

    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        logits  = model(images)
        loss    = criterion(logits, masks)
        metrics = compute_metrics(logits, masks)   # per-image averaged

        total_loss  += loss.item()
        all_iou.extend( [metrics["iou"]] )
        all_dice.extend([metrics["dice"]])

    return {
        "loss": total_loss / len(loader),
        "iou":  np.mean(all_iou),
        "dice": np.mean(all_dice),
    }


# ─────────────────────────────────────────────────────────────
# 8. MAIN TRAINING PIPELINE  ← FIX 3: early stopping added
# ─────────────────────────────────────────────────────────────
def train(cfg: dict):
    train_loader, val_loader, test_loader = get_dataloaders(cfg)

    model     = build_model(cfg)
    criterion = HybridLoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5
    )

    best_val_iou     = 0.0
    patience_counter = 0                              # ← FIX 3
    patience         = cfg["early_stop_patience"]     # ← FIX 3

    history = {"train_loss": [], "val_loss": [], "val_iou": [], "val_dice": []}

    print("\n" + "="*70)
    print(f"{'Epoch':>6} | {'Train Loss':>10} | {'Val Loss':>8} | "
          f"{'Val IoU':>8} | {'Val Dice':>9} | {'Patience':>8}")
    print("="*70)

    for epoch in range(1, cfg["num_epochs"] + 1):

        train_loss  = train_one_epoch(model, train_loader, optimizer,
                                      criterion, cfg["device"])
        val_metrics = validate(model, val_loader, criterion, cfg["device"])

        scheduler.step(val_metrics["iou"])

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_metrics["loss"])
        history["val_iou"].append(val_metrics["iou"])
        history["val_dice"].append(val_metrics["dice"])

        # ── FIX 3: patience tracking ──────────────────────────
        if val_metrics["iou"] > best_val_iou:
            best_val_iou     = val_metrics["iou"]
            patience_counter = 0

            torch.save({
                "epoch":             epoch,
                "model_state_dict":  model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_iou":           best_val_iou,
                "val_dice":          val_metrics["dice"],
                "config":            cfg,
            }, cfg["save_path"])

            saved_marker = " ✅ saved"
        else:
            patience_counter += 1
            saved_marker = ""

        print(f"{epoch:>6} | {train_loss:>10.4f} | {val_metrics['loss']:>8.4f} | "
              f"{val_metrics['iou']:>8.4f} | {val_metrics['dice']:>9.4f} | "
              f"{patience_counter:>5}/{patience}{saved_marker}")

        # ── Early stopping trigger ────────────────────────────
        if patience_counter >= patience:
            print(f"\n⛔ Early stopping triggered at epoch {epoch}. "
                  f"No Val IoU improvement for {patience} consecutive epochs.")
            break

    print("="*70)

    # ── FINAL TEST EVALUATION ─────────────────────────────────
    print("\n[INFO] Loading best model for final test evaluation...")
    checkpoint = torch.load(cfg["save_path"], map_location=cfg["device"])
    model.load_state_dict(checkpoint["model_state_dict"])

    test_metrics = validate(model, test_loader, criterion, cfg["device"])

    print("\n" + "="*42)
    print("         FINAL TEST RESULTS")
    print("="*42)
    print(f"  Test IoU   : {test_metrics['iou']:.4f}")
    print(f"  Test Dice  : {test_metrics['dice']:.4f}")
    print(f"  Test Loss  : {test_metrics['loss']:.4f}")
    print(f"  Best epoch : {checkpoint['epoch']}")
    print("="*42)

    return model, history, test_metrics


# ─────────────────────────────────────────────────────────────
# 9. ENTRY POINT
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    model, history, test_results = train(CONFIG)
