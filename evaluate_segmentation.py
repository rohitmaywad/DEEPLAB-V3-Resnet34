# evaluate_segmentation.py 


import os
import cv2
import numpy as np

# -------- FUNCTIONS --------

def load_mask(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    return (img > 127).astype(np.uint8)


def compute_iou(pred, gt):
    intersection = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()

    if union == 0:
        return 1.0

    return intersection / union


def compute_dice(pred, gt):
    intersection = np.logical_and(pred, gt).sum()

    if (pred.sum() + gt.sum()) == 0:
        return 1.0

    return (2 * intersection) / (pred.sum() + gt.sum())


# -------- MAIN --------

def evaluate():

    print("\nEnter paths for evaluation:\n")

    GT_DIR = input("👉 Enter GROUND TRUTH folder path: ").strip()
    PRED_DIR = input("👉 Enter PREDICTED MASKS folder path: ").strip()

    # Validate paths
    if not os.path.exists(GT_DIR):
        print(f"[ERROR] Ground truth path not found: {GT_DIR}")
        return

    if not os.path.exists(PRED_DIR):
        print(f"[ERROR] Predicted path not found: {PRED_DIR}")
        return

    gt_files = sorted(os.listdir(GT_DIR))

    iou_scores = []
    dice_scores = []

    print("\nEvaluating...\n")

    for file in gt_files:
        gt_path = os.path.join(GT_DIR, file)
        pred_name = file.replace(".png", "_mask.png")
        pred_path = os.path.join(PRED_DIR, pred_name)

        if not os.path.exists(pred_path):
            print(f"[SKIP] Missing prediction for: {file}")
            continue

        gt = load_mask(gt_path)
        pred = load_mask(pred_path)

        # Resize if mismatch
        if gt.shape != pred.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]))

        iou = compute_iou(pred, gt)
        dice = compute_dice(pred, gt)

        iou_scores.append(iou)
        dice_scores.append(dice)

        print(f"{file} → IoU: {iou:.4f}, Dice: {dice:.4f}")

    # -------- FINAL RESULTS --------
    print("\n==============================")
    print(" FINAL RESULTS")
    print("==============================")

    if len(iou_scores) == 0:
        print("No valid images evaluated.")
        return

    print(f"Mean IoU  : {np.mean(iou_scores):.4f}")
    print(f"Mean Dice : {np.mean(dice_scores):.4f}")
    print("==============================\n")


if __name__ == "__main__":
    evaluate()