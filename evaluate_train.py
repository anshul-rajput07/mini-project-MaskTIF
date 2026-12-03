
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

# ---------------- CONFIGURATION ----------------

BASE = Path(__file__).resolve().parent
TEST_DIR = BASE / "processed_dataset" / "test"
MODEL_PATH = BASE / "checkpoints" / "masktif_unet_best.pth"

OUTPUT_DIR = BASE / "training_evaluation_results"
COMPARISON_DIR = OUTPUT_DIR / "comparisons"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- MODEL ARCHITECTURE ----------------

class Block(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.layers(x)


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.enc1 = Block(3, 32)
        self.enc2 = Block(32, 64)
        self.enc3 = Block(64, 128)
        self.enc4 = Block(128, 256)
        self.bottleneck = Block(256, 384)
        self.dec4 = Block(640, 256)
        self.dec3 = Block(384, 128)
        self.dec2 = Block(192, 64)
        self.dec1 = Block(96, 32)
        self.final = nn.Sequential(
            nn.Conv2d(32, 3, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = F.interpolate(b, size=e4.shape[2:],
                           mode="bilinear", align_corners=False)
        d4 = self.dec4(torch.cat([d4, e4], dim=1))

        d3 = F.interpolate(d4, size=e3.shape[2:],
                           mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = F.interpolate(d3, size=e2.shape[2:],
                           mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = F.interpolate(d2, size=e1.shape[2:],
                           mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return self.final(d1)


# ---------------- METRICS ----------------

def calculate_metrics(pred, target):
    pred = pred.astype(np.float32) / 255.0
    target = target.astype(np.float32) / 255.0

    mse = np.mean((pred - target) ** 2)
    mae = np.mean(np.abs(pred - target))

    psnr = 10 * np.log10(1.0 / max(mse, 1e-12))

    # SSIM calculated channel-wise using Gaussian windows
    scores = []

    for channel in range(3):
        x = pred[:, :, channel]
        y = target[:, :, channel]

        mu_x = cv2.GaussianBlur(x, (11, 11), 1.5)
        mu_y = cv2.GaussianBlur(y, (11, 11), 1.5)

        mu_x2 = mu_x ** 2
        mu_y2 = mu_y ** 2
        mu_xy = mu_x * mu_y

        sigma_x = cv2.GaussianBlur(x * x, (11, 11), 1.5) - mu_x2
        sigma_y = cv2.GaussianBlur(y * y, (11, 11), 1.5) - mu_y2
        sigma_xy = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mu_xy

        c1 = 0.01 ** 2
        c2 = 0.03 ** 2

        numerator = (2 * mu_xy + c1) * (2 * sigma_xy + c2)
        denominator = (mu_x2 + mu_y2 + c1) * (
            sigma_x + sigma_y + c2
        )

        scores.append(np.mean(numerator / (denominator + 1e-12)))

    return mae, psnr, float(np.mean(scores))


# ---------------- MAIN EVALUATION ----------------

def main():
    input_dir = TEST_DIR / "input"
    target_dir = TEST_DIR / "target"

    OUTPUT_DIR.mkdir(exist_ok=True)
    COMPARISON_DIR.mkdir(exist_ok=True)

    inputs = sorted(input_dir.glob("*.png"))
    targets = sorted(target_dir.glob("*.png"))

    input_map = {p.name: p for p in inputs}
    target_map = {p.name: p for p in targets}

    common_names = sorted(set(input_map) & set(target_map))

    if not common_names:
        raise RuntimeError("No matching input-target image pairs found.")

    print("Device:", DEVICE)
    print("Matching test pairs:", len(common_names))

    model = UNet().to(DEVICE)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    state = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state)
    model.eval()

    rows = []
    saved_comparisons = 0

    with torch.inference_mode():
        for index, name in enumerate(tqdm(common_names, desc="Evaluating")):

            input_image = Image.open(input_map[name]).convert("RGB")
            target_image = Image.open(target_map[name]).convert("RGB")

            input_array = np.asarray(
                input_image.resize((256, 256)),
                dtype=np.float32
            ) / 255.0

            target_array = np.asarray(
                target_image.resize((256, 256)),
                dtype=np.uint8
            )

            tensor = torch.from_numpy(input_array)
            tensor = tensor.permute(2, 0, 1).unsqueeze(0).to(DEVICE)

            prediction = model(tensor)

            pred_array = (
                prediction.squeeze(0)
                .permute(1, 2, 0)
                .cpu()
                .numpy() * 255
            ).clip(0, 255).astype(np.uint8)

            mae, psnr, ssim = calculate_metrics(
                pred_array, target_array
            )

            rows.append({
                "image": name,
                "MAE": mae,
                "PSNR": psnr,
                "SSIM": ssim
            })

            # Save 12 comparison images
            if saved_comparisons < 12:
                comparison = np.concatenate(
                    [
                        input_array * 255,
                        pred_array,
                        target_array
                    ],
                    axis=1
                ).astype(np.uint8)

                Image.fromarray(comparison).save(
                    COMPARISON_DIR / f"comparison_{name}"
                )
                saved_comparisons += 1

    # Save individual results
    csv_path = OUTPUT_DIR / "evaluation_metrics.csv"

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image", "MAE", "PSNR", "SSIM"]
        )
        writer.writeheader()
        writer.writerows(rows)

    # Calculate averages
    avg_mae = np.mean([r["MAE"] for r in rows])
    avg_psnr = np.mean([r["PSNR"] for r in rows])
    avg_ssim = np.mean([r["SSIM"] for r in rows])

    print("\n" + "=" * 45)
    print("MASKTIF MODEL EVALUATION RESULTS")
    print("=" * 45)
    print("Images evaluated:", len(rows))
    print(f"Average MAE:  {avg_mae:.6f}")
    print(f"Average PSNR: {avg_psnr:.4f} dB")
    print(f"Average SSIM: {avg_ssim:.6f}")
    print("=" * 45)

    print("\nSaved results:")
    print(csv_path)
    print(COMPARISON_DIR)


if __name__ == "__main__":
    main()

