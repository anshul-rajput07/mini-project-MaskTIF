
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from PIL import Image
from tqdm import tqdm

# ---------------- CONFIG ----------------
DATA = Path("processed_dataset")
OUTPUT = Path("checkpoints")
OUTPUT.mkdir(exist_ok=True)

BATCH_SIZE = 2
EPOCHS = 20
LEARNING_RATE = 0.0002
IMAGE_SIZE = 256

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

# ---------------- DATASET ----------------
class ThermalDataset(Dataset):
    def __init__(self, split):
        self.input_dir = DATA / split / "input"
        self.target_dir = DATA / split / "target"
        self.files = sorted(
            p.name for p in self.input_dir.glob("*.png")
            if (self.target_dir / p.name).exists()
        )

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        name = self.files[index]

        x = Image.open(self.input_dir / name).convert("RGB")
        y = Image.open(self.target_dir / name).convert("RGB")

        # Convert RGB images to tensors in [0, 1]
        import numpy as np
        x = torch.from_numpy(np.array(x).copy()).permute(2, 0, 1).float() / 255
        y = torch.from_numpy(np.array(y).copy()).permute(2, 0, 1).float() / 255

        return x, y

# ---------------- U-NET ----------------
class Block(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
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

        self.dec4 = Block(384 + 256, 256)
        self.dec3 = Block(256 + 128, 128)
        self.dec2 = Block(128 + 64, 64)
        self.dec1 = Block(64 + 32, 32)

        self.final = nn.Sequential(
            nn.Conv2d(32, 3, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = nn.functional.interpolate(b, size=e4.shape[2:], mode="bilinear", align_corners=False)
        d4 = self.dec4(torch.cat([d4, e4], dim=1))

        d3 = nn.functional.interpolate(d4, size=e3.shape[2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = nn.functional.interpolate(d3, size=e2.shape[2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = nn.functional.interpolate(d2, size=e1.shape[2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return self.final(d1)

# ---------------- LOAD DATA ----------------
train_ds = ThermalDataset("train")
val_ds = ThermalDataset("validation")

if len(train_ds) == 0 or len(val_ds) == 0:
    raise RuntimeError("Training or validation dataset is empty.")

train_loader = DataLoader(
    train_ds, batch_size=BATCH_SIZE, shuffle=True,
    num_workers=0, pin_memory=(device.type == "cuda")
)
val_loader = DataLoader(
    val_ds, batch_size=BATCH_SIZE, shuffle=False,
    num_workers=0, pin_memory=(device.type == "cuda")
)

print("Training pairs:", len(train_ds))
print("Validation pairs:", len(val_ds))

# ---------------- TRAIN ----------------
model = UNet().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
criterion = nn.L1Loss()

scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))
best_loss = float("inf")

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0

    progress = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")

    for x, y in progress:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
            prediction = model(x)
            loss = criterion(prediction, y)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        train_loss += loss.item()
        progress.set_postfix(loss=f"{loss.item():.4f}")

    train_loss /= len(train_loader)

    model.eval()
    val_loss = 0.0

    with torch.no_grad():
        for x, y in tqdm(val_loader, desc="Validation"):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                prediction = model(x)
                loss = criterion(prediction, y)

            val_loss += loss.item()

    val_loss /= len(val_loader)

    print(
        f"\nEpoch {epoch+1}: "
        f"train L1={train_loss:.5f} | validation L1={val_loss:.5f}"
    )

    if val_loss < best_loss:
        best_loss = val_loss
        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "validation_loss": best_loss,
        }, OUTPUT / "masktif_unet_best.pth")

        print("Saved new best model!")

print("\nTraining complete.")
print("Best validation loss:", best_loss)
print("Model:", (OUTPUT / "masktif_unet_best.pth").resolve())
