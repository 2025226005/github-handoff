import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from torchvision import transforms
# spectral_norm은 지웠으므로 import에서 빼셔도 됩니다.
from torchvision.models import vgg19, VGG19_Weights
from torch.amp import autocast, GradScaler
from torchmetrics.image import StructuralSimilarityIndexMeasure
from contextlib import nullcontext

# 사용자가 작성한 모듈 import
from src.dataset import DisasterDataset
from src.model import UNetGenerator

# =========================================================
# 1. Setup & Hyperparameters
# =========================================================
os.makedirs("results_gray", exist_ok=True)
os.makedirs("checkpoints_gray", exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 🌟 1. CuDNN 충돌 방지 (True -> False)
torch.backends.cudnn.benchmark = False 

lr = 2e-4
batch_size = 4
epochs = 500

LAMBDA_L1 = 100
LAMBDA_PERC = 1
LAMBDA_FM = 0

# 🌟 2 & 3. 데이터 짝짝이 현상 방지 & RandomCrop 제거
# 무작위성을 없애고 512x512 고정 크기로 줄이기만 하면 post와 pre가 똑같이 변환됩니다.
transform = transforms.Compose([
    transforms.Resize((512, 512)), 
    transforms.Grayscale(1),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# =========================================================
# 2. Loss Functions (Deep VGG + Smooth L1)
# =========================================================
class DeepVGGPerceptualLoss(nn.Module):
    def __init__(self, device):
        super().__init__()
        vgg_pretrained = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features.to(device)
        vgg_pretrained.eval()
        for p in vgg_pretrained.parameters():
            p.requires_grad = False

        self.slice1 = torch.nn.Sequential()
        self.slice2 = torch.nn.Sequential()
        self.slice3 = torch.nn.Sequential()
        self.slice4 = torch.nn.Sequential()
        self.slice5 = torch.nn.Sequential()

        for x in range(2):         self.slice1.add_module(str(x), vgg_pretrained[x])
        for x in range(2, 7):      self.slice2.add_module(str(x), vgg_pretrained[x])
        for x in range(7, 16):     self.slice3.add_module(str(x), vgg_pretrained[x])
        for x in range(16, 25):    self.slice4.add_module(str(x), vgg_pretrained[x])
        for x in range(25, 34):    self.slice5.add_module(str(x), vgg_pretrained[x])

        mean_tensor = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
        std_tensor  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)
        self.register_buffer("mean", mean_tensor)
        self.register_buffer("std", std_tensor)

    def forward(self, fake, real):
        if fake.shape[1] == 1:
            fake_3c = fake.repeat(1, 3, 1, 1)
            real_3c = real.repeat(1, 3, 1, 1)
        else:
            fake_3c = fake
            real_3c = real

        fake_01 = (fake_3c + 1) / 2.0
        real_01 = (real_3c + 1) / 2.0
        fake_norm = (fake_01 - self.mean) / self.std
        real_norm = (real_01 - self.mean) / self.std

        loss = 0.0
        h_fake = fake_norm; h_real = real_norm
        
        h_fake = self.slice1(h_fake); h_real = self.slice1(h_real)
        loss += nn.functional.l1_loss(h_fake, h_real)
        h_fake = self.slice2(h_fake); h_real = self.slice2(h_real)
        loss += nn.functional.l1_loss(h_fake, h_real)
        h_fake = self.slice3(h_fake); h_real = self.slice3(h_real)
        loss += nn.functional.l1_loss(h_fake, h_real)
        h_fake = self.slice4(h_fake); h_real = self.slice4(h_real)
        loss += nn.functional.l1_loss(h_fake, h_real)
        h_fake = self.slice5(h_fake); h_real = self.slice5(h_real)
        loss += nn.functional.l1_loss(h_fake, h_real)

        return loss / 5.0

criterion_perc = DeepVGGPerceptualLoss(device).to(device)
criterion_L1 = nn.SmoothL1Loss(beta=1.0) 

ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)

# =========================================================
# 3. Discriminator & Helpers
# =========================================================
class DeepDiscriminator(nn.Module):
    def __init__(self, in_channels=1):
        super().__init__()
        # 🌟 4. 판별자 충돌 방지 (spectral_norm 제거)
        self.block1 = nn.Sequential(nn.Conv2d(in_channels * 2, 64, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True))
        self.block2 = nn.Sequential(nn.Conv2d(64, 128, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True))
        self.block3 = nn.Sequential(nn.Conv2d(128, 256, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True))
        self.block4 = nn.Sequential(nn.Conv2d(256, 512, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True))
        self.final = nn.Conv2d(512, 1, 4, 1, 1)

    def forward(self, post, pre):
        x = torch.cat([post, pre], dim=1)
        features = []
        x = self.block1(x); features.append(x)
        x = self.block2(x); features.append(x)
        x = self.block3(x); features.append(x)
        x = self.block4(x); features.append(x)
        out = self.final(x)
        return out, features

def feature_matching_loss(real_feats, fake_feats):
    loss = 0.0
    for r, f in zip(real_feats, fake_feats):
        loss += nn.functional.l1_loss(f, r)
    return loss / len(real_feats)

def hinge_d_loss(real_out, fake_out):
    loss_real = torch.mean(torch.relu(1.0 - real_out))
    loss_fake = torch.mean(torch.relu(1.0 + fake_out))
    return loss_real + loss_fake

def hinge_g_loss(fake_out):
    return -torch.mean(fake_out)

# =========================================================
# 4. Init & Loop
# =========================================================
dataset = DisasterDataset(os.environ.get("CMDD_DATA_ROOT", "data/train2"), transform)
loader = DataLoader(
    dataset,
    batch_size=batch_size,
    shuffle=True,
    # 🌟 5. WSL 무한 로딩 해결 (num_workers=0, persistent_workers=False)
    num_workers=0,
    pin_memory=(device.type == "cuda"),
    persistent_workers=False
)

try:
    G = UNetGenerator(input_nc=1, output_nc=1).to(device)
except:
    G = UNetGenerator().to(device)

D = DeepDiscriminator(in_channels=1).to(device)

opt_G = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
opt_D = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))

# 🌟 6. 수학 오류 폭파 방지 (amp 강제 종료)
amp_enabled = False
scaler = GradScaler("cuda", enabled=amp_enabled)
autocast_ctx = (lambda: autocast("cuda")) if amp_enabled else (lambda: nullcontext())

best_l1 = float("inf")

print("🏁 Deep-Structure Training Started (Saving Best L1)...")
print(f"🔧 Params: L1={LAMBDA_L1} | PERC={LAMBDA_PERC} | FM={LAMBDA_FM}")

for ep in range(epochs):
    G.train(); D.train()

    run_total = 0.0
    run_l1 = 0.0
    run_perc = 0.0
    run_ssim = 0.0

    for i, batch in enumerate(loader):
        post = batch["post"].to(device, non_blocking=True)
        pre  = batch["pre"].to(device, non_blocking=True)

        # ----------------------
        # 1. Train Discriminator
        # ----------------------
        opt_D.zero_grad(set_to_none=True)
        with torch.no_grad():
            fake_pre_d = G(post)

        with autocast_ctx():
            real_out, _ = D(post, pre)
            fake_out, _ = D(post, fake_pre_d)
            loss_D = hinge_d_loss(real_out, fake_out)

        scaler.scale(loss_D).backward()
        scaler.step(opt_D)

        # ----------------------
        # 2. Train Generator
        # ----------------------
        opt_G.zero_grad(set_to_none=True)
        with autocast_ctx():
            fake_pre = G(post)
            fake_out_g, fake_feats = D(post, fake_pre)

            l_gan = hinge_g_loss(fake_out_g)
            l_l1 = criterion_L1(fake_pre, pre) * LAMBDA_L1
            l_perc = criterion_perc(fake_pre, pre) * LAMBDA_PERC

            if LAMBDA_FM != 0:
                with torch.no_grad():
                    _, real_feats = D(post, pre)
                l_fm = feature_matching_loss(real_feats, fake_feats) * LAMBDA_FM
            else:
                l_fm = torch.zeros((), device=device)

            loss_G = l_gan + l_l1 + l_perc + l_fm

        scaler.scale(loss_G).backward()
        scaler.step(opt_G)
        scaler.update()

        # Monitoring
        with torch.no_grad():
            fake_norm = (fake_pre.detach() + 1) / 2
            real_norm = (pre.detach() + 1) / 2
            batch_ssim = ssim_metric(fake_norm, real_norm)
            
        run_ssim += float(batch_ssim.item())
        run_total += float(loss_G.item())
        run_l1    += float(l_l1.item())
        run_perc  += float(l_perc.item())

    # Average Stats
    avg_total = run_total / len(loader)
    avg_l1    = run_l1 / len(loader)
    avg_perc  = run_perc / len(loader)
    avg_ssim  = run_ssim / len(loader)

    print(f"[Ep {ep}] Total:{avg_total:.2f} | L1:{avg_l1:.2f} | Perc:{avg_perc:.2f} | SSIM:{avg_ssim:.4f}")

    # Save Image
    save_image(fake_pre, f"results_gray/fake_ep_{ep}.png", normalize=True)

    # Save Best Model (L1 기준)
    if avg_l1 < best_l1:
        best_l1 = avg_l1
        torch.save({"G": G.state_dict()}, "checkpoints_gray/best_G_L1.pth")
        print(f"  -> Best L1 Model Saved! ({best_l1:.4f})")

    # Regular Backup
    if ep % 5 == 0:
        torch.save({"G": G.state_dict()}, f"checkpoints_gray/G_ep{ep}.pth")

print("Training finished.")
