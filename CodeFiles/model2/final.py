#  FULL SUPER-RESOLUTION NOTEBOOK (4×) with RRDB + Attention + (Smoothed Output Version)

#  Imports
import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torchvision.utils import save_image
from PIL import Image, ImageFilter
from tqdm import tqdm
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import numpy as np

#  Model Components (RRDB + Attention + Smoothed Upsample)

class ResidualDenseBlock(nn.Module):
    def __init__(self, channels=64, growth_channels=32):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, growth_channels, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(growth_channels, growth_channels, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(growth_channels, channels, 3, 1, 1)
        )

    def forward(self, x):
        return x + self.layers(x)

class RRDB(nn.Module):
    def __init__(self, channels=64):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(channels)
        self.rdb2 = ResidualDenseBlock(channels)
        self.rdb3 = ResidualDenseBlock(channels)

    def forward(self, x):
        return x + self.rdb3(self.rdb2(self.rdb1(x)))

class SpatialAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, 7, padding=3)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        return x * self.sigmoid(self.conv(x_cat))

class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class DiffusionBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.spatial_attn = SpatialAttention(channels)
        self.channel_attn = ChannelAttention(channels)

    def forward(self, x):
        return self.channel_attn(self.spatial_attn(x))

class SuperResolutionModel(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, num_features=64, num_rrdb=5):
        super().__init__()
        self.conv_first = nn.Conv2d(in_channels, num_features, 3, 1, 1)
        self.rrdb_blocks = nn.Sequential(*[RRDB(num_features) for _ in range(num_rrdb)])
        self.diffusion = DiffusionBlock(num_features)
        self.upsample = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(num_features, num_features, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(num_features, out_channels, 3, 1, 1)
        )

    def forward(self, x):
        x = self.conv_first(x)
        x = self.rrdb_blocks(x)
        x = self.diffusion(x)
        return self.upsample(x)

#  Dataset Class for 96x96 LR → 384x384 HR
class DIV2KDataset(Dataset):
    def __init__(self, hr_dir, patch_size=384, scale=4, sigma=1.0, haze_intensity=0.005):
        super().__init__()
        self.hr_paths = sorted([
            os.path.join(hr_dir, x) for x in os.listdir(hr_dir)
            if os.path.isfile(os.path.join(hr_dir, x)) and x.lower().endswith(('.png', '.jpg', '.jpeg'))
        ])
        self.patch_size = patch_size
        self.scale = scale
        self.sigma = sigma
        self.haze_intensity = haze_intensity

        self.hr_transform = transforms.Compose([
            transforms.CenterCrop(patch_size),
            transforms.ToTensor()
        ])

    def degrade(self, hr_tensor):
        to_pil = transforms.ToPILImage()
        to_tensor = transforms.ToTensor()
        hr_image = to_pil(hr_tensor)

        lr_size = (self.patch_size // self.scale, self.patch_size // self.scale)
        lr = hr_image.resize(lr_size, Image.BICUBIC)
        lr = lr.filter(ImageFilter.GaussianBlur(radius=1.0))

        lr_tensor = to_tensor(lr)
        noise = torch.randn_like(lr_tensor) * (self.sigma / 255.0)
        lr_tensor = (lr_tensor + noise).clamp(0, 1)

        if self.haze_intensity > 0:
            haze = torch.ones_like(lr_tensor)
            lr_tensor = lr_tensor * (1 - self.haze_intensity) + haze * self.haze_intensity
            lr_tensor = lr_tensor.clamp(0, 1)

        return lr_tensor

    def __len__(self):
        return len(self.hr_paths)

    def __getitem__(self, idx):
        hr = Image.open(self.hr_paths[idx]).convert('RGB')
        hr_tensor = self.hr_transform(hr)
        lr_tensor = self.degrade(hr_tensor)
        return lr_tensor, hr_tensor

#  Perceptual Loss + TV Loss
class PerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = models.vgg19(pretrained=True).features[:16]
        self.vgg = nn.Sequential(*list(vgg)).eval()
        for param in self.vgg.parameters():
            param.requires_grad = False
        self.loss = nn.L1Loss()

    def forward(self, sr, hr):
        return self.loss(self.vgg(sr), self.vgg(hr))

class TVLoss(nn.Module):
    def forward(self, x):
        return torch.mean(torch.abs(x[:, :, :-1] - x[:, :, 1:])) + \
               torch.mean(torch.abs(x[:, :-1, :] - x[:, 1:, :]))

#  PSNR & SSIM

def calculate_psnr_ssim(sr_tensor, hr_tensor):
    sr_np = sr_tensor.permute(1, 2, 0).numpy()
    hr_np = hr_tensor.permute(1, 2, 0).numpy()
    sr_np = (sr_np * 255).astype(np.uint8)
    hr_np = (hr_np * 255).astype(np.uint8)
    psnr_val = psnr(hr_np, sr_np, data_range=255)
    ssim_val = ssim(hr_np, sr_np, channel_axis=2, data_range=255)
    return psnr_val, ssim_val



# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# train_path = "/kaggle/input/div2k/DIV2K_train_HR/DIV2K_train_HR"
# val_path = "/kaggle/input/div2k/DIV2K_valid_HR/DIV2K_valid_HR"

# epochs = 40
# batch_size = 4
# lr_rate = 1e-4

# model = SuperResolutionModel().to(device)
# perceptual_loss = PerceptualLoss().to(device)
# tv_loss = TVLoss()
# l1_loss = nn.L1Loss()
# optimizer = torch.optim.Adam(model.parameters(), lr=lr_rate)

# train_dataset = DIV2KDataset(train_path)
# val_dataset = DIV2KDataset(val_path)
# train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
# val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

# os.makedirs("checkpoints_smoothed", exist_ok=True)
# os.makedirs("val_outputs_smoothed", exist_ok=True)

# print(" Starting Training...")
# for epoch in range(epochs):
#     model.train()
#     total_loss = 0
#     for lr_img, hr_img in tqdm(train_loader):
#         lr_img, hr_img = lr_img.to(device), hr_img.to(device)
#         sr_img = model(lr_img)

#         loss = 0.7 * l1_loss(sr_img, hr_img) + 0.25 * perceptual_loss(sr_img, hr_img) + 0.05 * tv_loss(sr_img)
#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()

#         total_loss += loss.item()

#     print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss / len(train_loader):.4f}")
#     torch.save(model.state_dict(), f"checkpoints_smoothed/epoch_{epoch+1}.pth")

#     #  Validation
#     model.eval()
#     avg_psnr, avg_ssim = 0, 0
#     with torch.no_grad():
#         for i, (lr_img, hr_img) in enumerate(val_loader):
#             lr_img, hr_img = lr_img.to(device), hr_img.to(device)
#             sr_img = model(lr_img)
#             sr_img_clamp = sr_img.squeeze(0).cpu().clamp(0, 1)
#             hr_img_clamp = hr_img.squeeze(0).cpu().clamp(0, 1)
#             save_image(sr_img_clamp, f"val_outputs_smoothed/epoch{epoch+1}_img{i+1}.png")
#             p, s = calculate_psnr_ssim(sr_img_clamp, hr_img_clamp)
#             avg_psnr += p
#             avg_ssim += s
#     print(f"Validation PSNR: {avg_psnr / len(val_loader):.2f}, SSIM: {avg_ssim / len(val_loader):.4f}")







device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SuperResolutionModel().to(device)


# Inference on Single Image
from torchvision.transforms.functional import resize

input_image_path = "degraded_0001.png"
model_path = "epoch_40_final.pth"

model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
model.eval()

image = Image.open(input_image_path).convert("RGB")
lr_tensor = transforms.ToTensor()(image).unsqueeze(0)
lr_upscaled = resize(lr_tensor, (384, 384), interpolation=Image.BICUBIC).to(device)

with torch.no_grad():
    sr_tensor = model(lr_upscaled).squeeze(0).cpu().clamp(0, 1)
    sr_image = transforms.ToPILImage()(sr_tensor)
    sr_image.save("final_sr_output_final.png")

print("Inference complete.")
