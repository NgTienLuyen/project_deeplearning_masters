"""Định nghĩa mô hình dùng cho ứng dụng demo.

File này được trích NGUYÊN VĂN từ hai notebook của nhóm (không sửa logic),
để checkpoint trong Project/runs nạp đúng kiến trúc đã huấn luyện.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- trích nguyên văn từ BTL_Nhom4_Detai5_Unet_YKhoa.ipynb ----
class DoubleConv(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )

class UpSampler(nn.Module):
    def __init__(self, cin, cout, mode="transpose"):
        super().__init__()
        self.mode = mode
        if mode == "transpose":
            self.up = nn.ConvTranspose2d(cin, cout, 2, stride=2)
        elif mode == "bilinear":
            self.conv = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        elif mode == "unpool":
            self.reduce = nn.Conv2d(cin, cout, 1, bias=False)
            self.up = nn.MaxUnpool2d(2, stride=2)
        else:
            raise ValueError(f"Unknown upsampling mode: {mode}")

    def forward(self, x, indices=None, output_size=None):
        if self.mode == "transpose":
            return self.up(x)
        if self.mode == "bilinear":
            x = F.interpolate(
                x, size=output_size[-2:], mode="bilinear", align_corners=False
            )
            return self.conv(x)
        if indices is None or output_size is None:
            raise ValueError("Max-unpooling cần pooling indices và output_size")
        return self.up(self.reduce(x), indices, output_size=output_size)


# ---- trích nguyên văn từ BTL_Nhom4_Detai5_Unet_YKhoa.ipynb ----
class UNet(nn.Module):
    SKIP_GATES = {
        "full": (1.0, 1.0, 1.0, 1.0),
        "half": (0.0, 0.0, 1.0, 1.0),  # giữ enc2 và enc1
        "none": (0.0, 0.0, 0.0, 0.0),
    }

    def __init__(self, in_ch=3, out_ch=1, base=32,
                 up_mode="transpose", skip_mode="full"):
        super().__init__()
        if skip_mode not in self.SKIP_GATES:
            raise ValueError(f"Unknown skip mode: {skip_mode}")
        self.skip_mode = skip_mode
        c1, c2, c3, c4, cb = base, 2*base, 4*base, 8*base, 16*base

        self.pool = nn.MaxPool2d(2, stride=2, return_indices=True)
        self.enc1 = DoubleConv(in_ch, c1)
        self.enc2 = DoubleConv(c1, c2)
        self.enc3 = DoubleConv(c2, c3)
        self.enc4 = DoubleConv(c3, c4)
        self.bottleneck = DoubleConv(c4, cb)

        self.up4, self.dec4 = UpSampler(cb, c4, up_mode), DoubleConv(2*c4, c4)
        self.up3, self.dec3 = UpSampler(c4, c3, up_mode), DoubleConv(2*c3, c3)
        self.up2, self.dec2 = UpSampler(c3, c2, up_mode), DoubleConv(2*c2, c2)
        self.up1, self.dec1 = UpSampler(c2, c1, up_mode), DoubleConv(2*c1, c1)
        self.head = nn.Conv2d(c1, out_ch, 1)

    def forward(self, x):
        e1 = self.enc1(x); s1 = e1.size(); p1, i1 = self.pool(e1)
        e2 = self.enc2(p1); s2 = e2.size(); p2, i2 = self.pool(e2)
        e3 = self.enc3(p2); s3 = e3.size(); p3, i3 = self.pool(e3)
        e4 = self.enc4(p3); s4 = e4.size(); p4, i4 = self.pool(e4)
        b = self.bottleneck(p4)
        g4, g3, g2, g1 = self.SKIP_GATES[self.skip_mode]

        d4 = self.dec4(torch.cat([self.up4(b, i4, s4), e4 * g4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4, i3, s3), e3 * g3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3, i2, s2), e2 * g2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2, i1, s1), e1 * g1], dim=1))
        return self.head(d1)

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---- trích nguyên văn từ BTL_Nhom4_Detai5_NangCao.ipynb ----
from torchvision.models import resnet34, ResNet34_Weights

class ResNet34UNet(nn.Module):
    def __init__(self, out_ch=1, pretrained=True, up_mode="bilinear"):
        super().__init__()
        weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet34(weights=weights)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)  # 64, H/2
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1  # 64,  H/4
        self.layer2 = backbone.layer2  # 128, H/8
        self.layer3 = backbone.layer3  # 256, H/16
        self.layer4 = backbone.layer4  # 512, H/32

        self.up4, self.dec4 = UpSampler(512, 256, up_mode), DoubleConv(256 + 256, 256)
        self.up3, self.dec3 = UpSampler(256, 128, up_mode), DoubleConv(128 + 128, 128)
        self.up2, self.dec2 = UpSampler(128, 64, up_mode), DoubleConv(64 + 64, 64)
        self.up1, self.dec1 = UpSampler(64, 64, up_mode), DoubleConv(64 + 64, 32)
        self.up0, self.dec0 = UpSampler(32, 32, up_mode), DoubleConv(32, 32)
        self.head = nn.Conv2d(32, out_ch, 1)

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        size = x.size()
        x = (x - self.mean) / self.std
        s0 = self.stem(x)
        e1 = self.layer1(self.maxpool(s0))
        e2 = self.layer2(e1)
        e3 = self.layer3(e2)
        b = self.layer4(e3)

        d4 = self.dec4(torch.cat([self.up4(b, output_size=e3.size()), e3], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4, output_size=e2.size()), e2], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3, output_size=e1.size()), e1], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2, output_size=s0.size()), s0], dim=1))
        d0 = self.dec0(self.up0(d1, output_size=size))
        return self.head(d0)


# ---- trích nguyên văn từ BTL_Nhom4_Detai5_NangCao.ipynb ----
class AttentionGate(nn.Module):
    def __init__(self, ch_g, ch_x, ch_int):
        super().__init__()
        self.w_g = nn.Sequential(nn.Conv2d(ch_g, ch_int, 1, bias=False), nn.BatchNorm2d(ch_int))
        self.w_x = nn.Sequential(nn.Conv2d(ch_x, ch_int, 1, bias=False), nn.BatchNorm2d(ch_int))
        self.psi = nn.Sequential(nn.Conv2d(ch_int, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())
        self.last_alpha = None

    def forward(self, g, x):
        alpha = self.psi(F.relu(self.w_g(g) + self.w_x(x), inplace=True))
        self.last_alpha = alpha.detach()
        return x * alpha


class AttentionUNet(UNet):
    def __init__(self, in_ch=3, out_ch=1, base=32, up_mode="bilinear"):
        super().__init__(in_ch, out_ch, base, up_mode=up_mode, skip_mode="full")
        c1, c2, c3, c4 = base, 2*base, 4*base, 8*base
        self.att4 = AttentionGate(c4, c4, c4 // 2)
        self.att3 = AttentionGate(c3, c3, c3 // 2)
        self.att2 = AttentionGate(c2, c2, c2 // 2)
        self.att1 = AttentionGate(c1, c1, max(8, c1 // 2))

    def forward(self, x):
        e1 = self.enc1(x); s1 = e1.size(); p1, i1 = self.pool(e1)
        e2 = self.enc2(p1); s2 = e2.size(); p2, i2 = self.pool(e2)
        e3 = self.enc3(p2); s3 = e3.size(); p3, i3 = self.pool(e3)
        e4 = self.enc4(p3); s4 = e4.size(); p4, i4 = self.pool(e4)
        b = self.bottleneck(p4)

        u4 = self.up4(b, i4, s4);  d4 = self.dec4(torch.cat([u4, self.att4(u4, e4)], dim=1))
        u3 = self.up3(d4, i3, s3); d3 = self.dec3(torch.cat([u3, self.att3(u3, e3)], dim=1))
        u2 = self.up2(d3, i2, s2); d2 = self.dec2(torch.cat([u2, self.att2(u2, e2)], dim=1))
        u1 = self.up1(d2, i1, s1); d1 = self.dec1(torch.cat([u1, self.att1(u1, e1)], dim=1))
        return self.head(d1)
