import torch
import torch.nn as nn

from models.hair_blend import composite_hair, feather_mask


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class HairstyleGeneratorV2(nn.Module):
    def __init__(self, num_styles=2, max_delta=1.0):
        super().__init__()

        self.max_delta = max_delta

        # RGB 3채널 + 머리카락 마스크 1채널
        self.encoder1 = ConvBlock(4, 32)
        self.pool1 = nn.MaxPool2d(2)

        self.encoder2 = ConvBlock(32, 64)
        self.pool2 = nn.MaxPool2d(2)

        self.encoder3 = ConvBlock(64, 128)
        self.pool3 = nn.MaxPool2d(2)

        self.encoder4 = ConvBlock(128, 256)
        self.pool4 = nn.MaxPool2d(2)

        self.bottleneck = ConvBlock(256, 512)

        self.style_embedding = nn.Embedding(num_styles, 512)

        self.up4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.decoder4 = ConvBlock(512, 256)

        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.decoder3 = ConvBlock(256, 128)

        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.decoder2 = ConvBlock(128, 64)

        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.decoder1 = ConvBlock(64, 32)

        self.output_layer = nn.Sequential(
            nn.Conv2d(32, 3, kernel_size=1),
            nn.Tanh(),
        )

    def forward(self, image, hair_mask, style_id):
        hair_mask = hair_mask.clamp(0, 1)
        x = torch.cat([image, hair_mask], dim=1)

        e1 = self.encoder1(x)
        e2 = self.encoder2(self.pool1(e1))
        e3 = self.encoder3(self.pool2(e2))
        e4 = self.encoder4(self.pool3(e3))

        b = self.bottleneck(self.pool4(e4))
        style = self.style_embedding(style_id).unsqueeze(-1).unsqueeze(-1)
        b = b + style

        d4 = self.decoder4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.decoder3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.decoder2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.decoder1(torch.cat([self.up1(d2), e1], dim=1))

        styled_hair = self.output_layer(d1)
        soft_mask = feather_mask(hair_mask)

        # 머리카락은 생성 결과, 얼굴/배경/옷은 원본 픽셀
        return composite_hair(image, styled_hair, soft_mask)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HairstyleGeneratorV2().to(device)

    image = torch.randn(1, 3, 256, 256).clamp(-1, 1).to(device)
    mask = torch.zeros(1, 1, 256, 256, device=device)
    mask[:, :, 40:200, 80:180] = 1
    style_id = torch.tensor([0], device=device)

    with torch.no_grad():
        output = model(image, mask, style_id)

    outside = (mask < 0.01).expand_as(image)
    max_outside_diff = (output - image)[outside].abs().max().item()

    print("헤어스타일 생성기 V2")
    print("장치:", device)
    print("파라미터:", f"{sum(p.numel() for p in model.parameters()):,}")
    print("마스크 밖 최대 차이:", max_outside_diff)
