
import torch
import torch.nn as nn


class DiscriminatorBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=2, normalize=True):
        super().__init__()

        layers = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=4,
                stride=stride,
                padding=1
            )
        ]

        if normalize:
            layers.append(nn.InstanceNorm2d(out_channels))

        layers.append(nn.LeakyReLU(0.2, inplace=True))

        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class HairstyleDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()

        # RGB 이미지 3채널 + 헤어 마스크 1채널
        self.model = nn.Sequential(
            DiscriminatorBlock(4, 64, normalize=False),
            DiscriminatorBlock(64, 128),
            DiscriminatorBlock(128, 256),
            DiscriminatorBlock(256, 512, stride=1),
            nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=1)
        )

    def forward(self, image, hair_mask):
        x = torch.cat([image, hair_mask], dim=1)
        return self.model(x)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    discriminator = HairstyleDiscriminator().to(device)

    image = torch.randn(1, 3, 256, 256).to(device)
    mask = torch.randn(1, 1, 256, 256).to(device)

    with torch.no_grad():
        output = discriminator(image, mask)

    parameters = sum(p.numel() for p in discriminator.parameters())

    print("판별기 생성 성공")
    print("장치:", device)
    print("GPU:", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")
    print("파라미터 수:", f"{parameters:,}")
    print("입력 이미지:", image.shape)
    print("판별 결과:", output.shape)
