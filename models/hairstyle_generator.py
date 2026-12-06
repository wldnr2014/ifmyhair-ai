
import torch
import torch.nn as nn


# 합성곱 기본 블록
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


# 조건부 헤어스타일 생성 네트워크
class HairstyleGenerator(nn.Module):
    def __init__(self, num_styles=2):
        super().__init__()

        # 입력: RGB 이미지 3채널 + 헤어 마스크 1채널
        self.encoder1 = ConvBlock(4, 32)
        self.pool1 = nn.MaxPool2d(2)

        self.encoder2 = ConvBlock(32, 64)
        self.pool2 = nn.MaxPool2d(2)

        self.encoder3 = ConvBlock(64, 128)
        self.pool3 = nn.MaxPool2d(2)

        self.encoder4 = ConvBlock(128, 256)
        self.pool4 = nn.MaxPool2d(2)

        # 잠재 특징 추출
        self.bottleneck = ConvBlock(256, 512)

        # 스타일 조건 임베딩
        self.style_embedding = nn.Embedding(
            num_styles,
            512
        )

        # Decoder
        self.up4 = nn.ConvTranspose2d(
            512, 256, kernel_size=2, stride=2
        )
        self.decoder4 = ConvBlock(512, 256)

        self.up3 = nn.ConvTranspose2d(
            256, 128, kernel_size=2, stride=2
        )
        self.decoder3 = ConvBlock(256, 128)

        self.up2 = nn.ConvTranspose2d(
            128, 64, kernel_size=2, stride=2
        )
        self.decoder2 = ConvBlock(128, 64)

        self.up1 = nn.ConvTranspose2d(
            64, 32, kernel_size=2, stride=2
        )
        self.decoder1 = ConvBlock(64, 32)

        # RGB 이미지 생성
        self.output_layer = nn.Sequential(
            nn.Conv2d(32, 3, kernel_size=1),
            nn.Tanh()
        )

    def forward(self, image, hair_mask, style_id):
        # 입력 결합
        x = torch.cat([image, hair_mask], dim=1)

        # Encoder
        e1 = self.encoder1(x)
        e2 = self.encoder2(self.pool1(e1))
        e3 = self.encoder3(self.pool2(e2))
        e4 = self.encoder4(self.pool3(e3))

        # Bottleneck
        b = self.bottleneck(self.pool4(e4))

        # 스타일 조건 주입
        style = self.style_embedding(style_id)
        style = style.unsqueeze(-1).unsqueeze(-1)

        b = b + style

        # Decoder + Skip Connections
        d4 = self.up4(b)
        d4 = torch.cat([d4, e4], dim=1)
        d4 = self.decoder4(d4)

        d3 = self.up3(d4)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.decoder3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.decoder2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.decoder1(d1)

        return self.output_layer(d1)


if __name__ == "__main__":
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = HairstyleGenerator(num_styles=2).to(device)

    image = torch.randn(1, 3, 256, 256).to(device)
    mask = torch.randn(1, 1, 256, 256).to(device)
    style_id = torch.tensor([0]).to(device)

    with torch.no_grad():
        output = model(image, mask, style_id)

    parameters = sum(
        p.numel() for p in model.parameters()
    )

    print("모델 생성 성공")
    print("장치:", device)
    print("GPU:", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")
    print("파라미터 수:", f"{parameters:,}")
    print("입력 크기:", image.shape)
    print("출력 크기:", output.shape)
