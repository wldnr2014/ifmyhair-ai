
import torch
import torch.nn as nn


# 합성곱을 두 번 수행하는 기본 블록
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels,
                kernel_size=3, padding=1
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels, out_channels,
                kernel_size=3, padding=1
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


# U-Net 모델
class HairSegmentationUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        super().__init__()

        # 인코더: 이미지의 특징 추출
        self.enc1 = ConvBlock(in_channels, 32)
        self.enc2 = ConvBlock(32, 64)
        self.enc3 = ConvBlock(64, 128)
        self.enc4 = ConvBlock(128, 256)

        self.pool = nn.MaxPool2d(kernel_size=2)

        # 가장 깊은 영역
        self.bottleneck = ConvBlock(256, 512)

        # 디코더: 특징을 다시 이미지 크기로 복원
        self.up4 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec4 = ConvBlock(512, 256)

        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec3 = ConvBlock(256, 128)

        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = ConvBlock(128, 64)

        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = ConvBlock(64, 32)

        # 최종 출력: 머리카락 영역 예측
        self.output = nn.Conv2d(32, out_channels, kernel_size=1)

    def forward(self, x):
        # 인코더
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        # 병목 영역
        b = self.bottleneck(self.pool(e4))

        # 디코더와 스킵 연결
        d4 = self.up4(b)
        d4 = self.dec4(torch.cat([d4, e4], dim=1))

        d3 = self.up3(d4)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return self.output(d1)


# 모델 구조 테스트
if __name__ == "__main__":
    model = HairSegmentationUNet()

    test_input = torch.randn(1, 3, 256, 256)
    output = model(test_input)

    print("모델 생성 성공!")
    print("입력 크기:", test_input.shape)
    print("출력 크기:", output.shape)

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    print(f"전체 파라미터 수: {total_params:,}")
