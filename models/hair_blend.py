import torch
import torch.nn.functional as F
from torchvision.transforms.functional import gaussian_blur


def feather_mask(mask, kernel_size=9, sigma=1.6):
    """머리카락 경계를 부드럽게 해 얼굴이 잘리지 않게 한다."""
    mask = mask.clamp(0.0, 1.0)
    if kernel_size % 2 == 0:
        kernel_size += 1
    return gaussian_blur(mask, kernel_size=[kernel_size, kernel_size], sigma=[sigma, sigma])


def composite_hair(original, styled, mask):
    """마스크 밖은 원본, 마스크 안만 스타일 결과."""
    mask = mask.clamp(0.0, 1.0)
    return original * (1.0 - mask) + styled * mask


def hair_region_l1(fake, real, mask):
    """사이클/아이덴티티 손실을 머리카락 영역에만 계산한다."""
    weight = feather_mask(mask.clamp(0.0, 1.0), kernel_size=5, sigma=1.0)
    difference = torch.abs(fake - real) * weight
    denom = weight.sum() * fake.shape[1] + 1e-8
    return difference.sum() / denom


def background_preservation_loss(fake, real, mask, expand=15):
    """머리카락 바깥(살짝 확장)은 원본과 같아야 한다."""
    expanded = F.max_pool2d(
        mask.clamp(0.0, 1.0),
        kernel_size=expand * 2 + 1,
        stride=1,
        padding=expand,
    )
    background = 1.0 - expanded
    difference = torch.abs(fake - real) * background
    denom = background.sum() * fake.shape[1] + 1e-8
    return difference.sum() / denom
