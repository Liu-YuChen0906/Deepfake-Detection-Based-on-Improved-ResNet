import torch
import torch.nn as nn

from models.cbam import CBAM
from models.resnet import Bottleneck, ResNet
from models.se_block import SEBlock
from models.self_attention import SelfAttention2d


class ResNetWithAttention(nn.Module):
    def __init__(self, attention_type: str = "se", num_classes: int = 1) -> None:
        super().__init__()
        self.attention_type = attention_type.lower()
        self.backbone = ResNet(Bottleneck, [3, 4, 9, 3], num_classes=num_classes)

        if self.attention_type in {"self_attention", "sa"}:
            self.attn1 = SelfAttention2d(256, key_value_stride=4)
            self.attn2 = SelfAttention2d(512, key_value_stride=2)
            self.attn3 = SelfAttention2d(1024, key_value_stride=2)
            self.attn4 = SelfAttention2d(2048, key_value_stride=1)
            return

        if self.attention_type == "se":
            attention_builder = lambda channels: SEBlock(channels)
        elif self.attention_type == "cbam":
            attention_builder = lambda channels: CBAM(channels)
        else:
            raise ValueError(f"Unsupported attention type: {attention_type}")

        self.attn1 = attention_builder(256)
        self.attn2 = attention_builder(512)
        self.attn3 = attention_builder(1024)
        self.attn4 = attention_builder(2048)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        x = self.backbone.layer1(x)
        x = self.attn1(x)

        x = self.backbone.layer2(x)
        x = self.attn2(x)

        x = self.backbone.layer3(x)
        x = self.attn3(x)

        x = self.backbone.layer4(x)
        x = self.attn4(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.forward_features(x)
        return self.backbone.forward_head(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(x))


def resnet60_se(num_classes: int = 1) -> ResNetWithAttention:
    return ResNetWithAttention(attention_type="se", num_classes=num_classes)


def resnet60_cbam(num_classes: int = 1) -> ResNetWithAttention:
    return ResNetWithAttention(attention_type="cbam", num_classes=num_classes)


def resnet60_self_attention(num_classes: int = 1) -> ResNetWithAttention:
    return ResNetWithAttention(attention_type="self_attention", num_classes=num_classes)