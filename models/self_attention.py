import torch
import torch.nn as nn


class SelfAttention2d(nn.Module):
    def __init__(self, channels: int, reduction: int = 8, key_value_stride: int = 1) -> None:
        super().__init__()
        reduced_channels = max(channels // reduction, 8)
        self.query = nn.Conv2d(channels, reduced_channels, kernel_size=1, bias=False)
        self.key = nn.Conv2d(channels, reduced_channels, kernel_size=1, bias=False)
        self.value = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.key_value_pool = (
            nn.AvgPool2d(kernel_size=key_value_stride, stride=key_value_stride)
            if key_value_stride > 1
            else nn.Identity()
        )
        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = x.shape
        query = self.query(x).flatten(2).transpose(1, 2)

        context = self.key_value_pool(x)
        _, _, pooled_height, pooled_width = context.shape
        key = self.key(context).view(batch_size, -1, pooled_height * pooled_width)
        attention = self.softmax(torch.bmm(query, key))

        value = self.value(context).view(batch_size, channels, pooled_height * pooled_width)
        attended = torch.bmm(value, attention.transpose(1, 2)).view(batch_size, channels, height, width)
        return self.gamma * attended + x