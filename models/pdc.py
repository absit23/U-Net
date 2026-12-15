"""Pixel difference convolution (PDC), central-difference type ("cd").

Copied verbatim (the Conv2d wrapper and the 'cd' branch of createConvFunc) from the
official PiDiNet code, models/ops.py, by Zhuo Su and Wenzhe Liu:
    https://github.com/hellozhuo/pidinet
Papers:
    Su et al., "Pixel Difference Networks for Efficient Edge Detection", ICCV 2021.
    Su et al., "Lightweight Pixel Difference Networks for Efficient Visual Representation
    Learning", IEEE TPAMI 45(12), 2023, doi:10.1109/TPAMI.2023.3300513.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Conv2d(nn.Module):
    def __init__(self, pdc, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=False):
        super(Conv2d, self).__init__()
        if in_channels % groups != 0:
            raise ValueError('in_channels must be divisible by groups')
        if out_channels % groups != 0:
            raise ValueError('out_channels must be divisible by groups')
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.weight = nn.Parameter(torch.Tensor(out_channels, in_channels // groups, kernel_size, kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()
        self.pdc = pdc

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, input):

        return self.pdc(input, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)


def cd_conv(x, weights, bias=None, stride=1, padding=0, dilation=1, groups=1):
    """The 'cd' (central difference) branch of createConvFunc in the official ops.py."""
    assert dilation in [1, 2], 'dilation for cd_conv should be in 1 or 2'
    assert weights.size(2) == 3 and weights.size(3) == 3, 'kernel size for cd_conv should be 3x3'
    assert padding == dilation, 'padding for cd_conv set wrong'

    weights_c = weights.sum(dim=[2, 3], keepdim=True)
    yc = F.conv2d(x, weights_c, stride=stride, padding=0, groups=groups)
    y = F.conv2d(x, weights, bias, stride=stride, padding=padding, dilation=dilation, groups=groups)
    return y - yc
