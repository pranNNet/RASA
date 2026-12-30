'''
unet_convnext.py

U-Net with ConvNeXt blocks, copied from The Well 1.2.0 (the_well/benchmark/models/unet_convnext), because importing it from the
package also needs timm, huggingface_hub, torch_harmonics and neuraloperator.
Changes: 2D only; DropPath (rate 0 there), gradient checkpointing and unused options removed. Same layers, sizes and
initialisation. LayerNorm's bias is unused in channels_first mode there too.

Adapted there from Liu et al. 2022, A ConvNet for the 2020s (github.com/facebookresearch/ConvNeXt), and
Ronneberger et al. 2015, Convolutional Networks for Biomedical Image Segmentation.

BSD 3-Clause License

Copyright (c) 2024 Polymathic AI.
All rights reserved.

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.

3. Neither the name of Polymathic AI nor the names of the Well contributors may be used to endorse or promote products derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS “AS IS” AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
'''
import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm(nn.Module):
    '''channels_last: layer norm over the channels. channels_first: x / |x| over the channels, times a weight'''
    def __init__(self, dim, eps=1e-6, data_format='channels_last'):
        super().__init__()
        shape = (dim,) if data_format == 'channels_last' else (dim, 1, 1)
        self.weight = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape))
        self.dim, self.eps, self.data_format = dim, eps, data_format

    def forward(self, x):
        if self.data_format == 'channels_last':
            return F.layer_norm(x, (self.dim,), self.weight, self.bias, self.eps)
        return F.normalize(x, p=2, dim=1, eps=self.eps) * self.weight


class Upsample(nn.Module):
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.block = nn.Sequential(LayerNorm(dim_in, data_format='channels_first'),
                                   nn.ConvTranspose2d(dim_in, dim_out, kernel_size=2, stride=2))

    def forward(self, x):
        return self.block(x)


class Downsample(nn.Module):
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.block = nn.Sequential(LayerNorm(dim_in, data_format='channels_first'),
                                   nn.Conv2d(dim_in, dim_out, kernel_size=2, stride=2))

    def forward(self, x):
        return self.block(x)


class Block(nn.Module):
    '''7x7 depthwise conv -> LayerNorm -> pointwise MLP (4x wider) -> layer scale, with a residual connection'''
    def __init__(self, dim, layer_scale_init_value=1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = LayerNorm(dim)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones(dim))

    def forward(self, x):
        y = self.dwconv(x).permute(0, 2, 3, 1)      # [B, H, W, C]
        y = self.gamma * self.pwconv2(self.act(self.pwconv1(self.norm(y))))
        return x + y.permute(0, 3, 1, 2)


class Stage(nn.Module):
    def __init__(self, dim_in, dim_out, depth=1, mode='down', skip_project=False):
        super().__init__()
        self.skip_proj = nn.Conv2d(2 * dim_in, dim_in, 1) if skip_project else nn.Identity()
        self.resample = (Downsample(dim_in, dim_out) if mode == 'down' else
                         Upsample(dim_in, dim_out) if mode == 'up' else nn.Identity())
        self.blocks = nn.ModuleList([Block(dim_in) for _ in range(depth)])

    def forward(self, x):
        x = self.skip_proj(x)
        for block in self.blocks:
            x = block(x)
        return self.resample(x)


class UNetConvNext(nn.Module):
    def __init__(self, dim_in, dim_out, stages=4, blocks_per_stage=1, blocks_at_neck=1, init_features=32):
        super().__init__()
        dims = [init_features * 2**i for i in range(stages + 1)]
        self.in_proj = nn.Conv2d(dim_in, init_features, kernel_size=3, padding=1)
        self.out_proj = nn.Conv2d(init_features, dim_out, kernel_size=3, padding=1)
        self.encoder = nn.ModuleList([Stage(dims[i], dims[i + 1], blocks_per_stage, 'down') for i in range(stages)])
        self.neck = Stage(dims[-1], dims[-1], blocks_at_neck, 'neck')
        self.decoder = nn.ModuleList([Stage(dims[i + 1], dims[i], blocks_per_stage, 'up', skip_project=i != stages - 1)
                                      for i in reversed(range(stages))])

    def forward(self, x):
        '''x [B, dim_in, H, W], H and W divisible by 2^stages -> [B, dim_out, H, W]'''
        x = self.in_proj(x)
        skips = []
        for enc in self.encoder:
            skips.append(x)
            x = enc(x)
        x = self.neck(x)
        for j, dec in enumerate(self.decoder):
            if j > 0:
                x = torch.cat([x, skips[-j]], dim=1)
            x = dec(x)
        return self.out_proj(x)
