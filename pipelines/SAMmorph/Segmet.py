import numpy as np
import torch
import torch.nn as nn
import src.model.layers as layers


class SegmetModel_Cycle(nn.Module):
    def __init__(self, config):
        super(SegmetModel_Cycle, self).__init__()
        self.input_shape = config.input_shape if config.patched == 0 else config.patch_size
        self.ddf_levels = config.ddf_levels
        self.device = config.gpu
        self.if_cycle = getattr(config, 'segmet_ifCycle', 0)

        nc = [config.nc_initial * (2 ** i) for i in range(5)]
        up_sz = self.calc_upsample_layer_output_size(self.input_shape, 4)

        # Initialize layers forward for deformation field computation
        self.downsample_blocks = nn.ModuleList([
            layers.DownsampleBlock(inc=2 if config.segmet_idea in [1, 2, 4] else 4, outc=nc[0]),
            layers.DownsampleBlock(inc=nc[0], outc=nc[1]),
            layers.DownsampleBlock(inc=nc[1], outc=nc[2]),
            layers.DownsampleBlock(inc=nc[2], outc=nc[3]),
        ])
        self.conv_block = layers.Conv3dBlock(inc=nc[3], outc=nc[4])
        self.upsample_blocks = nn.ModuleList([
            layers.UpSampleBlock(inc=nc[4], outc=nc[3], output_size=up_sz[0]),
            layers.UpSampleBlock(inc=nc[3], outc=nc[2], output_size=up_sz[1]),
            layers.UpSampleBlock(inc=nc[2], outc=nc[1], output_size=up_sz[2]),
            layers.UpSampleBlock(inc=nc[1], outc=nc[0], output_size=up_sz[3]),
        ])
        self.ddf_fuse_layers = nn.ModuleList([
            layers.DDFFusion(inc=nc[4 - i], out_shape=self.input_shape).cuda() for i in self.ddf_levels
        ])

        # Initialize layers for reverse deformation field computation if cycle consistency is enabled
        if self.if_cycle:
            self.downsample_blocks_rev = nn.ModuleList([
                layers.DownsampleBlock(inc=2 if config.segmet_idea in [1, 2, 4] else 4, outc=nc[0]),
                layers.DownsampleBlock(inc=nc[0], outc=nc[1]),
                layers.DownsampleBlock(inc=nc[1], outc=nc[2]),
                layers.DownsampleBlock(inc=nc[2], outc=nc[3]),
            ])
            self.conv_block_rev = layers.Conv3dBlock(inc=nc[3], outc=nc[4])
            self.upsample_blocks_rev = nn.ModuleList([
                layers.UpSampleBlock(inc=nc[4], outc=nc[3], output_size=up_sz[0]),
                layers.UpSampleBlock(inc=nc[3], outc=nc[2], output_size=up_sz[1]),
                layers.UpSampleBlock(inc=nc[2], outc=nc[1], output_size=up_sz[2]),
                layers.UpSampleBlock(inc=nc[1], outc=nc[0], output_size=up_sz[3]),
            ])
            self.ddf_fuse_layers_rev = nn.ModuleList([
                layers.DDFFusion(inc=nc[4 - i], out_shape=self.input_shape).cuda() for i in self.ddf_levels
            ])

    def calc_upsample_layer_output_size(self, input_shape, num_downsample_layers=4):
        shape = np.array(input_shape)
        tmp = [list(shape // (2 ** i)) for i in range(num_downsample_layers)]
        tmp.reverse()
        return tmp

    def compute_deformation_field(self, x, blocks, conv_block, upsample_blocks, fuse_layers):
        # Downsample
        features = []
        for block in blocks:
            x, skip = block(x)
            features.append(skip)
        bottleneck = conv_block(x)

        # Upsample
        up_features = [bottleneck]
        for i, block in enumerate(upsample_blocks):
            up_features.append(block([features[-(i + 1)], up_features[-1]]))

        # Fuse deformation fields
        ddfs = [fuse_layers[i](up_features[i]) for i in range(len(fuse_layers))]
        ddf = torch.sum(torch.stack(ddfs, axis=5), axis=5)
        return ddf

    def forward(self, x, x_seg):
        # Compute forward deformation field
        ddf = self.compute_deformation_field(
            x, self.downsample_blocks, self.conv_block, self.upsample_blocks, self.ddf_fuse_layers
        )

        # Compute reverse deformation field if cycle consistency is enabled
        if self.if_cycle:
            ddf_rev = self.compute_deformation_field(
                x, self.downsample_blocks_rev, self.conv_block_rev, self.upsample_blocks_rev, self.ddf_fuse_layers_rev
            )
            return ddf, ddf_rev
        else:
            return ddf, ddf