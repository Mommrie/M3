import torch.nn as nn
import torch

import MambaFFMorph
import MambaFFMorph.Models.Conv3dReLU as Conv3dReLU
import MambaFFMorph.Models.Encoder as Encoder
import MambaFFMorph.Models.Decoder as Decoder
import MambaFFMorph.utils.configs_MambaFFMorph as configs


class MambaFFUNet(nn.Module):
    def __init__(self, args, prior):
        super(MambaFFUNet, self).__init__()

        self.avg_pool = nn.AvgPool3d(3, stride=2, padding=1)
        self.c1 = Conv3dReLU.Conv3dReLU(2, 48, 3, 1, use_batchnorm=False)
        self.c2 = Conv3dReLU.Conv3dReLU(2, 16, 3, 1, use_batchnorm=False)

        config = configs.get_MambaFFMorph_IXI_config()

        self.encoder = Encoder.Encoder(config, prior)

        self.up0 = Decoder.DecoderBlock(768, 384, skip_channels=384, use_batchnorm=False)
        self.up1 = Decoder.DecoderBlock(384, 192, skip_channels=192, use_batchnorm=False)
        self.up2 = Decoder.DecoderBlock(192, 96, skip_channels=96, use_batchnorm=False)
        self.up3 = Decoder.DecoderBlock(96, 48, skip_channels=48, use_batchnorm=False)
        # self.up4 = Decoder.DecoderBlock(48, 16, skip_channels=16, use_batchnorm=False)
        self.up = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)

        self.reg_head = Decoder.RegistrationHead(
            in_channels=48,
            out_channels=3,
            kernel_size=3,
        )

    def forward(self, moving_Input, fixed_Input):

        input_fusion = torch.cat((moving_Input, fixed_Input), dim=1)

        x_s1 = self.avg_pool(input_fusion)  # 用于concat AB后下采样1/2后的卷积的input

        f4 = self.c1(x_s1)  # 下采样后的卷积
        # print(" ")
        # print(f"f4 shape: {f4.shape}")

        f5 = self.c2(input_fusion)  # 原始图像的卷积

        output_moving_1, output_moving_2, output_moving_3, output_moving_4, output_fixed_1, output_fixed_2, output_fixed_3, output_fixed_4, outputs_4 = self.encoder(moving_Input, fixed_Input)

        x = self.up0(output_moving_4, output_moving_3, output_fixed_3)

        # print(f"output_4 + output_3 shape: {x.shape}")

        x = self.up1(x, output_moving_2, output_fixed_2)

        # print(f"x + output_2 shape: {x.shape}")

        x = self.up2(x, output_moving_1, output_fixed_1)

        # print(f"x + output_1 shape: {x.shape}")

        x = self.up3(x, f4)
        # print(f"x + f4 shape: {x.shape}")
        x = self.up(x)
        # print(f"x上采样: {x.shape}")
        outputs = self.reg_head(x)
        # print(f"x经过ref_head后: {outputs.shape}")

        return outputs, output_moving_1, output_moving_2, output_moving_3, output_moving_4, output_fixed_1, output_fixed_2, output_fixed_3, output_fixed_4, outputs_4

def test_MambaFFUNet():
    # 设置设备为 GPU（如果可用），否则使用 CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


    # 创建虚拟的输入数据（假设输入是 [batch_size, channels, depth, height, width] 的 3D 图像）
    batch_size = 1
    channels = 1
    depth = 128
    height = 128
    width = 128

    # 生成随机的移动图像和固定图像输入
    moving_Input = torch.randn(batch_size, channels, depth, height, width).to(device)
    fixed_Input = torch.randn(batch_size, channels, depth, height, width).to(device)

    # 初始化模型
    model = MambaFFUNet(moving_Input, fixed_Input).to(device)


    # 前向传播
    outputs = model(moving_Input, fixed_Input)

    # 打印输出的形状
    print(f"Output shape: {outputs.shape}")

    # 运行测试函数


if __name__ == "__main__":
    test_MambaFFUNet()
