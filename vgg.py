import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt
import torchvision.models as models
from dcn import DeformableConv2d

class RGBDGuidedAttention(nn.Module):

    def __init__(self, rgb_channels, depth_channels, inter_channels):
        super(RGBDGuidedAttention, self).__init__()
        self.inter_channels = inter_channels
        
        # RGBD channels
        rgbd_channels = rgb_channels + depth_channels
        
        # Q, K projection for RGBD
        self.theta = nn.Conv2d(rgbd_channels, inter_channels, 1)
        self.phi = nn.Conv2d(rgbd_channels, inter_channels, 1)
        

    def forward(self, x_rgb, x_depth, y_rgb, y_depth):
        batch_size = x_rgb.size(0)
        
        # Concatenate RGBD
        x_rgbd = torch.cat([x_rgb, x_depth], dim=1)
        y_rgbd = torch.cat([y_rgb, y_depth], dim=1)
        # predeform
        # x_rgbd = self.deformable_aligner(x_rgbd)
        # y_rgbd = self.deformable_aligner(y_rgbd)
        
        # Compute Q from target RGBD
        theta_x = self.theta(x_rgbd).view(batch_size, self.inter_channels, -1)
        theta_x = theta_x.permute(0, 2, 1)
        
        # Compute K from ref RGBD
        phi_y = self.phi(y_rgbd).view(batch_size, self.inter_channels, -1)
        
        # Compute attention weights
        f = torch.matmul(theta_x, phi_y)
        scale = self.inter_channels ** -0.5 
        f = f * scale        
        f_div_C = F.softmax(f, dim=-1)
        
        return f_div_C


class _NonLocalBlockND_v2(nn.Module):
    def __init__(self, in_channels, inter_channels=None, dimension=3, sub_sample=True, bn_layer=True):
        super(_NonLocalBlockND_v2, self).__init__()

        assert dimension in [1, 2, 3]

        self.dimension = dimension
        self.sub_sample = sub_sample

        self.in_channels = in_channels
        self.inter_channels = inter_channels

        if self.inter_channels is None:
            self.inter_channels = in_channels // 2
            if self.inter_channels == 0:
                self.inter_channels = 1

        if dimension == 3:
            conv_nd = nn.Conv3d
            max_pool_layer = nn.MaxPool3d(kernel_size=(1, 2, 2))
            bn = nn.BatchNorm3d
        elif dimension == 2:
            conv_nd = nn.Conv2d
            max_pool_layer = nn.MaxPool2d(kernel_size=(2, 2))
            bn = nn.BatchNorm2d
        else:
            conv_nd = nn.Conv1d
            max_pool_layer = nn.MaxPool1d(kernel_size=(2))
            bn = nn.BatchNorm1d

        self.g = conv_nd(in_channels=self.in_channels, out_channels=self.inter_channels,
                         kernel_size=1, stride=1, padding=0)

        if bn_layer:
            self.W = nn.Sequential(
                conv_nd(in_channels=self.inter_channels, out_channels=self.in_channels,
                        kernel_size=1, stride=1, padding=0),
                bn(self.in_channels)
            )
            nn.init.constant_(self.W[1].weight, 0)
            nn.init.constant_(self.W[1].bias, 0)
        else:
            self.W = conv_nd(in_channels=self.inter_channels, out_channels=self.in_channels,
                             kernel_size=1, stride=1, padding=0)
            nn.init.constant_(self.W.weight, 0)
            nn.init.constant_(self.W.bias, 0)

        self.theta = conv_nd(in_channels=self.in_channels, out_channels=self.inter_channels,
                             kernel_size=1, stride=1, padding=0)
        self.phi = conv_nd(in_channels=self.in_channels, out_channels=self.inter_channels,
                           kernel_size=1, stride=1, padding=0)

        # deformableconv
        self.deformable_aligner = nn.Sequential(
            DeformableConv2d(
                in_channels=self.inter_channels,
                out_channels=self.inter_channels,
                kernel_size=3,
                padding=1,
                bias=True
            ),
            # nn.ReLU(),
            # DeformableConv2d(
            #     in_channels=self.inter_channels,
            #     out_channels=self.inter_channels,
            #     kernel_size=3,
            #     padding=1,
            #     bias=True
            # ),
            # nn.ReLU(),
            # DeformableConv2d(
            #     in_channels=self.inter_channels,
            #     out_channels=self.inter_channels,
            #     kernel_size=3,
            #     padding=1,
            #     bias=True
            # )
        )

        if sub_sample:
            self.g = nn.Sequential(self.g, max_pool_layer)
            self.phi = nn.Sequential(self.phi, max_pool_layer)

    def forward(self, x, y, attention_weights=None):
        '''
        :param x: (b, c, t, h, w) - target features
        :param y: (b, c, t, h, w) - reference features
        :param attention_weights: pre-computed attention weights from RGBD
        :return:
        '''
        batch_size = x.size(0)

        # 1. Coarse Alignment
        g_y = self.g(y).view(batch_size, self.inter_channels, -1)
        g_y = g_y.permute(0, 2, 1)
        
        k_coarse = torch.matmul(attention_weights, g_y)
        k_coarse = k_coarse.permute(0, 2, 1).contiguous()
        k_coarse = k_coarse.view(batch_size, self.inter_channels, *x.size()[2:])

        k_fine = self.deformable_aligner(k_coarse)
        
        W_k = self.W(k_fine)
        # W_k = self.W(k_coarse)
        z = W_k + x

        return z


class NONLocalBlock2D(_NonLocalBlockND_v2):
    def __init__(self, in_channels, inter_channels=None, sub_sample=True, bn_layer=True):
        super(NONLocalBlock2D, self).__init__(in_channels,
                                              inter_channels=inter_channels,
                                              dimension=2, sub_sample=sub_sample,
                                              bn_layer=bn_layer)

        
class RZSR_DepthGuided(nn.Module):
    def __init__(self, Y=False, use_pretrained_depth=False):
        super(RZSR_DepthGuided, self).__init__()
        # blending
        self.residual_alpha = nn.Parameter(torch.tensor(0.1))
        # Input channels for RGBD
        self.use_rgbd = not Y
        self.use_pretrained_depth = use_pretrained_depth
        
        # Main network for RGB/Y processing
        self.input = nn.Conv2d(in_channels=3 if self.use_rgbd else 1, out_channels=128, 
                              kernel_size=3, stride=1, padding=1, bias=False)
        

        self.depth_input = nn.Conv2d(in_channels=1, out_channels=32, 
                                    kernel_size=3, stride=1, padding=1, bias=False)
        self.depth_conv1 = nn.Sequential(
            nn.Conv2d(32, 32, 3, 1, 1),
            nn.ReLU()
        )
        self.depth_conv2 = nn.Sequential(
            nn.Conv2d(32, 32, 3, 1, 1),
            nn.ReLU()
        )
        self.depth_downsample2 = nn.Conv2d(32, 32, 3, stride=2, padding=1)
        self.depth_downsample4 = nn.Conv2d(32, 32, 3, stride=2, padding=1)
        self.depth_downsample8 = nn.Conv2d(32, 32, 3, stride=2, padding=1)
        
        self.rgbd_attention_8 = RGBDGuidedAttention(128, 32, 64)
        self.rgbd_attention_4 = RGBDGuidedAttention(128, 32, 64)
        self.rgbd_attention_2 = RGBDGuidedAttention(128, 32, 64)
        
        self.ResBlcok1 = nn.Sequential(
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.ReLU()
        )
        self.ResBlcok2 = nn.Sequential(
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.ReLU()
        )
        self.ResBlcok3 = nn.Sequential(
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.ReLU()
        )
        self.ResBlcok4 = nn.Sequential(
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.ReLU()
        )
        self.Downscalex2_conv = nn.Sequential(
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=2, padding=1),
            nn.ReLU()
        )
        self.Downscalex4_conv = nn.Sequential(
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=2, padding=1),
            nn.ReLU()
        )
        self.Downscalex8_conv = nn.Sequential(
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=2, padding=1),
            nn.ReLU()
        )

        self.Nonlocal_block = NONLocalBlock2D(in_channels=128, inter_channels=64, sub_sample=False, bn_layer=False)

        self.Upscalex8_conv = nn.Sequential(
            nn.ConvTranspose2d(in_channels=128, out_channels=128, kernel_size=4, stride=2, padding=1),
            nn.ReLU()
        )
        self.Upscalex4_conv = nn.Sequential(
            nn.ConvTranspose2d(in_channels=128, out_channels=128, kernel_size=4, stride=2, padding=1),
            nn.ReLU()
        )
        self.Upscalex2_conv = nn.Sequential(
            nn.ConvTranspose2d(in_channels=128, out_channels=128, kernel_size=4, stride=2, padding=1),
            nn.ReLU()
        )

        self.output = nn.Conv2d(in_channels=128, out_channels=3 if self.use_rgbd else 1, 
                               kernel_size=3, stride=1, padding=1, bias=False)

        # Reference network
        self.Reference_input = nn.Conv2d(in_channels=3 if self.use_rgbd else 1, out_channels=128, 
                                        kernel_size=3, stride=1, padding=1, bias=False)
        self.Ref_ResBlcok1 = nn.Sequential(
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.ReLU()
        )
        self.Ref_ResBlcok2 = nn.Sequential(
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.ReLU()
        )
        self.Ref_ResBlcok3 = nn.Sequential(
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.ReLU()
        )
        self.Ref_ResBlcok4 = nn.Sequential(
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.ReLU()
        )
        self.Ref_Downscalex2_conv = nn.Sequential(
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=2, padding=1),
            nn.ReLU()
        )
        self.Ref_Downscalex4_conv = nn.Sequential(
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=2, padding=1),
            nn.ReLU()
        )
        self.Ref_Downscalex8_conv = nn.Sequential(
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=2, padding=1),
            nn.ReLU()
        )

        self.LastConv = nn.Sequential(
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.ReLU()
        )
        
        # RGB concat fusion
        self.rgb_feature_conv = nn.Conv2d(in_channels=3 if self.use_rgbd else 1, out_channels=128, 
                                          kernel_size=3, stride=1, padding=1)
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(in_channels=256, out_channels=128, kernel_size=1, stride=1, padding=0),
            nn.ReLU()
        )
        
        # weights initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, sqrt(2. / n))
        for m in self.modules():
            if isinstance(m, nn.ConvTranspose2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, sqrt(2. / n))

    def forward(self, x, y):

        input_rgb = x[:, :3, :, :]
        input_depth = x[:, 3:4, :, :]
        ref_rgb = y[:, :3, :, :]
        ref_depth = y[:, 3:4, :, :]
        
        # Process RGB
        x = self.input(input_rgb)
        y = self.Reference_input(ref_rgb)
        
        # Process depth
        x_depth = self.depth_input(input_depth)
        x_depth = self.depth_conv1(x_depth)
        x_depth = self.depth_conv2(x_depth)
        x_depth_2 = self.depth_downsample2(x_depth)
        x_depth_4 = self.depth_downsample4(x_depth_2)
        x_depth_8 = self.depth_downsample8(x_depth_4)
        
        y_depth = self.depth_input(ref_depth)
        y_depth = self.depth_conv1(y_depth)
        y_depth = self.depth_conv2(y_depth)
        y_depth_2 = self.depth_downsample2(y_depth)
        y_depth_4 = self.depth_downsample4(y_depth_2)
        y_depth_8 = self.depth_downsample8(y_depth_4)


        # Main network processing
        x = self.ResBlcok1(x)
        x = self.ResBlcok2(x)
        x = self.ResBlcok3(x)
        x = self.ResBlcok4(x)
        upper_level1 = x

        # Reference processing
        y = self.Ref_ResBlcok1(y)
        y = self.Ref_ResBlcok2(y)
        y = self.Ref_ResBlcok3(y)
        y = self.Ref_ResBlcok4(y)
        level_1 = y
        level_2 = self.Ref_Downscalex2_conv(y)
        level_4 = self.Ref_Downscalex4_conv(level_2)
        level_8 = self.Ref_Downscalex8_conv(level_4)

        upper_level_2 = self.Downscalex2_conv(x)
        upper_level_4 = self.Downscalex4_conv(upper_level_2)
        upper_level_8 = self.Downscalex8_conv(upper_level_4)

        # Non-local attention with RGBD guidance if available
        rgbd_att_8 = self.rgbd_attention_8(upper_level_8, x_depth_8, level_8, y_depth_8)
        rgbd_att_4 = self.rgbd_attention_4(upper_level_4, x_depth_4, level_4, y_depth_4)
        rgbd_att_2 = self.rgbd_attention_2(upper_level_2, x_depth_2, level_2, y_depth_2)
        
        # Use RGBD attention with ref RGB as value
        non_x = self.Nonlocal_block(upper_level_8, level_8, rgbd_att_8)
        non_x = self.Upscalex8_conv(non_x)
        non_x = self.Nonlocal_block(non_x, level_4, rgbd_att_4) + upper_level_4
        non_x = self.Upscalex4_conv(non_x)
        non_x = self.Nonlocal_block(non_x, level_2, rgbd_att_2) + upper_level_2
        non_x = self.Upscalex2_conv(non_x)

        # RGB feature fusion
        rgb_features = self.rgb_feature_conv(input_rgb)
        concat_features = torch.cat([non_x, rgb_features], dim=1)
        fused_features = self.fusion_conv(concat_features)
        
        final_features = self.LastConv(fused_features)
        
        delta = self.output(final_features)
        out = input_rgb + self.residual_alpha * delta
        # Add RGB residual
        # out = torch.add(out, input_rgb)
        return out, rgbd_att_8