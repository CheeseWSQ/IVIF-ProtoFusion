import torch
import torch.nn as nn
import numbers
import math
import os
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from einops import rearrange
# from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
from utils.dataset import H5Dataset
# from tensorboardX import SummaryWriter


# 实现随机深度技术
# 用于模型的前向传递，并通过提供一种形式的正则化来帮助防止训练期间的过拟合。
def drop_path(x, drop_prob: float = 0., training: bool = False):
    """
    Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks).
    This is the same as the DropConnect impl I created for EfficientNet, etc networks, however,
    the original name is misleading as 'Drop Connect' is a different form of dropout in a separate paper...
    See discussion: https://github.com/tensorflow/tpu/issues/494#issuecomment-532968956 ... I've opted for
    changing the layer and argument names to 'drop path' rather than mix DropConnect as a layer name and use
    'survival rate' as the argument.
    """
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    # work with diff dim tensors, not just 2D ConvNets
    # 创建一个形状与“x”相同的随机张量（但第一个维度是批量大小，其余维度是1）
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    # 该张量填充有“keep_prob”（即“1-drop_prob”）和1之间的随机值。
    random_tensor = keep_prob + \
        torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize二值化（小于1的值变为0，等于或大于1的值变成1）
    # 去掉了“x”的随机元素（将它们设置为0），并缩放其余元素以保持期望值
    output = x.div(keep_prob) * random_tensor
    return output

class DropPath(nn.Module):
    """
    Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks).
    """

    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


class AttentionBase(nn.Module):
    def __init__(self,
                 dim,   
                 num_heads=8,
                 qkv_bias=False,):
        super(AttentionBase, self).__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv1 = nn.Conv2d(dim, dim*3, kernel_size=1, bias=qkv_bias)
        self.qkv2 = nn.Conv2d(dim*3, dim*3, kernel_size=3, padding=1, bias=qkv_bias)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1, bias=qkv_bias)

    def forward(self, x):
        # [batch_size, num_patches + 1, total_embed_dim]
        b, c, h, w = x.shape
        # 通过两个卷积层（“self.qkv1”和“self.qcv2”）来计算查询、关键字和值（qkv），再分别计算attention需要的q，k，v
        qkv = self.qkv2(self.qkv1(x))
        q, k, v = qkv.chunk(3, dim=1)
        q = rearrange(q, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)
        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)
        # transpose: -> [batch_size, num_heads, embed_dim_per_head, num_patches + 1]
        # @: multiply -> [batch_size, num_heads, num_patches + 1, num_patches + 1]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        out = (attn @ v)

        out = rearrange(out, 'b head c (h w) -> b (head c) h w',
                        head=self.num_heads, h=h, w=w)

        out = self.proj(out)
        return out


# 实现深度卷积和门控机制
# 深度卷积分别对每个输入通道进行操作，在某些情况下比标准卷积更有效
# 门控机制允许模型控制信息流，这可以帮助它关注最相关的特征
class Mlp(nn.Module):
    """
    MLP as used in Vision Transformer, MLP-Mixer and related networks
    """
    def __init__(self, 
                 in_features, 
                 hidden_features=None, 
                 ffn_expansion_factor = 2,
                 bias = False):
        super().__init__()
        hidden_features = int(in_features*ffn_expansion_factor)

        self.project_in = nn.Conv2d(
            in_features, hidden_features*2, kernel_size=1, bias=bias)

        self.dwconv = nn.Conv2d(hidden_features*2, hidden_features*2, kernel_size=3,
                                stride=1, padding=1, groups=hidden_features, bias=bias)

        self.project_out = nn.Conv2d(
            hidden_features, in_features, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        # 该层的输出沿着通道维度被分成两个块（‘x1’和‘x2’）
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        # 门控机制
        x = F.gelu(x1) * x2
        # 深度卷积
        x = self.project_out(x)
        return x


# 提取浅层信息（BFE）
class LiteTransformerBlock(nn.Module):
    def __init__(self,
                 dim,
                 num_heads,
                 ffn_expansion_factor=1.,  
                 qkv_bias=False,):
        super(LiteTransformerBlock, self).__init__()
        self.norm1 = LayerNorm(dim, 'WithBias')
        self.attn = AttentionBase(dim, num_heads=num_heads, qkv_bias=qkv_bias,)
        self.norm2 = LayerNorm(dim, 'WithBias')
        self.mlp = Mlp(in_features=dim,
                       ffn_expansion_factor=ffn_expansion_factor,)
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


# 反向残差块，这是MobileNetV2等高效模型中的关键组件
# 作用：提高深度神经网络的性能以及防止梯度消失的问题
class InvertedResidualBlock(nn.Module):
    def __init__(self, inp, oup, expand_ratio):
        super(InvertedResidualBlock, self).__init__()
        hidden_dim = int(inp * expand_ratio)  # 计算块中隐藏层的尺寸
        self.bottleneckBlock = nn.Sequential(
            # pw
            nn.Conv2d(inp, hidden_dim, 1, bias=False),  # 升维度
            # nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # dw
            nn.ReflectionPad2d(1),  # 向输入张量添加填充的填充层
            nn.Conv2d(hidden_dim, hidden_dim, 3, groups=hidden_dim, bias=False),
            # nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # pw-linear
            nn.Conv2d(hidden_dim, oup, 1, bias=False),  # 降维度
            # nn.BatchNorm2d(oup),
        )
    def forward(self, x):
        return self.bottleneckBlock(x)


# 细节保持变换允许模型在变换输入的细节信息的同时保持输入的细节
# 对应论文中提到的INN
class DetailNode(nn.Module):
    def __init__(self, inp=32, oup=32, expand_ratio=2):
        super(DetailNode, self).__init__()
        # Scale is Ax + b, i.e. affine transformation
        self.theta_phi = InvertedResidualBlock(inp=inp, oup=oup, expand_ratio=expand_ratio)
        self.theta_rho = InvertedResidualBlock(inp=inp, oup=oup, expand_ratio=expand_ratio)
        self.theta_eta = InvertedResidualBlock(inp=inp, oup=oup, expand_ratio=expand_ratio)
        self.shffleconv = nn.Conv2d(inp*2, oup*2, kernel_size=1,
                                    stride=1, padding=0, bias=True)
    def separateFeature(self, x):
        # z1获得x的前半数列（向下取整）剩下的给z2
        z1, z2 = x[:, :x.shape[1]//2], x[:, x.shape[1]//2:x.shape[1]]
        return z1, z2
    def forward(self, z1, z2):
        z1, z2 = self.separateFeature(
            self.shffleconv(torch.cat((z1, z2), dim=1)))
        z2 = z2 + self.theta_phi(z1)
        z1 = z1 * torch.exp(self.theta_rho(z2)) + self.theta_eta(z2)
        return z1, z2

class DetailFeatureExtraction(nn.Module):
    def __init__(self, num_layers=3):
        super(DetailFeatureExtraction, self).__init__()
        INNmodules = [DetailNode() for _ in range(num_layers)]
        self.net = nn.Sequential(*INNmodules)
    # 将输入分为两部分，每个部分单独处理的体系结构中。然后将结果进行组合（沿着维度1连接）以产生最终输出。
    def forward(self, x):
        z1, z2 = x[:, :x.shape[1]//2], x[:, x.shape[1]//2:x.shape[1]]
        for layer in self.net:
            z1, z2 = layer(z1, z2)
        return torch.cat((z1, z2), dim=1)


class MultiScaleDetailFeatureExtraction(nn.Module):
    def __init__(self, input_channel, output_channel, num_layers=3):
        super(MultiScaleDetailFeatureExtraction, self).__init__()
        INNmodules = [DetailNode(input_channel, output_channel) for _ in range(num_layers)]
        self.net = nn.Sequential(*INNmodules)
    # 将输入分为两部分，每个部分单独处理的体系结构中。然后将结果进行组合（沿着维度1连接）以产生最终输出。
    def forward(self, x):
        z1, z2 = x[:, :x.shape[1]//2], x[:, x.shape[1]//2:x.shape[1]]
        for layer in self.net:
            z1, z2 = layer(z1, z2)
        return torch.cat((z1, z2), dim=1)

# =============================================================================

# =============================================================================

## Layer Norm
def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')


def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)


# 层规范化的变体，该变体不包括偏差项。独立对单独样本特征进行归一化
class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma+1e-5) * self.weight


# 带偏置项的层规范化
class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma+1e-5) * self.weight + self.bias  # 减去均值除以方差


# 选择是否需要偏置的层规范化
class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)

##########################################################################
# Restormer 模型中的部件
## Gated-Dconv Feed-Forward Network (GDFN)
class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForward, self).__init__()

        hidden_features = int(dim*ffn_expansion_factor)

        self.project_in = nn.Conv2d(
            dim, hidden_features*2, kernel_size=1, bias=bias)

        self.dwconv = nn.Conv2d(hidden_features*2, hidden_features*2, kernel_size=3,
                                stride=1, padding=1, groups=hidden_features*2, bias=bias)

        self.project_out = nn.Conv2d(
            hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x


##########################################################################
# Restormer 模型中的部件
## Multi-DConv Head Transposed Self-Attention (MDTA)
class Attention(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super(Attention, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim*3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(
            dim*3, dim*3, kernel_size=3, stride=1, padding=1, groups=dim*3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape

        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        q = rearrange(q, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = (attn @ v)

        out = rearrange(out, 'b head c (h w) -> b (head c) h w',
                        head=self.num_heads, h=h, w=w)

        out = self.project_out(out)
        return out


##########################################################################
class RestormerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
        super(RestormerBlock, self).__init__()

        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = Attention(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))

        return x


##########################################################################
## Overlapped image patch embedding with 3x3 Conv
class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super(OverlapPatchEmbed, self).__init__()

        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3,
                              stride=1, padding=1, bias=bias)

    def forward(self, x):
        x = self.proj(x)
        return x


class BasicConv(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size, stride, bias=True, norm=False, relu=True, transpose=False):
        super(BasicConv, self).__init__()
        if bias and norm:
            bias = False

        padding = kernel_size // 2
        layers = list()
        if transpose:
            padding = kernel_size // 2 -1
            layers.append(nn.ConvTranspose2d(in_channel, out_channel, kernel_size, padding=padding, stride=stride, bias=bias))
        else:
            layers.append(
                nn.Conv2d(in_channel, out_channel, kernel_size, padding=padding, stride=stride, bias=bias))
        if norm:
            layers.append(nn.BatchNorm2d(out_channel))
        if relu:
            layers.append(nn.GELU())
        self.main = nn.Sequential(*layers)

    def forward(self, x):
        return self.main(x)

class SCM(nn.Module):
    def __init__(self, out_plane):
        super(SCM, self).__init__()
        self.main = nn.Sequential(
            BasicConv(1, out_plane//4, kernel_size=3, stride=1, relu=True),  # 正常卷积
            BasicConv(out_plane // 4, out_plane // 2, kernel_size=1, stride=1, relu=True),  # 降维度
            BasicConv(out_plane // 2, out_plane // 2, kernel_size=3, stride=1, relu=True),  # 正常卷积
            BasicConv(out_plane // 2, out_plane, kernel_size=1, stride=1, relu=False),  # 降维度
            nn.InstanceNorm2d(out_plane, affine=True)  # 归一化并对齐角点像素
        )

    def forward(self, x):
        x = self.main(x)
        return x


class FAM(nn.Module):
    def __init__(self, channel):
        super(FAM, self).__init__()
        self.merge = BasicConv(channel*2, channel, kernel_size=3, stride=1, relu=False)

    def forward(self, x1, x2):
        return self.merge(torch.cat([x1, x2], dim=1))


class UpBlock2d(nn.Module):
    """
    Upsampling block for use in decoder.
    """

    def __init__(self, in_features, out_features, kernel_size=3, padding=1, groups=1):
        super(UpBlock2d, self).__init__()

        self.conv = nn.Conv2d(in_channels=in_features, out_channels=out_features, kernel_size=kernel_size,
                              padding=padding, groups=groups)
        self.norm = LayerNorm(out_features, 'BiasFree')

    def forward(self, x):
        out = F.interpolate(x, scale_factor=2)
        out = self.conv(out)
        out = F.relu(out)
        out = self.norm(out)
        return out


class DownBlock2d(nn.Module):
    """
    Downsampling block for use in encoder.
    """

    def __init__(self, in_features, out_features, kernel_size=3, padding=1, groups=1):
        super(DownBlock2d, self).__init__()
        self.conv = nn.Conv2d(in_channels=in_features, out_channels=out_features, kernel_size=kernel_size,
                              padding=padding, groups=groups)
        self.norm = LayerNorm(out_features, 'BiasFree')
        self.pool = nn.AvgPool2d(kernel_size=(2, 2))  # 缩小一半

    def forward(self, x):
        out = self.pool(x)
        out = self.conv(out)
        out = F.relu(out)
        out = self.norm(out)    
        return out


class AFF(nn.Module):
    '''
    Attentional Based Feature Fusion
    '''

    def __init__(self, channels=64, r=4):
        super(AFF, self).__init__()
        inter_channels = int(channels // r)

        self.local_att = nn.Sequential(
            nn.Conv2d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(channels),
        )

        self.global_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(channels),
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x, residual):
        xa = x + residual
        xl = self.local_att(xa)
        xg = self.global_att(xa)
        xlg = xl + xg
        wei = self.sigmoid(xlg)

        xo = 2 * x * wei + 2 * residual * (1 - wei)
        return xo
    

class RestormerDecoder(nn.Module):
    def __init__(self,
                 inp_channels=1,
                 out_channels=1,
                 dim=64,
                 num_blocks=[4, 4],
                 heads=[8, 8, 8],
                 ffn_expansion_factor=2,
                 bias=False,
                 LayerNorm_type='WithBias',
                 ):

        super(RestormerDecoder, self).__init__()
        self.reduce_channel = nn.Conv2d(int(dim*2), int(dim), kernel_size=1, bias=bias)
        self.encoder_level2 = nn.Sequential(*[RestormerBlock(dim=dim, num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor,
                                            bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[1])])
        self.output = nn.Sequential(
            nn.Conv2d(int(dim), int(dim)//2, kernel_size=3,
                      stride=1, padding=1, bias=bias),
            nn.LeakyReLU(),
            nn.Conv2d(int(dim)//2, out_channels, kernel_size=3,
                      stride=1, padding=1, bias=bias),)
        self.sigmoid = nn.Sigmoid()              
    def forward(self, inp_img, feaure):
        out_enc_level1 = self.encoder_level2(feaure)
        if inp_img is not None:
            out_enc_level1 = self.output(out_enc_level1) + inp_img
        else:
            out_enc_level1 = self.output(out_enc_level1)
        return self.sigmoid(out_enc_level1)


# =========================================================
# 基础工具
# =========================================================
class CrossModalSimilarity(nn.Module):
    def __init__(self, eps=1e-6):
        super(CrossModalSimilarity, self).__init__()
        self.eps = eps

    def forward(self, feat_vis, feat_ir):
        vis_norm = F.normalize(feat_vis, p=2, dim=1, eps=self.eps)
        ir_norm = F.normalize(feat_ir, p=2, dim=1, eps=self.eps)
        sim = torch.sum(vis_norm * ir_norm, dim=1, keepdim=True)   # [B,1,H,W]
        sim = (sim + 1.0) / 2.0
        return sim


# =========================================================
# 共性锚点生成
# S = phi_s([Fv, Fi, Fv*Fi, A])
# =========================================================
class CommonAnchorGenerator(nn.Module):
    def __init__(self, channels, reduction=2):
        super(CommonAnchorGenerator, self).__init__()
        hidden_channels = max(channels // reduction, 16)

        self.body = nn.Sequential(
            nn.Conv2d(channels * 3 + 1, hidden_channels, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, stride=1, padding=1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden_channels, channels, kernel_size=1, bias=True)
        )

    def forward(self, feat_vis, feat_ir, sim_map):
        prod = feat_vis * feat_ir
        x = torch.cat([feat_vis, feat_ir, prod, sim_map], dim=1)
        common_anchor = self.body(x)
        return common_anchor


# =========================================================
# 差异效用评分模块
# 输出:
#   m   : 总差异效用
#   p_v : visible 分配比例
#   p_i : infrared 分配比例
# 其中 p_v + p_i = 1
# =========================================================
class GatingGenerator(nn.Module):
    def __init__(self, channels, reduction=2):
        super(GatingGenerator, self).__init__()
        hidden_channels = max(channels // reduction, 16)

        # 输入: [|Dv|, |Di|, |Fv-Fi|, A, S]
        in_channels = channels * 4 + 1

        self.utility_encoder = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, stride=1, padding=1, bias=True),
            nn.GELU()
        )

        self.utility_head = nn.Conv2d(hidden_channels, 1, kernel_size=1, bias=True)
        self.modality_allocation_head = nn.Conv2d(hidden_channels, 2, kernel_size=1, bias=True)

    def forward(self, diff_vis, diff_ir, feat_vis, feat_ir, sim_map, common_anchor):
        raw_diff = torch.abs(feat_vis - feat_ir)

        x = torch.cat([
            torch.abs(diff_vis),
            torch.abs(diff_ir),
            raw_diff,
            sim_map,
            common_anchor
        ], dim=1)

        x = self.utility_encoder(x)

        # 总差异效用
        m = torch.sigmoid(self.utility_head(x))

        # 模态分配比例
        ratio_logits = self.modality_allocation_head(x)
        ratio = torch.softmax(ratio_logits, dim=1)
        p_v = ratio[:, 0:1, :, :]
        p_i = ratio[:, 1:2, :, :]

        return m, p_v, p_i


# =========================================================
# Restormer 特征差异分解与评分模块
# 对应浅层特征
# =========================================================
class ShallowSDD(nn.Module):
    def __init__(self, channels):
        super(ShallowSDD, self).__init__()
        self.similarity = CrossModalSimilarity()
        self.common_anchor_generator = CommonAnchorGenerator(channels)
        self.gating_generator = GatingGenerator(channels)

    def forward(self, feat_vis, feat_ir):
        # 1. 相似性图
        sim_map = self.similarity(feat_vis, feat_ir)

        # 2. 共性锚点
        common_anchor = self.common_anchor_generator(feat_vis, feat_ir, sim_map)

        # 3. 差异残差
        diff_vis = feat_vis - common_anchor
        diff_ir = feat_ir - common_anchor

        # 4. 差异效用评分
        m, p_v, p_i = self.gating_generator(
            diff_vis, diff_ir, feat_vis, feat_ir, sim_map, common_anchor
        )

        # 5. 构造两模态最终打分
        g_v = m * p_v
        g_i = m * p_i

        # 6. 差异筛选
        diff_vis_refined = g_v * diff_vis
        diff_ir_refined = g_i * diff_ir

        # 7. 重构差异感知特征
        feat_vis_refined = common_anchor + diff_vis_refined
        feat_ir_refined = common_anchor + diff_ir_refined

        aux = {
            "sim_map": sim_map,
            "common_anchor": common_anchor,
            "diff_vis": diff_vis,
            "diff_ir": diff_ir,
            "m": m,
            "p_v": p_v,
            "p_i": p_i,
            "g_v": g_v,
            "g_i": g_i,
            "feat_vis_refined": feat_vis_refined,
            "feat_ir_refined": feat_ir_refined
        }

        return feat_vis_refined, feat_ir_refined, aux


# =========================================================
# 深层特征差异分解与评分模块
# 对应 Lite-Transformer 后特征
# =========================================================
class DeepSDD(nn.Module):
    def __init__(self, channels):
        super(DeepSDD, self).__init__()
        self.similarity = CrossModalSimilarity()
        self.common_anchor_generator = CommonAnchorGenerator(channels)
        self.gating_generator = GatingGenerator(channels)

    def forward(self, feat_vis, feat_ir):
        sim_map = self.similarity(feat_vis, feat_ir)
        common_anchor = self.common_anchor_generator(feat_vis, feat_ir, sim_map)

        diff_vis = feat_vis - common_anchor
        diff_ir = feat_ir - common_anchor

        m, p_v, p_i = self.gating_generator(
            diff_vis, diff_ir, feat_vis, feat_ir, sim_map, common_anchor
        )

        g_v = m * p_v
        g_i = m * p_i

        diff_vis_refined = g_v * diff_vis
        diff_ir_refined = g_i * diff_ir

        feat_vis_refined = common_anchor + diff_vis_refined
        feat_ir_refined = common_anchor + diff_ir_refined

        aux = {
            "sim_map": sim_map,
            "common_anchor": common_anchor,
            "diff_vis": diff_vis,
            "diff_ir": diff_ir,
            "m": m,
            "p_v": p_v,
            "p_i": p_i,
            "g_v": g_v,
            "g_i": g_i,
            "feat_vis_refined": feat_vis_refined,
            "feat_ir_refined": feat_ir_refined
        }

        return feat_vis_refined, feat_ir_refined, aux

