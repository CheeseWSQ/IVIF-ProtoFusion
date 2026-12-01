import torch
import torch.nn as nn
import torch.nn.functional as F
from nets.protofusion_modules import OverlapPatchEmbed, RestormerBlock, LiteTransformerBlock, RestormerDecoder, ShallowSDD, DeepSDD, AFF

class DifferencePrototypeAssignment(nn.Module):

    def __init__(self, channels, proto_dim=32, num_prototypes=8, temperature=0.2):
        super(DifferencePrototypeAssignment, self).__init__()
        self.temperature = temperature
        self.difference_projection = nn.Sequential(nn.Conv2d(channels, proto_dim, kernel_size=1, bias=True), nn.GELU(), nn.Conv2d(proto_dim, proto_dim, kernel_size=3, stride=1, padding=1, groups=proto_dim, bias=True), nn.GELU(), nn.Conv2d(proto_dim, proto_dim, kernel_size=1, bias=True))
        self.prototypes = nn.Parameter(torch.empty(num_prototypes, proto_dim))
        nn.init.normal_(self.prototypes, mean=0.0, std=0.02)

    def forward(self, diff_feature):
        z = self.difference_projection(diff_feature)
        z_norm = F.normalize(z, p=2, dim=1, eps=1e-06)
        p_norm = F.normalize(self.prototypes, p=2, dim=1, eps=1e-06)
        logits = torch.einsum('bdhw,kd->bkhw', z_norm, p_norm)
        logits = logits / max(self.temperature, 1e-06)
        assignment = torch.softmax(logits, dim=1)
        return (assignment, z, logits)

class PGSF(nn.Module):
    """
    PGSF:
        prototype 直接生成三类贡献权重:
            W_ir, W_vis, W_com

        F_aff = AFF(F_ir, F_vis)

        F_f = W_ir  * F_ir
            + W_vis * F_vis
            + W_com * F_aff

        其中:
            W_ir + W_vis + W_com = 1

        关键点:
            1. prototype 直接生成融合权重，创新性比 ProtoAFF-A 更强；
            2. 不生成新的特征内容，只加权已有 F_ir / F_vis / F_aff，降低 MI 下降风险；
            3. complementary 分支保留 AFF 主通道，防止硬模态选择导致信息损失。
    """

    def __init__(self, channels=64, r=4, proto_dim=32, num_prototypes=8, proto_temperature=0.2, complementary_bias=1.5, use_output_proj=False):
        super(PGSF, self).__init__()
        self.use_output_proj = use_output_proj
        self.complementary_generator = AFF(channels=channels, r=r)
        self.prototype_assignment = DifferencePrototypeAssignment(channels=channels, proto_dim=proto_dim, num_prototypes=num_prototypes, temperature=proto_temperature)
        proto_relation_channels = num_prototypes * 4
        hidden_channels = max(channels // 2, 16)
        self.contribution_generator = nn.Sequential(nn.Conv2d(proto_relation_channels, channels, kernel_size=1, bias=True), nn.GELU(), nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, groups=channels, bias=True), nn.GELU(), nn.Conv2d(channels, hidden_channels, kernel_size=1, bias=True), nn.GELU())
        self.contribution_head = nn.Conv2d(hidden_channels, 3, kernel_size=1, bias=True)
        nn.init.zeros_(self.contribution_head.weight)
        with torch.no_grad():
            self.contribution_head.bias.copy_(torch.tensor([0.0, 0.0, complementary_bias]))
        if use_output_proj:
            self.output_proj = nn.Sequential(nn.Conv2d(channels, channels, kernel_size=1, bias=True), nn.GELU(), nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=True))
        else:
            self.output_proj = nn.Identity()

    def forward(self, feat_ir, feat_vis, diff_ir, diff_vis):
        F_com = self.complementary_generator(feat_ir, feat_vis)
        A_ir, Z_ir, proto_logits_ir = self.prototype_assignment(diff_ir)
        A_vis, Z_vis, proto_logits_vis = self.prototype_assignment(diff_vis)
        A_diff = A_ir - A_vis
        A_prod = A_ir * A_vis
        X_p = torch.cat([A_ir, A_vis, A_diff, A_prod], dim=1)
        contribution_feat = self.contribution_generator(X_p)
        Q = self.contribution_head(contribution_feat)
        fusion_weights = torch.softmax(Q, dim=1)
        W_ir = fusion_weights[:, 0:1, :, :]
        W_vis = fusion_weights[:, 1:2, :, :]
        W_com = fusion_weights[:, 2:3, :, :]
        F_fs = W_ir * feat_ir + W_vis * feat_vis + W_com * F_com
        F_fs = self.output_proj(F_fs)
        aux = {'F_aff': F_com, 'A_ir': A_ir, 'A_vis': A_vis, 'A_diff': A_diff, 'A_prod': A_prod, 'z_ir': Z_ir, 'z_vis': Z_vis, 'proto_logits_ir': proto_logits_ir, 'proto_logits_vis': proto_logits_vis, 'proto_relation': X_p, 'weight_logits': Q, 'weights': fusion_weights, 'W_ir': W_ir, 'W_vis': W_vis, 'W_com': W_com, 'fused_feature': F_fs}
        return (F_fs, aux)

class ProtoFusion(nn.Module):

    def __init__(self, inp_channels=1, out_channels=1, dim=64, num_blocks=[4, 4], heads=[8, 8, 8], ffn_expansion_factor=2.0, bias=False, LayerNorm_type='WithBias', proto_dim=32, num_prototypes=8, proto_temperature=0.2, complementary_bias=1.5, use_output_proj=False):
        super(ProtoFusion, self).__init__()
        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)
        self.shallow_encoder = nn.Sequential(*[RestormerBlock(dim=dim, num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for _ in range(num_blocks[0])])
        self.deep_encoder_vis = LiteTransformerBlock(dim=dim, num_heads=heads[2])
        self.deep_encoder_ir = LiteTransformerBlock(dim=dim, num_heads=heads[2])
        self.shallow_sdd = ShallowSDD(dim)
        self.deep_sdd = DeepSDD(dim)
        self.baseline_fusion = AFF(channels=dim, r=4)
        self.pgsf = PGSF(channels=dim, r=4, proto_dim=proto_dim, num_prototypes=num_prototypes, proto_temperature=proto_temperature, complementary_bias=complementary_bias, use_output_proj=use_output_proj)
        self.decoder = RestormerDecoder(inp_channels=inp_channels, out_channels=out_channels, dim=dim, num_blocks=num_blocks, heads=heads, ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)

    def forward(self, inp_img_vis, inp_img_ir):
        feat_vis = self.patch_embed(inp_img_vis)
        feat_ir = self.patch_embed(inp_img_ir)
        feat_vis_shallow = self.shallow_encoder(feat_vis)
        feat_ir_shallow = self.shallow_encoder(feat_ir)
        feat_vis_shallow_refined, feat_ir_shallow_refined, aux_shallow = self.shallow_sdd(feat_vis_shallow, feat_ir_shallow)
        feat_vis_deep = self.deep_encoder_vis(feat_vis_shallow_refined)
        feat_ir_deep = self.deep_encoder_ir(feat_ir_shallow_refined)
        feat_vis_deep_refined, feat_ir_deep_refined, aux_deep = self.deep_sdd(feat_vis_deep, feat_ir_deep)
        diff_vis = aux_deep['diff_vis']
        diff_ir = aux_deep['diff_ir']
        fused_feature, aux_pgsf = self.pgsf(feat_ir=feat_ir_deep_refined, feat_vis=feat_vis_deep_refined, diff_ir=diff_ir, diff_vis=diff_vis)
        base_img = inp_img_vis
        fused_img = self.decoder(base_img, fused_feature)
        aux = {'feat_vis_shallow': feat_vis_shallow, 'feat_ir_shallow': feat_ir_shallow, 'feat_vis_shallow_refined': feat_vis_shallow_refined, 'feat_ir_shallow_refined': feat_ir_shallow_refined, 'feat_vis_deep': feat_vis_deep, 'feat_ir_deep': feat_ir_deep, 'feat_vis_deep_refined': feat_vis_deep_refined, 'feat_ir_deep_refined': feat_ir_deep_refined, 'fused_feature': fused_feature, 'shallow': aux_shallow, 'deep': aux_deep, 'protoaff': aux_pgsf}
        return (fused_img, aux)
