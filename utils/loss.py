import torch
import torch.nn as nn
import torch.nn.functional as F



class Fusionloss(nn.Module):
    def __init__(self):
        super(Fusionloss, self).__init__()
        self.sobelconv=Sobelxy()

    def forward(self,image_vis,image_ir,generate_img):
        image_y=image_vis[:,:1,:,:]
        x_in_max=torch.max(image_y,image_ir)
        loss_in=F.l1_loss(x_in_max,generate_img)
        y_grad=self.sobelconv(image_y)
        ir_grad=self.sobelconv(image_ir)
        generate_img_grad=self.sobelconv(generate_img)
        x_grad_joint=torch.max(y_grad,ir_grad)
        loss_grad=F.l1_loss(x_grad_joint,generate_img_grad)
        loss_total=loss_in+10*loss_grad
        return loss_total,loss_in,loss_grad

class Sobelxy(nn.Module):
    def __init__(self):
        super(Sobelxy, self).__init__()
        kernelx = [[-1, 0, 1],
                  [-2,0 , 2],
                  [-1, 0, 1]]
        kernely = [[1, 2, 1],
                  [0,0 , 0],
                  [-1, -2, -1]]
        kernelx = torch.FloatTensor(kernelx).unsqueeze(0).unsqueeze(0)
        kernely = torch.FloatTensor(kernely).unsqueeze(0).unsqueeze(0)
        self.weightx = nn.Parameter(data=kernelx, requires_grad=False).cuda()
        self.weighty = nn.Parameter(data=kernely, requires_grad=False).cuda()
    def forward(self,x):
        sobelx=F.conv2d(x, self.weightx, padding=1)
        sobely=F.conv2d(x, self.weighty, padding=1)
        return torch.abs(sobelx)+torch.abs(sobely)


def cc(img1, img2):
    eps = torch.finfo(torch.float32).eps
    """Correlation coefficient for (N, C, H, W) image; torch.float32 [0.,1.]."""
    N, C, _, _ = img1.shape
    img1 = img1.reshape(N, C, -1)
    img2 = img2.reshape(N, C, -1)
    img1 = img1 - img1.mean(dim=-1, keepdim=True)
    img2 = img2 - img2.mean(dim=-1, keepdim=True)
    cc = torch.sum(img1 * img2, dim=-1) / (eps + torch.sqrt(torch.sum(img1 **
                                                                      2, dim=-1)) * torch.sqrt(torch.sum(img2**2, dim=-1)))
    cc = torch.clamp(cc, -1., 1.)
    return cc.mean()

# ProtoFusion training losses and their monitoring helpers.

def reduce_mean_map(x):
    return torch.mean(x, dim=1, keepdim=True)

def tensor_to_float(x):
    if isinstance(x, torch.Tensor):
        return float(x.detach().cpu().item())
    return float(x)

def unwrap_model(model):
    if isinstance(model, nn.DataParallel):
        return model.module
    return model

def zero_loss(aux):
    return aux['fused_feature'].sum() * 0.0

def compute_shared_loss(aux):
    loss = 0.0
    count = 0
    if aux['shallow'] is not None:
        sim_map = aux['shallow']['sim_map']
        common_anchor = aux['shallow']['common_anchor']
        feat_vis = aux['feat_vis_shallow']
        feat_ir = aux['feat_ir_shallow']
        loss += torch.mean(sim_map * (reduce_mean_map(torch.abs(common_anchor - feat_vis)) + reduce_mean_map(torch.abs(common_anchor - feat_ir))))
        count += 1
    if aux['deep'] is not None:
        sim_map = aux['deep']['sim_map']
        common_anchor = aux['deep']['common_anchor']
        feat_vis = aux['feat_vis_deep']
        feat_ir = aux['feat_ir_deep']
        loss += torch.mean(sim_map * (reduce_mean_map(torch.abs(common_anchor - feat_vis)) + reduce_mean_map(torch.abs(common_anchor - feat_ir))))
        count += 1
    if count == 0:
        return zero_loss(aux)
    return loss / count

def compute_orth_loss(aux):
    loss = 0.0
    count = 0
    if aux['shallow'] is not None:
        common_anchor = aux['shallow']['common_anchor']
        diff_vis = aux['shallow']['diff_vis']
        diff_ir = aux['shallow']['diff_ir']
        loss += torch.mean(torch.abs(torch.sum(common_anchor * diff_vis, dim=1, keepdim=True)))
        loss += torch.mean(torch.abs(torch.sum(common_anchor * diff_ir, dim=1, keepdim=True)))
        count += 1
    if aux['deep'] is not None:
        common_anchor = aux['deep']['common_anchor']
        diff_vis = aux['deep']['diff_vis']
        diff_ir = aux['deep']['diff_ir']
        loss += torch.mean(torch.abs(torch.sum(common_anchor * diff_vis, dim=1, keepdim=True)))
        loss += torch.mean(torch.abs(torch.sum(common_anchor * diff_ir, dim=1, keepdim=True)))
        count += 1
    if count == 0:
        return zero_loss(aux)
    return loss / count

def entropy(prob, dim=1, eps=1e-08):
    prob = torch.clamp(prob, min=eps, max=1.0)
    return -torch.sum(prob * torch.log(prob), dim=dim)

def normalize_map(x, eps=1e-06):
    """
    Per-sample min-max normalization.
    x: [B,1,H,W]
    """
    b = x.shape[0]
    x_flat = x.view(b, -1)
    x_min = x_flat.min(dim=1)[0].view(b, 1, 1, 1)
    x_max = x_flat.max(dim=1)[0].view(b, 1, 1, 1)
    return (x - x_min) / (x_max - x_min + eps)

def get_prototypes_from_model(model):
    m = unwrap_model(model)
    return m.pgsf.prototype_assignment.prototypes

def compute_proto_div_loss(model):
    """
    L_div:
        Encourage prototype vectors to be different.

    Minimize off-diagonal cosine similarity.
    """
    prototypes = get_prototypes_from_model(model)
    p = F.normalize(prototypes, p=2, dim=1, eps=1e-06)
    sim = torch.matmul(p, p.t())
    eye = torch.eye(sim.shape[0], device=sim.device, dtype=sim.dtype)
    off_diag = sim * (1.0 - eye)
    return torch.mean(torch.abs(off_diag))

def build_high_difference_weight(aux, temperature=0.2, use_topk=False, topk_ratio=0.3):
    """
    Build a soft mask for high-difference regions from raw D_ir / D_vis.

    diff_strength = mean(|D_ir| + |D_vis|)
    """
    protoaff = aux.get('protoaff', None)
    deep = aux.get('deep', None)
    if protoaff is None or deep is None:
        return None
    diff_ir = deep['diff_ir']
    diff_vis = deep['diff_vis']
    diff_strength = torch.mean(torch.abs(diff_ir) + torch.abs(diff_vis), dim=1, keepdim=True)
    diff_strength = normalize_map(diff_strength).detach()
    if use_topk:
        b, _, h, w = diff_strength.shape
        flat = diff_strength.view(b, -1)
        k = max(1, int(flat.shape[1] * topk_ratio))
        threshold = torch.topk(flat, k=k, dim=1)[0][:, -1].view(b, 1, 1, 1)
        mask = (diff_strength >= threshold).float()
        return mask.detach()
    weight = torch.softmax(diff_strength.view(diff_strength.shape[0], -1) / max(temperature, 1e-06), dim=1)
    weight = weight.view_as(diff_strength)
    weight = weight * diff_strength.numel() / diff_strength.shape[0]
    return weight.detach()

def compute_proto_conf_loss(aux, temperature=0.2, use_topk=False, topk_ratio=0.3):
    """
    L_conf:
        Encourage assignment to be more confident in high-difference regions.

    This is intentionally applied only to high-difference regions.
    """
    protoaff = aux.get('protoaff', None)
    if protoaff is None:
        return zero_loss(aux)
    A_ir = protoaff['A_ir']
    A_vis = protoaff['A_vis']
    A = 0.5 * (A_ir + A_vis)
    assign_entropy = entropy(A, dim=1)
    diff_weight = build_high_difference_weight(aux=aux, temperature=temperature, use_topk=use_topk, topk_ratio=topk_ratio)
    if diff_weight is None:
        return zero_loss(aux)
    diff_weight = diff_weight.squeeze(1)
    loss = (assign_entropy * diff_weight).sum() / (diff_weight.sum() + 1e-08)
    return loss


def dmr_weight_scale(epoch, start_epoch, warmup_epochs):
    """
    epoch is 1-based index.
    """
    if epoch < start_epoch:
        return 0.0
    if warmup_epochs <= 0:
        return 1.0
    return min(1.0, float(epoch - start_epoch + 1) / float(warmup_epochs))


def compute_protofusion_losses(model, criteria_fusion, data_VIS, data_IR,
                               data_Fuse, aux, epoch, opt, scale_dmr):
    """Compute the original five-term objective; epoch is zero-based.

    Returns the differentiable total and component tensors, plus the stage
    used by the training logger. DMR scale is supplied by dmr_weight_scale.
    """
    device = data_Fuse.device
    fusionloss, _, _ = criteria_fusion(data_VIS, data_IR, data_Fuse)
    if epoch < opt.epoch_gap:
        stage_name = 'warmup'
        loss_shared = torch.tensor(0.0, device=device)
        loss_orth = torch.tensor(0.0, device=device)
        loss_proto_div = torch.tensor(0.0, device=device)
        loss_proto_conf = torch.tensor(0.0, device=device)
        loss = fusionloss
    else:
        stage_name = 'full'
        loss_shared = compute_shared_loss(aux)
        loss_orth = compute_orth_loss(aux)
        if scale_dmr > 0 and opt.lambda_proto_div > 0:
            loss_proto_div = compute_proto_div_loss(model)
        else:
            loss_proto_div = zero_loss(aux)
        if scale_dmr > 0 and opt.lambda_proto_conf > 0:
            loss_proto_conf = compute_proto_conf_loss(aux=aux, temperature=opt.conf_temperature, use_topk=opt.conf_use_topk, topk_ratio=opt.conf_topk_ratio)
        else:
            loss_proto_conf = zero_loss(aux)
        loss = fusionloss + opt.lambda_shared * loss_shared + opt.lambda_orth * loss_orth + scale_dmr * opt.lambda_proto_div * loss_proto_div + scale_dmr * opt.lambda_proto_conf * loss_proto_conf
    return {
        'total': loss,
        'fusion': fusionloss,
        'shared': loss_shared,
        'orth': loss_orth,
        'proto_div': loss_proto_div,
        'proto_conf': loss_proto_conf,
        'stage': stage_name,
    }
