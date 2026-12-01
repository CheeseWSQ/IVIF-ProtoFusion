import os
import cv2
import warnings
import logging
import numpy as np
from tqdm import tqdm
import torch
from nets.protofusion import ProtoFusion
from utils.img_read_save import image_read_cv2
warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.CRITICAL)
os.environ['CUDA_VISIBLE_DEVICES'] = '0,1,2,3'
MODEL_PATH = 'models/ProtoFusion.pth'
SAVE_ROOT = 'test_result_out/ProtoFusion'
DATASET_LIST = ['MSRS_detect']
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def build_model():
    model = ProtoFusion(inp_channels=1, out_channels=1, dim=64, num_blocks=[4, 4], heads=[8, 8, 8], ffn_expansion_factor=2.0, bias=False, LayerNorm_type='WithBias', proto_dim=32, num_prototypes=8, proto_temperature=0.2, complementary_bias=1.5, use_output_proj=False)
    return model

def load_checkpoint(model, ckpt_path, device='cuda'):
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    if isinstance(checkpoint, dict) and 'model' in checkpoint:
        state_dict = checkpoint['model']
    else:
        state_dict = checkpoint
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
    model.load_state_dict(new_state_dict, strict=True)
    return model

def gray_img_to_tensor(img_np, device):
    img = torch.from_numpy(img_np).float()
    if img.max() > 1.0:
        img = img / 255.0
    img = img.unsqueeze(0).unsqueeze(0).to(device)
    return img

def tensor_to_gray_img(tensor):
    tensor = torch.clamp(tensor, 0.0, 1.0)
    tensor = tensor.squeeze(0).squeeze(0).detach().cpu().numpy()
    img = (tensor * 255.0).round().astype(np.uint8)
    return img

def read_color_image(path):
    img_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(f'Cannot read color image: {path}')
    return img_bgr

def fuse_gray_with_color(visible_bgr, fused_gray):
    h, w = visible_bgr.shape[:2]
    if fused_gray.shape[0] != h or fused_gray.shape[1] != w:
        fused_gray = cv2.resize(fused_gray, (w, h), interpolation=cv2.INTER_LINEAR)
    visible_ycrcb = cv2.cvtColor(visible_bgr, cv2.COLOR_BGR2YCrCb)
    visible_ycrcb[:, :, 0] = fused_gray
    fused_bgr = cv2.cvtColor(visible_ycrcb, cv2.COLOR_YCrCb2BGR)
    return fused_bgr

@torch.no_grad()
def fuse_one_image(model, vi_gray_np, ir_gray_np, device):
    vi = gray_img_to_tensor(vi_gray_np, device)
    ir = gray_img_to_tensor(ir_gray_np, device)
    fused, _ = model(vi, ir)
    fused_gray_np = tensor_to_gray_img(fused)
    return fused_gray_np

def main():
    model = build_model()
    model = load_checkpoint(model, MODEL_PATH, DEVICE)
    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
    model = model.to(DEVICE)
    model.eval()
    for dataset_name in DATASET_LIST:
        test_folder = os.path.join('test_img', dataset_name)
        test_out_folder = os.path.join(SAVE_ROOT, dataset_name)
        os.makedirs(test_out_folder, exist_ok=True)
        ir_folder = os.path.join(test_folder, 'ir')
        vi_folder = os.path.join(test_folder, 'vi')
        img_list = sorted(os.listdir(ir_folder))
        print(dataset_name, 'Fuse Start!')
        with torch.no_grad():
            for img_name in tqdm(img_list, desc=f'{dataset_name}', ncols=100):
                ir_path = os.path.join(ir_folder, img_name)
                vi_path = os.path.join(vi_folder, img_name)
                ir_gray_np = image_read_cv2(ir_path, 'GRAY')
                vi_gray_np = image_read_cv2(vi_path, 'GRAY')
                vi_color_bgr = read_color_image(vi_path)
                fused_gray_np = fuse_one_image(model, vi_gray_np, ir_gray_np, DEVICE)
                fused_color_bgr = fuse_gray_with_color(vi_color_bgr, fused_gray_np)
                save_name = img_name.split('.')[0] + '.png'
                save_path = os.path.join(test_out_folder, save_name)
                cv2.imwrite(save_path, fused_color_bgr)
        print(dataset_name, 'Fuse Finished!')
        print('=' * 100)
if __name__ == '__main__':
    main()
