# from net_best import Restormer_Encoder, Restormer_Decoder, BaseFeatureExtraction, DetailFeatureExtraction,\
#                 Restormer_resolve_Encoder, SpecificFeatureCross
import os, cv2
from tqdm import tqdm
import numpy as np
from utils.Evaluator import Evaluator
import torch.nn.functional as F
import torch
import torch.nn as nn
from utils.img_read_save import img_save,image_read_cv2
import warnings
import logging
warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.CRITICAL)

os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
# for dataset_name in ["MSRS","M3FD_Fusion","FMB","Harvard"]:
# for dataset_name in ["MSRS","M3FD_Fusion","LLVIP_mini"]:
# for dataset_name in ["MSRS"]:
for dataset_name in ["Harvard"]:
# for dataset_name in ["M3FD_Test"]:
# for dataset_name in ["LLVIP_mini"]:
    
    model_name="TestModelFusion    "
    
    test_folder=os.path.join('test_img',dataset_name) 
    test_out_folder=os.path.join('test_result_out/CrossV2_ProtoAFF_C',dataset_name)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    eval_folder=test_out_folder  
    ori_img_folder=test_folder

    ir_folder = os.path.join(ori_img_folder, "ir")
    vi_folder = os.path.join(ori_img_folder, "vi")
    img_list = os.listdir(ir_folder)


    metric_result = torch.zeros(14, device=device, dtype=torch.float32)

    print(dataset_name, " Calculate Start!")
    with torch.no_grad():
        for img_name in tqdm(img_list, desc="Calculating metrics", ncols=100):
            ir_path = os.path.join(ori_img_folder, "ir", img_name)
            vi_path = os.path.join(ori_img_folder, "vi", img_name)
            fi_path = os.path.join(eval_folder, img_name.split('.')[0] + ".png")

            # print(fi_path)

            ir_np = image_read_cv2(ir_path, 'GRAY')
            vi_np = image_read_cv2(vi_path, 'GRAY')
            fi_np = image_read_cv2(fi_path, 'GRAY')

            ir = torch.from_numpy(ir_np).float().to(device)
            vi = torch.from_numpy(vi_np).float().to(device)
            fi = torch.from_numpy(fi_np).float().to(device)

            if fi.shape != vi.shape:
                fi = F.interpolate(
                    fi.unsqueeze(0).unsqueeze(0),
                    size=(vi.shape[0], vi.shape[1]),
                    mode='bilinear',
                    align_corners=False
                ).squeeze(0).squeeze(0)

            cur_metrics = torch.stack([
                Evaluator.EN(fi),
                Evaluator.SD(fi),
                Evaluator.SF(fi),
                Evaluator.MI(fi, ir, vi),
                Evaluator.SCD(fi, ir, vi),
                Evaluator.VIFF(fi, ir, vi),
                Evaluator.Qabf(fi, ir, vi),
                Evaluator.SSIM(fi, ir, vi),
                Evaluator.AG(fi),
                Evaluator.CC(fi, ir, vi),
                Evaluator.PSNR(fi, ir, vi),
                Evaluator.EI(fi),
                Evaluator.Q_CB(fi, ir, vi),
                Evaluator.Q_CV(fi, ir, vi)
            ])

            metric_result += cur_metrics

    metric_result = (metric_result / len(img_list)).detach().cpu().numpy()
    print("\n"*2+"="*120)
    print("The test result of "+dataset_name+' :')
    print("\t\t\t EN\t SD\t SF\t MI\tSCD\tVIF\tQabf\tSSIM\tAG\tCC\tPSNR\tEI\tQcb\tQcv")
    print(model_name+'\t'+str(np.round(metric_result[0], 2))+'\t'
            +str(np.round(metric_result[1], 2))+'\t'
            +str(np.round(metric_result[2], 2))+'\t'
            +str(np.round(metric_result[3], 2))+'\t'
            +str(np.round(metric_result[4], 2))+'\t'
            +str(np.round(metric_result[5], 2))+'\t'
            +str(np.round(metric_result[6], 2))+'\t'
            +str(np.round(metric_result[7], 2))+'\t'
            +str(np.round(metric_result[8], 2))+'\t'
            +str(np.round(metric_result[9], 2))+'\t'
            +str(np.round(metric_result[10], 2))+'\t'
            +str(np.round(metric_result[11], 2))+'\t'
            +str(np.round(metric_result[12], 2))+'\t'
            +str(np.round(metric_result[13], 2))
            )
    print("="*120,"\n")