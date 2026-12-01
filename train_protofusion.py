import os
import sys
import time
import json
import csv
import datetime
import argparse
import random
import logging
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from nets.protofusion import ProtoFusion
from utils.dataset import H5Dataset
from utils.loss import (
    Fusionloss,
    compute_protofusion_losses,
    dmr_weight_scale,
    tensor_to_float,
)

def parse_option():
    parser = argparse.ArgumentParser('Train ProtoFusion', add_help=True)
    parser.add_argument('--gpu', type=str, default='0,1')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--model_str', type=str, default='ProtoFusion')
    parser.add_argument('--train_h5_path', type=str, default='MSRS_train/MSRS_train_imgsize_128_stride_200.h5')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--shuffle', action='store_true')
    parser.add_argument('--num_epochs', type=int, default=80)
    parser.add_argument('--epoch_gap', type=int, default=10)
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--weight_decay', type=float, default=0.0)
    parser.add_argument('--clip_grad_norm_value', type=float, default=0.01)
    parser.add_argument('--optim_step', type=int, default=20)
    parser.add_argument('--optim_gamma', type=float, default=0.5)
    parser.add_argument('--min_lr', type=float, default=1e-06)
    parser.add_argument('--inp_channels', type=int, default=1)
    parser.add_argument('--out_channels', type=int, default=1)
    parser.add_argument('--dim', type=int, default=64)
    parser.add_argument('--num_blocks1', type=int, default=4)
    parser.add_argument('--num_blocks2', type=int, default=4)
    parser.add_argument('--head1', type=int, default=8)
    parser.add_argument('--head2', type=int, default=8)
    parser.add_argument('--head3', type=int, default=8)
    parser.add_argument('--ffn_expansion_factor', type=float, default=2.0)
    parser.add_argument('--bias', action='store_true')
    parser.add_argument('--LayerNorm_type', type=str, default='WithBias')
    parser.add_argument('--proto_dim', type=int, default=32)
    parser.add_argument('--num_prototypes', type=int, default=8)
    parser.add_argument('--proto_temperature', type=float, default=0.2)
    parser.add_argument('--complementary_bias', type=float, default=1.5)
    parser.add_argument('--use_output_proj', action='store_true')
    parser.add_argument('--lambda_shared', type=float, default=0.1)
    parser.add_argument('--lambda_orth', type=float, default=0.1)
    parser.add_argument('--lambda_proto_div', type=float, default=0.0001)
    parser.add_argument('--lambda_proto_conf', type=float, default=0.0001)
    parser.add_argument('--dmr_start_epoch', type=int, default=40)
    parser.add_argument('--dmr_warmup_epochs', type=int, default=10)
    parser.add_argument('--conf_temperature', type=float, default=0.2)
    parser.add_argument('--conf_use_topk', action='store_true')
    parser.add_argument('--conf_topk_ratio', type=float, default=0.3)
    parser.add_argument('--save_dir', type=str, default='models/ProtoFusion')
    parser.add_argument('--log_dir', type=str, default='logs/ProtoFusion')
    parser.add_argument('--print_freq', type=int, default=10)
    parser.add_argument('--save_freq', type=int, default=10)
    parser.add_argument('--save_latest', action='store_true')
    return parser.parse_args()

def set_random_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def create_logger(log_file):
    logger = logging.getLogger(log_file)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        formatter = logging.Formatter('%(asctime)s - %(message)s')
        file_handler = logging.FileHandler(log_file, mode='w', encoding='utf-8')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(logging.Formatter('%(message)s'))
        stream_handler.addFilter(lambda record: getattr(record, 'console_progress', False))
        logger.addHandler(stream_handler)
    return logger

def save_config(opt, config_path):
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(vars(opt), f, indent=4, ensure_ascii=False)

def init_csv_logger(csv_path):
    f = open(csv_path, 'w', newline='', encoding='utf-8')
    writer = csv.writer(f)
    writer.writerow(['epoch', 'iter', 'stage', 'lr', 'loss_total', 'loss_fusion', 'loss_shared', 'loss_orth', 'loss_proto_div', 'loss_proto_conf'])
    return (f, writer)

def save_checkpoint(model, optimizer, scheduler, opt, epoch, save_path, logger=None):
    checkpoint = {'epoch': epoch, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'config': vars(opt)}
    torch.save(checkpoint, save_path)
    if logger is not None:
        logger.info('Checkpoint saved to: %s', save_path)

def main():
    opt = parse_option()
    os.environ['CUDA_VISIBLE_DEVICES'] = opt.gpu
    os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
    os.makedirs(opt.save_dir, exist_ok=True)
    os.makedirs(opt.log_dir, exist_ok=True)
    set_random_seed(opt.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.backends.cudnn.benchmark = True
    timestamp = datetime.datetime.now().strftime('%m-%d-%H-%M')
    run_name = '{}_{}'.format(opt.model_str, timestamp)
    log_file = os.path.join(opt.log_dir, run_name + '.log')
    csv_file = os.path.join(opt.log_dir, run_name + '.csv')
    config_file = os.path.join(opt.log_dir, run_name + '_config.json')
    logger = create_logger(log_file)
    save_config(opt, config_file)
    csv_f, csv_writer = init_csv_logger(csv_file)
    logger.info('Start training ProtoFusion')
    logger.info('Run name: %s', run_name)
    for k, v in vars(opt).items():
        logger.info('  %s: %s', k, v)
    criteria_fusion = Fusionloss()
    model = nn.DataParallel(ProtoFusion(inp_channels=opt.inp_channels, out_channels=opt.out_channels, dim=opt.dim, num_blocks=[opt.num_blocks1, opt.num_blocks2], heads=[opt.head1, opt.head2, opt.head3], ffn_expansion_factor=opt.ffn_expansion_factor, bias=opt.bias, LayerNorm_type=opt.LayerNorm_type, proto_dim=opt.proto_dim, num_prototypes=opt.num_prototypes, proto_temperature=opt.proto_temperature, complementary_bias=opt.complementary_bias, use_output_proj=opt.use_output_proj)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=opt.lr, weight_decay=opt.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=opt.optim_step, gamma=opt.optim_gamma)
    trainloader = DataLoader(H5Dataset(opt.train_h5_path), batch_size=opt.batch_size, shuffle=opt.shuffle, num_workers=opt.num_workers)
    prev_time = time.time()
    for epoch in range(opt.num_epochs):
        epoch_index = epoch + 1
        epoch_loss_total = 0.0
        epoch_loss_fusion = 0.0
        epoch_loss_shared = 0.0
        epoch_loss_orth = 0.0
        epoch_loss_proto_div = 0.0
        epoch_loss_proto_conf = 0.0
        scale_dmr = dmr_weight_scale(epoch=epoch_index, start_epoch=opt.dmr_start_epoch, warmup_epochs=opt.dmr_warmup_epochs)
        for i, (data_VIS, data_IR) in enumerate(trainloader):
            data_VIS = data_VIS.to(device)
            data_IR = data_IR.to(device)
            model.train()
            model.zero_grad()
            optimizer.zero_grad()
            data_Fuse, aux = model(data_VIS, data_IR)
            losses = compute_protofusion_losses(
                model, criteria_fusion, data_VIS, data_IR, data_Fuse, aux,
                epoch, opt, scale_dmr,
            )
            loss = losses['total']
            fusionloss = losses['fusion']
            loss_shared = losses['shared']
            loss_orth = losses['orth']
            loss_proto_div = losses['proto_div']
            loss_proto_conf = losses['proto_conf']
            stage_name = losses['stage']
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=opt.clip_grad_norm_value, norm_type=2)
            optimizer.step()
            loss_total_value = tensor_to_float(loss)
            loss_fusion_value = tensor_to_float(fusionloss)
            loss_shared_value = tensor_to_float(loss_shared)
            loss_orth_value = tensor_to_float(loss_orth)
            loss_proto_div_value = tensor_to_float(loss_proto_div)
            loss_proto_conf_value = tensor_to_float(loss_proto_conf)
            current_lr = optimizer.param_groups[0]['lr']
            epoch_loss_total += loss_total_value
            epoch_loss_fusion += loss_fusion_value
            epoch_loss_shared += loss_shared_value
            epoch_loss_orth += loss_orth_value
            epoch_loss_proto_div += loss_proto_div_value
            epoch_loss_proto_conf += loss_proto_conf_value
            csv_writer.writerow([epoch_index, i + 1, stage_name, current_lr, loss_total_value, loss_fusion_value, loss_shared_value, loss_orth_value, loss_proto_div_value, loss_proto_conf_value])
            batches_done = epoch * len(trainloader) + i
            batches_left = opt.num_epochs * len(trainloader) - batches_done
            time_left = datetime.timedelta(seconds=batches_left * (time.time() - prev_time))
            prev_time = time.time()
            if (i + 1) % opt.print_freq == 0 or i + 1 == len(trainloader):
                logger.info('[loss_total: {:.6f}] [fusion: {:.6f}] [shared: {:.6f}] [orth: {:.6f}] [div: {:.6f}] [conf: {:.6f}] ETA: {}'.format(loss_total_value, loss_fusion_value, loss_shared_value, loss_orth_value, loss_proto_div_value, loss_proto_conf_value, str(time_left)[:10]), extra={'console_progress': True})
        scheduler.step()
        if optimizer.param_groups[0]['lr'] <= opt.min_lr:
            optimizer.param_groups[0]['lr'] = opt.min_lr
        num_batches = len(trainloader)
        logger.info('Epoch {} Summary | lr={:.8f} | total={:.6f} | fusion={:.6f} | shared={:.6f} | orth={:.6f} | div={:.6f} | conf={:.6f}'.format(epoch_index, optimizer.param_groups[0]['lr'], epoch_loss_total / num_batches, epoch_loss_fusion / num_batches, epoch_loss_shared / num_batches, epoch_loss_orth / num_batches, epoch_loss_proto_div / num_batches, epoch_loss_proto_conf / num_batches))
        if opt.save_latest:
            latest_path = os.path.join(opt.save_dir, '{}_latest.pth'.format(opt.model_str))
            save_checkpoint(model, optimizer, scheduler, opt, epoch_index, latest_path, logger)
        if epoch_index % opt.save_freq == 0:
            ckpt_name = '{}_epoch_{:03d}.pth'.format(opt.model_str, epoch_index)
            ckpt_path = os.path.join(opt.save_dir, ckpt_name)
            save_checkpoint(model, optimizer, scheduler, opt, epoch_index, ckpt_path, logger)
    final_name = '{}_{}_final.pth'.format(opt.model_str, timestamp)
    final_path = os.path.join(opt.save_dir, final_name)
    save_checkpoint(model, optimizer, scheduler, opt, opt.num_epochs, final_path, logger)
    logger.info('Training finished.')
    csv_f.close()
if __name__ == '__main__':
    main()
