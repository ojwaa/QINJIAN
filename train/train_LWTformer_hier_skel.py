"""
LWTformer effective baseline path:
  LWTformer + StrokeAwareLoss + auxiliary skeleton head + hierarchical D.

This intentionally avoids the SBD disentanglement blocks that underperformed in
the recent run.  The discriminator is "hierarchical" in a lightweight sense:
  1) global discriminator sees the full restored image;
  2) stroke discriminator sees image concatenated with the GT stroke mask.

Recommended start:
  python dataset/precompute_stroke_masks.py --root ./data/data_new_128 --splits train val --workers 8
  python train/train_LWTformer_hier_skel.py --arch LWTformer-B --dim 32 --batch_size 8 \
    --use_precomputed_masks --train_workers 4 --eval_workers 2 \
    --pretrain_weights ./logs/QinJian/Restoration/LWTformer_plus/models/model_latest.pth
"""

import os
import sys

from torch.utils import tensorboard

dir_name = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(dir_name, '../dataset/'))
sys.path.append(os.path.join(dir_name, '..'))

import argparse
import datetime
import random
import time
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from torch.utils.data import DataLoader
from timm.utils import NativeScaler
from tqdm import tqdm

from basicsr.archs.discriminator_arch import UNetDiscriminatorSN
from basicsr.losses.gan_loss import GANLoss, r1_penalty
from dataset.dataset_denoise import get_training_data, get_validation_data
from models.LWTformer import LWTformer
from options import train_LWTformer_options
from stroke_loss import StrokeAwareLoss, batch_create_skeleton_masks, batch_create_stroke_binary_masks
from warmup_scheduler import GradualWarmupScheduler
import utils


def add_local_args(parser):
    parser.add_argument('--exp_name', type=str, default='LWTformer_HierD_Skel',
                        help='experiment folder under save_dir/dataset/task')
    parser.add_argument('--gan_warmup_epochs', type=int, default=5)
    parser.add_argument('--gan_weight', type=float, default=0.05)
    parser.add_argument('--global_gan_weight', type=float, default=1.0)
    parser.add_argument('--stroke_gan_weight', type=float, default=1.0)
    parser.add_argument('--skeleton_weight', type=float, default=0.1)
    parser.add_argument('--r1_weight', type=float, default=0.0,
                        help='R1 regularization weight; 0 disables it for speed/stability')
    return parser


def build_generator(opt):
    dim = opt.dim
    if opt.arch == 'LWTformer-L':
        dim = 48
    elif opt.arch in ['LWTformer-B', 'LWTformer']:
        dim = opt.dim
    else:
        raise ValueError(f'Unsupported arch for this script: {opt.arch}')

    return LWTformer(
        inp_channels=3, out_channels=3, dim=dim,
        enc_blk_num=[4, 6, 6], middle_blk_num=8, dec_blk_num=[6, 6, 4],
        num_refinement_blocks=4,
        enc_heads=[1, 2, 4], middle_heads=8, dec_heads=[4, 2, 1],
        refinement_heads=4,
        ffn_expansion_factor=2.66, bias=False, LayerNorm_type='BiasFree',
        use_skeleton_head=True,
    )


def load_compatible(model, weights):
    if not weights or str(weights).lower() in ['none', 'null', 'scratch']:
        print('===> Training from scratch (no pretrained generator weights)')
        return
    print(f'===> Loading compatible generator weights from {weights}')
    ckpt = torch.load(weights, map_location='cpu')
    state = ckpt.get('state_dict', ckpt)
    state = OrderedDict((k.replace('module.', ''), v) for k, v in state.items())
    model_state = model.state_dict()
    compatible = {k: v for k, v in state.items() if k in model_state and v.shape == model_state[k].shape}
    skipped = len(state) - len(compatible)
    model_state.update(compatible)
    model.load_state_dict(model_state, strict=True)
    loaded = sum(v.numel() for v in compatible.values()) / 1e6
    total = sum(p.numel() for p in model.parameters()) / 1e6
    print(f'  Compatible weights: {loaded:.1f}M / {total:.1f}M ({loaded / total * 100:.0f}%), skipped={skipped}')


def mixup_with_masks(target, input_, stroke_weight, stroke_binary, skel_gt):
    bs = target.size(0)
    indices = torch.randperm(bs, device=target.device)
    lam = torch.distributions.beta.Beta(
        torch.tensor([1.2], device=target.device),
        torch.tensor([1.2], device=target.device)
    ).rsample((bs, 1)).view(-1, 1, 1, 1)
    target = lam * target + (1 - lam) * target[indices]
    input_ = lam * input_ + (1 - lam) * input_[indices]
    if stroke_weight is not None:
        stroke_weight = lam * stroke_weight + (1 - lam) * stroke_weight[indices]
    if stroke_binary is not None:
        stroke_binary = lam * stroke_binary + (1 - lam) * stroke_binary[indices]
    if skel_gt is not None:
        skel_gt = lam * skel_gt + (1 - lam) * skel_gt[indices]
    return target, input_, stroke_weight, stroke_binary, skel_gt


def d_stroke_input(img, mask):
    return torch.cat([img * mask, mask], dim=1)


def main():
    parser = train_LWTformer_options.Options().init(
        argparse.ArgumentParser(description='LWTformer + HierD + Skeleton')
    )
    opt = add_local_args(parser).parse_args()
    print(opt)

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = opt.gpu
    torch.backends.cudnn.benchmark = True

    random.seed(1234)
    np.random.seed(1234)
    torch.manual_seed(1234)
    torch.cuda.manual_seed_all(1234)

    log_dir = os.path.join(opt.save_dir, opt.dataset, opt.task, opt.exp_name)
    result_dir = os.path.join(log_dir, 'results')
    model_dir = os.path.join(log_dir, 'models')
    tb_log_dir = os.path.join(log_dir, 'tb_log')
    utils.mkdir(result_dir)
    utils.mkdir(model_dir)
    utils.mkdir(tb_log_dir)
    tb_writer = tensorboard.SummaryWriter(log_dir=tb_log_dir)
    logname = os.path.join(log_dir, datetime.datetime.now().isoformat().replace(':', '-') + '.txt')

    with open(logname, 'a') as f:
        f.write('=== LWTformer + Hierarchical D + Skeleton Head ===\n')
        f.write(str(opt) + '\n')

    print('===> Building generator with skeleton head')
    net_g = build_generator(opt)
    load_compatible(net_g, opt.pretrain_weights)
    net_g = torch.nn.DataParallel(net_g).cuda()

    print('===> Building hierarchical discriminators')
    net_d_global = UNetDiscriminatorSN(num_in_ch=3, num_feat=64, skip_connection=True).cuda()
    net_d_stroke = UNetDiscriminatorSN(num_in_ch=4, num_feat=64, skip_connection=True).cuda()

    optimizer_g = optim.AdamW(net_g.parameters(), lr=opt.lr_initial,
                              betas=(opt.beta1, opt.beta2), eps=1e-8,
                              weight_decay=opt.weight_decay)
    optimizer_d = optim.AdamW(
        list(net_d_global.parameters()) + list(net_d_stroke.parameters()),
        lr=opt.lr_initial * 2, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0)

    if opt.warmup:
        warmup_epochs = opt.warmup_epochs
        scheduler_g = GradualWarmupScheduler(
            optimizer_g, multiplier=1, total_epoch=warmup_epochs,
            after_scheduler=CosineAnnealingLR(optimizer_g, opt.nepoch - warmup_epochs, eta_min=opt.lr_end))
        scheduler_d = GradualWarmupScheduler(
            optimizer_d, multiplier=1, total_epoch=warmup_epochs,
            after_scheduler=CosineAnnealingLR(optimizer_d, opt.nepoch - warmup_epochs, eta_min=opt.lr_end * 2))
        scheduler_g.step()
        scheduler_d.step()
    else:
        scheduler_g = StepLR(optimizer_g, step_size=50, gamma=0.5)
        scheduler_d = StepLR(optimizer_d, step_size=50, gamma=0.5)

    criterion_rec = StrokeAwareLoss(
        alpha=1.0, beta=0.01, stroke_weight=0.5,
        dilate_radius=3, use_perceptual=True, polarity='auto',
        bw_weight=0.2, chroma_weight=0.05, bg_hf_weight=0.02
    ).cuda()
    criterion_gan = GANLoss('hinge', real_label_val=1.0, fake_label_val=0.0,
                            loss_weight=opt.gan_weight).cuda()

    img_options_train = {
        'patch_size': opt.train_ps,
        'use_precomputed_masks': opt.use_precomputed_masks,
        'mask_dir': opt.mask_dir if opt.mask_dir else os.path.join(opt.train_dir, 'masks'),
    }
    if opt.use_precomputed_masks:
        print(f"Using precomputed masks from: {img_options_train['mask_dir']}")
    train_dataset = get_training_data(opt.train_dir, img_options_train)
    train_loader = DataLoader(train_dataset, batch_size=opt.batch_size, shuffle=True,
                              num_workers=opt.train_workers, pin_memory=True, drop_last=False)
    val_dataset = get_validation_data(opt.val_dir)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False,
                            num_workers=opt.eval_workers, pin_memory=True, drop_last=False)
    print(f'Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}')

    def validate():
        net_g.eval()
        total_psnr = 0.0
        count = 0
        with torch.no_grad():
            for vi, data_val in enumerate(val_loader):
                if getattr(opt, 'debug_val_batches', 0) and vi >= opt.debug_val_batches:
                    break
                target = data_val[0].cuda()
                input_ = data_val[1].cuda()
                with torch.amp.autocast(device_type='cuda'):
                    out = net_g(input_)
                    restored = out[0] if isinstance(out, (tuple, list)) else out
                restored = torch.clamp(restored, 0, 1)
                mse = F.mse_loss(restored, target)
                psnr = 20 * torch.log10(1.0 / torch.sqrt(mse)) if mse > 0 else torch.tensor(100.0, device=target.device)
                total_psnr += psnr.item()
                count += 1
        net_g.train()
        return total_psnr / max(count, 1)

    print(f'===> Start Epoch 1 End Epoch {opt.nepoch}')
    scaler = NativeScaler()
    best_psnr = 0.0
    best_epoch = 0
    no_improve = 0

    for epoch in range(1, opt.nepoch + 1):
        start = time.time()
        stats = {'g': 0.0, 'rec': 0.0, 'skel': 0.0, 'gan': 0.0, 'd': 0.0}
        enable_gan = epoch > opt.gan_warmup_epochs
        pbar = tqdm(train_loader, desc=f'Epoch {epoch}/{opt.nepoch}')

        for i, data in enumerate(pbar):
            if getattr(opt, 'debug_batches', 0) and i >= opt.debug_batches:
                break

            target = data[0].cuda(non_blocking=True)
            input_ = data[1].cuda(non_blocking=True)
            has_masks = len(data) >= 7
            if has_masks:
                stroke_weight = data[4].cuda(non_blocking=True).float()
                stroke_binary = data[5].cuda(non_blocking=True).float().clamp(0, 1)
                skel_gt = data[6].cuda(non_blocking=True).float().clamp(0, 1)
            else:
                with torch.no_grad():
                    stroke_weight = None
                    stroke_binary = batch_create_stroke_binary_masks(target, dilate_radius=1, polarity='auto')
                    skel_gt = batch_create_skeleton_masks(target, dilate_radius=1, polarity='auto')

            if epoch > 5:
                target, input_, stroke_weight, stroke_binary, skel_gt = mixup_with_masks(
                    target, input_, stroke_weight, stroke_binary, skel_gt)

            # Generator
            for p in net_d_global.parameters():
                p.requires_grad = False
            for p in net_d_stroke.parameters():
                p.requires_grad = False
            optimizer_g.zero_grad()

            l_g_gan = torch.tensor(0.0, device=target.device)
            with torch.amp.autocast(device_type='cuda'):
                restored, skel_pred = net_g(input_)
                restored = torch.clamp(restored, 0, 1)
                l_rec, _ = criterion_rec(restored, target, stroke_mask=stroke_weight, stroke_binary=stroke_binary)
                l_skel = F.binary_cross_entropy_with_logits(skel_pred, skel_gt)
                l_g_total = l_rec + opt.skeleton_weight * l_skel
                if enable_gan:
                    l_g_global = criterion_gan(net_d_global(restored), True, is_disc=False)
                    l_g_stroke = criterion_gan(net_d_stroke(d_stroke_input(restored, stroke_binary)), True, is_disc=False)
                    l_g_gan = opt.global_gan_weight * l_g_global + opt.stroke_gan_weight * l_g_stroke
                    l_g_total = l_g_total + l_g_gan

            scaler(l_g_total, optimizer_g, parameters=net_g.parameters())

            stats['g'] += l_g_total.detach().item()
            stats['rec'] += l_rec.detach().item()
            stats['skel'] += l_skel.detach().item()
            stats['gan'] += l_g_gan.detach().item()

            # Discriminators
            if enable_gan:
                for p in net_d_global.parameters():
                    p.requires_grad = True
                for p in net_d_stroke.parameters():
                    p.requires_grad = True
                optimizer_d.zero_grad()

                with torch.amp.autocast(device_type='cuda'):
                    real_global = target
                    real_stroke = d_stroke_input(target, stroke_binary)
                    fake_global = restored.detach()
                    fake_stroke = d_stroke_input(restored.detach(), stroke_binary)

                    if opt.r1_weight > 0:
                        real_global.requires_grad_(True)
                        real_stroke.requires_grad_(True)
                    real_pred_g = net_d_global(real_global)
                    real_pred_s = net_d_stroke(real_stroke)
                    l_d_real = (
                        opt.global_gan_weight * criterion_gan(real_pred_g, True, is_disc=True) +
                        opt.stroke_gan_weight * criterion_gan(real_pred_s, True, is_disc=True)
                    )
                    if opt.r1_weight > 0:
                        l_d_real = l_d_real + opt.r1_weight * (
                            r1_penalty(real_pred_g, real_global) + r1_penalty(real_pred_s, real_stroke)
                        )
                    l_d_fake = (
                        opt.global_gan_weight * criterion_gan(net_d_global(fake_global), False, is_disc=True) +
                        opt.stroke_gan_weight * criterion_gan(net_d_stroke(fake_stroke), False, is_disc=True)
                    )
                    l_d_total = 0.5 * (l_d_real + l_d_fake)

                scaler(l_d_total, optimizer_d, parameters=list(net_d_global.parameters()) + list(net_d_stroke.parameters()))
                stats['d'] += l_d_total.detach().item()

            pbar.set_postfix({
                'G': f'{l_g_total.detach().item():.3f}',
                'Rec': f'{l_rec.detach().item():.3f}',
                'Skel': f'{l_skel.detach().item():.3f}',
                'D': f'{stats["d"]:.2f}' if enable_gan else 'off',
            })

        scheduler_g.step()
        scheduler_d.step()
        elapsed = time.time() - start
        print(f"Epoch {epoch} | Time: {elapsed:.1f}s | G: {stats['g']:.2f} | Rec: {stats['rec']:.2f} | "
              f"Skel: {stats['skel']:.4f} | GAN: {stats['gan']:.4f} | D: {stats['d']:.4f}")
        with open(logname, 'a') as f:
            f.write(f"Epoch {epoch} | Time: {elapsed:.1f}s | G: {stats['g']:.2f} | Rec: {stats['rec']:.2f} | "
                    f"Skel: {stats['skel']:.4f} | GAN: {stats['gan']:.4f} | D: {stats['d']:.4f}\n")
        tb_writer.add_scalar('Loss/G', stats['g'], epoch)
        tb_writer.add_scalar('Loss/Rec', stats['rec'], epoch)
        tb_writer.add_scalar('Loss/Skeleton', stats['skel'], epoch)
        tb_writer.add_scalar('Loss/GAN', stats['gan'], epoch)
        tb_writer.add_scalar('Loss/D', stats['d'], epoch)

        save_dict = {
            'epoch': epoch,
            'state_dict': net_g.state_dict(),
            'discriminator_global': net_d_global.state_dict(),
            'discriminator_stroke': net_d_stroke.state_dict(),
            'optimizer_g': optimizer_g.state_dict(),
            'optimizer_d': optimizer_d.state_dict(),
        }

        if epoch % opt.val_interval == 0 or epoch == 1:
            val_psnr = validate()
            print(f"  Val PSNR: {val_psnr:.4f} dB | Best: {best_psnr:.4f} dB (epoch {best_epoch})")
            tb_writer.add_scalar('Val/PSNR', val_psnr, epoch)
            if val_psnr > best_psnr + opt.min_delta:
                best_psnr = val_psnr
                best_epoch = epoch
                no_improve = 0
                torch.save(save_dict, os.path.join(model_dir, 'model_best.pth'))
                print(f"  >>> New best model at epoch {epoch} (PSNR={best_psnr:.4f} dB)")
            else:
                no_improve += 1
                print(f"  No improvement: {no_improve}/{opt.early_stop_patience}")
            with open(logname, 'a') as f:
                f.write(f"  Val PSNR: {val_psnr:.4f} dB | Best: {best_psnr:.4f} (epoch {best_epoch}) | "
                        f"Patience: {no_improve}/{opt.early_stop_patience}\n")
            if no_improve >= opt.early_stop_patience:
                print(f"===> Early stopping at epoch {epoch}. Best PSNR={best_psnr:.4f} at epoch {best_epoch}")
                break

        torch.save(save_dict, os.path.join(model_dir, 'model_latest.pth'))

    print('=== Training complete ===')


if __name__ == '__main__':
    main()
