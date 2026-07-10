"""
SBD-LWTformer Training Script (Lightweight Channel-Group Version)
==================================================================
精简通道分组解耦：编码器输出 split C/2 → stroke group + bg group

创新整合：
1. SBD-LWTformer 架构：与原 LWTformer 编码器/解码器完全一致（+0.1% 参数）
2. 通道分组解耦：正交约束 + 通道去相关 + 骨架一致性
3. 笔画感知重建损失（StrokeAwareLoss）
4. GAN 对抗训练（可选）

优势：
- 可加载原 LWTformer 预训练权重（结构完全兼容）
- 训练速度 ≈ 原模型（无额外计算路径）
- 消融实验友好：disentangle_start_level / 损失权重可调
"""

import os
import sys

from torch.utils import tensorboard

dir_name = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(dir_name, '../dataset/'))
sys.path.append(os.path.join(dir_name, '..'))

import argparse
from options import train_LWTformer_options
import utils
from dataset.dataset_denoise import *


def main():
    ######### Parser ###########
    opt = train_LWTformer_options.Options().init(
        argparse.ArgumentParser(description='SBD-LWTformer training')
    ).parse_args()
    print(opt)

    ######### GPU Setup ###########
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = opt.gpu
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.backends.cudnn.benchmark = True

    import torch.optim as optim
    from torch.utils.data import DataLoader
    import random, time, datetime
    import numpy as np

    from tqdm import tqdm
    from warmup_scheduler import GradualWarmupScheduler
    from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR
    from timm.utils import NativeScaler

    # Import SBD-LWTformer and losses
    from models.SBD_LWTformer import SBDLWTformer, DisentanglementLoss
    from stroke_loss import StrokeAwareLoss, batch_create_skeleton_masks
    from losses import CharFreqPerceptualLoss

    # Optional GAN
    from basicsr.archs.discriminator_arch import UNetDiscriminatorSN
    from basicsr.losses.gan_loss import GANLoss, r1_penalty

    ######### Logs ###########
    # Use a new experiment folder so the polarity-aware/mask-guided version will
    # not overwrite checkpoints from the earlier SBD_LWTformer runs.
    log_dir = os.path.join(opt.save_dir, opt.dataset, opt.task, 'SBD_LWTformer_PA')
    os.makedirs(log_dir, exist_ok=True)
    logname = os.path.join(log_dir, datetime.datetime.now().isoformat().replace(':', '-') + '.txt')
    print("Current time:", datetime.datetime.now().isoformat())
    result_dir = os.path.join(log_dir, 'results')
    model_dir = os.path.join(log_dir, 'models')
    tb_log_dir = os.path.join(log_dir, 'tb_log')
    utils.mkdir(result_dir)
    utils.mkdir(model_dir)
    utils.mkdir(tb_log_dir)
    tb_writer = tensorboard.SummaryWriter(log_dir=tb_log_dir)

    with open(logname, 'a') as f:
        f.write("=== SBD-LWTformer Training ===\n")
        f.write(str(opt) + '\n')

    ######### Seeds ###########
    random.seed(1234)
    np.random.seed(1234)
    torch.manual_seed(1234)
    torch.cuda.manual_seed_all(1234)

    ######### Model ###########
    arch_dim = opt.dim if hasattr(opt, 'dim') else 32
    print(f"===> Building SBD-LWTformer (dim={arch_dim})...")
    # Keep CLI/default settings.  Use --pretrain_weights "" for training from
    # scratch, or a LWTformer checkpoint for compatible-weight fine-tuning.
    # Use --batch_size to match your GPU memory.
    if isinstance(opt.pretrain_weights, str) and opt.pretrain_weights.lower() in ['none', 'null', 'scratch']:
        opt.pretrain_weights = ''

    model = SBDLWTformer(
        inp_channels=3, out_channels=3, dim=arch_dim,
        enc_blk_num=[4, 6, 6], middle_blk_num=8, dec_blk_num=[6, 6, 4],
        num_refinement_blocks=4,
        enc_heads=[1, 2, 4], middle_heads=8, dec_heads=[4, 2, 1],
        refinement_heads=4,
        ffn_expansion_factor=2.66, bias=False, LayerNorm_type='BiasFree',
        disentangle_start_level=0
    )

    ######### Load Pretrained ###########
    # dim=32 模型较小，128x128 图片从头训练即可。
    # 如需加载预训练权重，设置 --pretrain_weights /path/to/checkpoint
    if opt.pretrain_weights:
        print(f"===> Loading pretrained LWTformer weights from {opt.pretrain_weights}")
        pretrain = torch.load(opt.pretrain_weights, map_location='cpu')
        if 'state_dict' in pretrain:
            pretrain_state = pretrain['state_dict']
        else:
            pretrain_state = pretrain
        pretrain_state = {k.replace('module.', ''): v for k, v in pretrain_state.items()}
        # Filter out size mismatches (different dim)
        model_dict = model.state_dict()
        compatible = {}
        skipped = 0
        for k, v in pretrain_state.items():
            if k in model_dict and v.shape == model_dict[k].shape:
                compatible[k] = v
            else:
                skipped += 1
        model_dict.update(compatible)
        model.load_state_dict(model_dict)
        loaded = sum(p.numel() for p in compatible.values()) / 1e6
        total = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"  Compatible weights: {loaded:.1f}M / {total:.1f}M ({loaded/total*100:.0f}%)")
        print(f"  Skipped (size mismatch): {skipped}")
    else:
        print("===> Training from scratch (no pretrained weights)")

    model = torch.nn.DataParallel(model)
    model.cuda()

    # Log
    with open(logname, 'a') as f:
        f.write(str(model) + '\n')

    ######### Discriminator (optional) ###########
    use_gan = False  # 从零训练，先不加 GAN，等 Rec 降到 <10 再考虑
    net_d = UNetDiscriminatorSN(num_in_ch=3, num_feat=64, skip_connection=True).cuda() if use_gan else None

    ######### Optimizers ###########
    start_epoch = 1
    optimizer_g = optim.AdamW(model.parameters(), lr=opt.lr_initial,
                               betas=(opt.beta1, opt.beta2), eps=1e-8,
                               weight_decay=opt.weight_decay)
    print(f"Generator optimizer: AdamW, lr={opt.lr_initial}")

    optimizer_d = optim.AdamW(net_d.parameters(), lr=opt.lr_initial * 2,
                               betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0) if use_gan else None

    ######### Schedulers ###########
    if opt.warmup:
        warmup_epochs = opt.warmup_epochs
        scheduler_cosine_g = CosineAnnealingLR(optimizer_g, opt.nepoch - warmup_epochs,
                                                eta_min=opt.lr_end)
        scheduler_g = GradualWarmupScheduler(optimizer_g, multiplier=1, total_epoch=warmup_epochs,
                                             after_scheduler=scheduler_cosine_g)
        scheduler_g.step()
        if use_gan:
            scheduler_cosine_d = CosineAnnealingLR(optimizer_d, opt.nepoch - warmup_epochs,
                                                    eta_min=opt.lr_end * 2)
            scheduler_d = GradualWarmupScheduler(optimizer_d, multiplier=1, total_epoch=warmup_epochs,
                                                 after_scheduler=scheduler_cosine_d)
            scheduler_d.step()
    else:
        scheduler_g = StepLR(optimizer_g, step_size=50, gamma=0.5)
        scheduler_d = StepLR(optimizer_d, step_size=50, gamma=0.5) if use_gan else None

    ######### Loss Functions ###########
    # 1. Reconstruction loss
    criterion_rec = StrokeAwareLoss(
        alpha=1.0, beta=0.01, stroke_weight=0.5,
        dilate_radius=3, use_perceptual=True, polarity='auto',
        # New constraints for black/white glyph restoration:
        # - bw_weight: prevent black strokes becoming gray and keep backgrounds clean
        # - chroma_weight: suppress RGB color noise on grayscale characters
        # - bg_hf_weight: suppress background high-frequency artifacts
        bw_weight=0.2, chroma_weight=0.05, bg_hf_weight=0.02
    ).cuda()

    # 2. Disentanglement loss (ORTHO + CH_DECORR + SKELETON)
    criterion_disentangle = DisentanglementLoss(ortho_weight=0.1, ch_decorr_weight=0.05,
                                                 skeleton_weight=0.5).cuda()

    # 3. GAN loss (low weight: training from scratch, generator weaker)
    criterion_gan = GANLoss(gan_type='hinge', real_label_val=1.0, fake_label_val=0.0,
                            loss_weight=0.01).cuda() if use_gan else None

    print("Losses: StrokeAwareRec + Disentangle(ortho+skel) + GAN(hinge)")
    with open(logname, 'a') as f:
        f.write("Losses: StrokeAwareRec + Disentangle(ortho+skel) + GAN(hinge)\n")

    ######### DataLoader ###########
    print('===> Loading datasets')
    img_options_train = {
        'patch_size': opt.train_ps,
        'use_precomputed_masks': opt.use_precomputed_masks,
        'mask_dir': opt.mask_dir if opt.mask_dir else os.path.join(opt.train_dir, 'masks'),
    }
    if opt.use_precomputed_masks:
        print(f"Using precomputed masks from: {img_options_train['mask_dir']}")
    train_dataset = get_training_data(opt.train_dir, img_options_train)
    train_loader = DataLoader(dataset=train_dataset, batch_size=opt.batch_size, shuffle=True,
                              num_workers=opt.train_workers, pin_memory=False, drop_last=False)

    len_trainset = train_dataset.__len__()
    print(f"Training samples: {len_trainset}")

    ######### Validation Loader ###########
    val_dataset = get_validation_data(opt.val_dir)
    val_loader = DataLoader(dataset=val_dataset, batch_size=1, shuffle=False,
                             num_workers=0, drop_last=False)
    len_valset = val_dataset.__len__()
    print(f"Validation samples: {len_valset}")

    def validate(epoch):
        """Quick validation: compute average PSNR on val set."""
        model.eval()
        total_psnr = 0.0
        count = 0
        with torch.no_grad():
            for vi, data_val in enumerate(val_loader):
                if getattr(opt, 'debug_val_batches', 0) and vi >= opt.debug_val_batches:
                    break
                target = data_val[0].cuda()
                input_ = data_val[1].cuda()
                with torch.amp.autocast(device_type='cuda'):
                    restored, _, _, _ = model(input_)
                restored = torch.clamp(restored, 0, 1)
                mse = F.mse_loss(restored, target)
                psnr = 20 * torch.log10(1.0 / torch.sqrt(mse)) if mse > 0 else torch.tensor(100.0)
                total_psnr += psnr.item()
                count += 1
        model.train()
        return total_psnr / count

    ######### Training Config ###########
    gan_warmup_epochs = 10
    val_interval = opt.val_interval
    patience = opt.early_stop_patience
    min_delta = opt.min_delta
    best_psnr = 0.0
    best_epoch = 0
    no_improve_count = 0
    print(f"GAN warmup: {gan_warmup_epochs} | Val every: {val_interval} | Early stop patience: {patience} | min_delta: {min_delta}")

    ######### Training Loop ###########
    print(f'===> Start Epoch {start_epoch} End Epoch {opt.nepoch}')
    loss_scaler = NativeScaler()
    torch.cuda.empty_cache()

    for epoch in range(start_epoch, opt.nepoch + 1):
        epoch_start = time.time()
        epoch_stats = {'g_loss': 0, 'd_loss': 0, 'rec': 0, 'ortho': 0, 'ch_decorr': 0, 'skel': 0, 'gan': 0}

        enable_gan = use_gan and (epoch > gan_warmup_epochs)
        train_tqdm = tqdm(train_loader, desc=f'Epoch {epoch}/{opt.nepoch}')

        for i, data in enumerate(train_tqdm, 0):
            if getattr(opt, 'debug_batches', 0) and i >= opt.debug_batches:
                break
            target = data[0].cuda()
            input_ = data[1].cuda()
            has_precomputed_masks = len(data) >= 7
            if has_precomputed_masks:
                stroke_weight = data[4].cuda(non_blocking=True).float()
                stroke_binary = data[5].cuda(non_blocking=True).float()
                skel_gt = data[6].cuda(non_blocking=True).float()
            else:
                stroke_weight = None
                stroke_binary = None
                skel_gt = None

            if epoch > 5:
                if has_precomputed_masks:
                    # Mix image targets and masks with the same lambda/permutation.
                    # BCE accepts soft skeleton targets, and the soft stroke masks
                    # remain valid weights for the stroke-aware loss.
                    bs = target.size(0)
                    indices = torch.randperm(bs, device=target.device)
                    lam = torch.distributions.beta.Beta(
                        torch.tensor([1.2], device=target.device),
                        torch.tensor([1.2], device=target.device)
                    ).rsample((bs, 1)).view(-1, 1, 1, 1)
                    target = lam * target + (1 - lam) * target[indices]
                    input_ = lam * input_ + (1 - lam) * input_[indices]
                    stroke_weight = lam * stroke_weight + (1 - lam) * stroke_weight[indices]
                    stroke_binary = lam * stroke_binary + (1 - lam) * stroke_binary[indices]
                    skel_gt = lam * skel_gt + (1 - lam) * skel_gt[indices]
                else:
                    target, input_ = utils.MixUp_AUG().aug(target, input_)

            # ======== 1. Update Generator ========
            if use_gan:
                for p in net_d.parameters():
                    p.requires_grad = False

            optimizer_g.zero_grad()

            l_g_gan = torch.tensor(0.0, device=input_.device)

            with torch.amp.autocast(device_type='cuda'):
                # Forward: model returns features, losses computed OUTSIDE autocast
                restored, skeleton_pred, stroke_feats, bg_feats = model(input_)

                # Reconstruction loss (OK in AMP)
                l_rec, rec_dict = criterion_rec(
                    restored, target,
                    stroke_mask=stroke_weight,
                    stroke_binary=stroke_binary,
                )

                # GAN loss
                if enable_gan:
                    fake_pred = net_d(restored)
                    l_g_gan = criterion_gan(fake_pred, True, is_disc=False)

            # ======== Disentanglement losses (FP32, OUTSIDE autocast) ========
            from models.SBD_LWTformer import compute_group_losses
            ortho_losses, ch_decorr_losses = compute_group_losses(stroke_feats, bg_feats)

            # Skeleton GT
            if skel_gt is None:
                with torch.no_grad():
                    # True polarity-aware skeleton target.  The previous weight-map
                    # threshold could mark much of the background as "skeleton".
                    skel_gt = batch_create_skeleton_masks(target, dilate_radius=1, polarity='auto')

            # Disentanglement loss (FP32)
            l_disent, dis_dict = criterion_disentangle(ortho_losses, ch_decorr_losses,
                                                        skeleton_pred, skel_gt)

            # Total generator loss
            l_g_total = l_rec + l_disent + l_g_gan
            if enable_gan:
                epoch_stats['gan'] += l_g_gan.detach().item()

            loss_scaler(l_g_total, optimizer_g, parameters=model.parameters())

            epoch_stats['g_loss'] += l_g_total.detach().item()
            epoch_stats['rec'] += l_rec.detach().item()
            epoch_stats['ortho'] += dis_dict['l_ortho']
            epoch_stats['ch_decorr'] += dis_dict['l_ch_decorr']
            epoch_stats['skel'] += dis_dict['l_skeleton']

            # ======== 2. Update Discriminator ========
            if enable_gan:
                for p in net_d.parameters():
                    p.requires_grad = True
                optimizer_d.zero_grad()

                with torch.amp.autocast(device_type='cuda'):
                    real_pred = net_d(target)
                    l_d_real = criterion_gan(real_pred, True, is_disc=True)
                    fake_pred = net_d(restored.detach())
                    l_d_fake = criterion_gan(fake_pred, False, is_disc=True)
                    l_d_total = (l_d_real + l_d_fake) / 2

                loss_scaler(l_d_total, optimizer_d, parameters=net_d.parameters())
                epoch_stats['d_loss'] += l_d_total.detach().item()

            # Progress bar
            postfix = {'G': f'{l_g_total.detach().item():.3f}', 'Rec': f'{l_rec.detach().item():.3f}'}
            if enable_gan:
                postfix['D'] = f'{l_d_total.detach().item():.3f}'
            train_tqdm.set_postfix(postfix)

        # ======== End of Epoch ========
        scheduler_g.step()
        if use_gan:
            scheduler_d.step()

        t = time.time() - epoch_start
        print(f"Epoch {epoch} | Time: {t:.1f}s | G: {epoch_stats['g_loss']:.2f} | "
              f"Rec: {epoch_stats['rec']:.2f} | Ortho: {epoch_stats['ortho']:.4f} | "
              f"ChDec: {epoch_stats['ch_decorr']:.4f} | "
              f"Skel: {epoch_stats['skel']:.4f} | GAN: {epoch_stats['gan']:.4f}")

        # TensorBoard
        tb_writer.add_scalar('Loss/G_total', epoch_stats['g_loss'], epoch)
        tb_writer.add_scalar('Loss/Rec', epoch_stats['rec'], epoch)
        tb_writer.add_scalar('Loss/Ortho', epoch_stats['ortho'], epoch)
        tb_writer.add_scalar('Loss/ChDecorr', epoch_stats['ch_decorr'], epoch)
        tb_writer.add_scalar('Loss/Skeleton', epoch_stats['skel'], epoch)
        tb_writer.add_scalar('Loss/GAN', epoch_stats['gan'], epoch)
        tb_writer.add_scalar('LR', scheduler_g.get_lr()[0], epoch)

        with open(logname, 'a') as f:
            f.write(f"Epoch {epoch} | Time: {t:.1f}s | G: {epoch_stats['g_loss']:.2f} | "
                    f"Rec: {epoch_stats['rec']:.2f} | Ortho: {epoch_stats['ortho']:.4f} | "
                    f"ChDec: {epoch_stats['ch_decorr']:.4f} | "
                    f"Skel: {epoch_stats['skel']:.4f} | GAN: {epoch_stats['gan']:.4f}\n")

        # ======== Validation & Best Model ========
        save_dict = {
            'epoch': epoch,
            'state_dict': model.state_dict(),
            'optimizer_g': optimizer_g.state_dict(),
        }
        if use_gan:
            save_dict['discriminator'] = net_d.state_dict()
            save_dict['optimizer_d'] = optimizer_d.state_dict()

        if epoch % val_interval == 0 or epoch == 1:
            val_psnr = validate(epoch)
            print(f"  Val PSNR: {val_psnr:.4f} dB | Best: {best_psnr:.4f} dB (epoch {best_epoch})")
            tb_writer.add_scalar('Val/PSNR', val_psnr, epoch)

            if val_psnr > best_psnr + min_delta:
                best_psnr = val_psnr
                best_epoch = epoch
                no_improve_count = 0
                torch.save(save_dict, os.path.join(model_dir, "model_best.pth"))
                print(f"  >>> New best model at epoch {epoch} (PSNR={best_psnr:.4f} dB)")
            else:
                no_improve_count += 1
                print(f"  No improvement: {no_improve_count}/{patience}")

            with open(logname, 'a') as f:
                f.write(f"  Val PSNR: {val_psnr:.4f} dB | Best: {best_psnr:.4f} (epoch {best_epoch}) | Patience: {no_improve_count}/{patience}\n")

            if no_improve_count >= patience:
                print(f"===> Early stopping at epoch {epoch}! Best PSNR={best_psnr:.4f} at epoch {best_epoch}")
                break

        # Save latest
        torch.save(save_dict, os.path.join(model_dir, "model_latest.pth"))

        if epoch % 100 == 0:
            torch.save(save_dict, os.path.join(model_dir, f"model_epoch_{epoch}.pth"))

    print("=== SBD-LWTformer Training Complete! ===")


if __name__ == '__main__':
    main()
