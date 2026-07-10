"""
LWTformer+ : GAN + Stroke-Aware Training Script
================================================
创新点：
1. 对抗训练 (Adversarial Training): 使用 UNetDiscriminatorSN + Hinge GAN Loss
2. 笔画感知损失 (Stroke-Aware Loss): 基于字形骨架的加权约束机制

This is the enhanced training script for the paper's proposed improvements.
"""

import os
import sys

from torch.utils import tensorboard

# Add directories to path
dir_name = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(dir_name, '../dataset/'))
sys.path.append(os.path.join(dir_name, '..'))

import argparse
from options import train_LWTformer_options
import utils
from dataset.dataset_denoise import *


def main():
    ######### Parser ###########
    opt = train_LWTformer_options.Options().init(argparse.ArgumentParser(description='LWTformer+ GAN training')).parse_args()
    print(opt)

    ######### Set GPUs ###########
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = opt.gpu
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.backends.cudnn.benchmark = True

    import torch.optim as optim
    from torch.utils.data import DataLoader
    import random
    import time
    import numpy as np
    import datetime

    from tqdm import tqdm
    from warmup_scheduler import GradualWarmupScheduler
    from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR
    from timm.utils import NativeScaler

    # Import GAN and Stroke-Aware components
    from basicsr.archs.discriminator_arch import UNetDiscriminatorSN
    from basicsr.losses.gan_loss import GANLoss, r1_penalty
    from stroke_loss import StrokeAwareLoss

    ######### Logs Directory ###########
    log_dir = os.path.join(opt.save_dir, opt.dataset, opt.task, 'LWTformer_plus')
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    logname = os.path.join(log_dir, datetime.datetime.now().isoformat().replace(':', '-') + '.txt')
    print("Current time: ", datetime.datetime.now().isoformat())
    result_dir = os.path.join(log_dir, 'results')
    model_dir = os.path.join(log_dir, 'models')
    tb_log_dir = os.path.join(log_dir, 'tb_log')
    utils.mkdir(result_dir)
    utils.mkdir(model_dir)
    utils.mkdir(tb_log_dir)
    tb_writer = tensorboard.SummaryWriter(log_dir=tb_log_dir)

    with open(logname, 'a') as f:
        f.write("=== LWTformer+ GAN + Stroke-Aware Training ===\n")
        f.write(str(opt) + '\n')

    # ######### Set Seeds ###########
    random.seed(1234)
    np.random.seed(1234)
    torch.manual_seed(1234)
    torch.cuda.manual_seed_all(1234)

    ######### Generator (LWTformer) ###########
    print("===> Building Generator (LWTformer)...")
    net_g = utils.get_arch(opt)
    net_g = torch.nn.DataParallel(net_g)
    net_g.cuda()

    ######### Discriminator (UNetDiscriminatorSN) ###########
    print("===> Building Discriminator (UNetDiscriminatorSN)...")
    net_d = UNetDiscriminatorSN(num_in_ch=3, num_feat=64, skip_connection=True)
    net_d.cuda()

    # Log architectures
    with open(logname, 'a') as f:
        f.write("Generator:\n" + str(net_g) + '\n')
        f.write("Discriminator:\n" + str(net_d) + '\n')

    ######### Optimizers ###########
    start_epoch = 1

    # Generator optimizer
    if opt.optimizer.lower() == 'adamw':
        optimizer_g = optim.AdamW(net_g.parameters(), lr=opt.lr_initial,
                                   betas=(opt.beta1, opt.beta2), eps=1e-8,
                                   weight_decay=opt.weight_decay)
    else:
        optimizer_g = optim.Adam(net_g.parameters(), lr=opt.lr_initial,
                                  betas=(opt.beta1, opt.beta2), eps=1e-8,
                                  weight_decay=opt.weight_decay)

    # Discriminator optimizer (slightly different settings)
    optimizer_d = optim.AdamW(net_d.parameters(), lr=opt.lr_initial * 2,
                               betas=(0.9, 0.99), eps=1e-8,
                               weight_decay=0.0)

    print(f"Generator optimizer: {opt.optimizer}, lr: {opt.lr_initial}")
    print(f"Discriminator optimizer: AdamW, lr: {opt.lr_initial * 2}")

    # Log
    with open(logname, 'a') as f:
        f.write(f"Generator optimizer: {opt.optimizer}, lr: {opt.lr_initial}\n")
        f.write(f"Discriminator optimizer: AdamW, lr: {opt.lr_initial * 2}\n")

    ######### Schedulers (must be created before resume) ###########
    if opt.warmup:
        print("Using warmup and cosine strategy!")
        warmup_epochs = opt.warmup_epochs
        scheduler_cosine_g = CosineAnnealingLR(optimizer_g, opt.nepoch - warmup_epochs,
                                                eta_min=opt.lr_end)
        scheduler_g = GradualWarmupScheduler(optimizer_g, multiplier=1, total_epoch=warmup_epochs,
                                             after_scheduler=scheduler_cosine_g)
        scheduler_cosine_d = CosineAnnealingLR(optimizer_d, opt.nepoch - warmup_epochs,
                                                eta_min=opt.lr_end * 2)
        scheduler_d = GradualWarmupScheduler(optimizer_d, multiplier=1, total_epoch=warmup_epochs,
                                             after_scheduler=scheduler_cosine_d)
        scheduler_g.step()
        scheduler_d.step()
    else:
        scheduler_g = StepLR(optimizer_g, step_size=50, gamma=0.5)
        scheduler_d = StepLR(optimizer_d, step_size=50, gamma=0.5)

    ######### Load Pretrained Generator ###########
    if opt.pretrain_weights and not opt.resume:
        print("Loading pretrained generator from " + opt.pretrain_weights)
        checkpoint = torch.load(opt.pretrain_weights)
        net_g.load_state_dict(checkpoint['state_dict'], strict=True)
        print("Pretrained generator loaded successfully!")

    ######### Resume Training ###########
    if opt.resume:
        path_chk_rest = opt.pretrain_weights
        print("Resuming from " + path_chk_rest)
        checkpoint = torch.load(path_chk_rest)

        # Load generator weights (strict=False because old checkpoint may not have GAN components)
        net_g.load_state_dict(checkpoint['state_dict'], strict=False)
        start_epoch = checkpoint.get('epoch', 0) + 1

        # Try to load discriminator and optimizers if available
        if 'discriminator' in checkpoint:
            net_d.load_state_dict(checkpoint['discriminator'])
            print("Loaded discriminator weights")
        if 'optimizer_g' in checkpoint:
            optimizer_g.load_state_dict(checkpoint['optimizer_g'])
            print("Loaded generator optimizer state")
        if 'optimizer_d' in checkpoint:
            optimizer_d.load_state_dict(checkpoint['optimizer_d'])
            print("Loaded discriminator optimizer state")

        # Restore LR schedule
        for i in range(1, start_epoch):
            scheduler_g.step()
            scheduler_d.step()
        new_lr = scheduler_g.get_lr()[0]
        print('------------------------------------------------------------------------------')
        print("==> Resuming Training with learning rate:", new_lr)
        print('------------------------------------------------------------------------------')

    ######### Loss Functions ###########
    # Generator losses
    print("===> Initializing StrokeAwareLoss...")
    criterion_stroke = StrokeAwareLoss(
        alpha=1.0, beta=0.01, stroke_weight=1.0,
        dilate_radius=3, use_perceptual=True
    ).cuda()

    # GAN loss (hinge, more stable)
    criterion_gan = GANLoss(gan_type='hinge', real_label_val=1.0, fake_label_val=0.0, loss_weight=0.1)

    # R1 regularization weight for discriminator
    r1_weight = 10.0

    print("Losses: StrokeAwareLoss (alpha=1.0, beta=0.01) + Hinge GAN (weight=0.1)")

    with open(logname, 'a') as f:
        f.write("Losses: StrokeAwareLoss + Hinge GAN (weight=0.1) + R1 reg (weight=10.0)\n")

    ######### DataLoader ###########
    print('===> Loading datasets')
    img_options_train = {'patch_size': opt.train_ps}
    train_dataset = get_training_data(opt.train_dir, img_options_train)
    train_loader = DataLoader(dataset=train_dataset, batch_size=opt.batch_size, shuffle=True,
                              num_workers=opt.train_workers, pin_memory=False, drop_last=False)
    val_dataset = get_validation_data(opt.val_dir)
    val_loader = DataLoader(dataset=val_dataset, batch_size=1, shuffle=False,
                            num_workers=opt.eval_workers, pin_memory=False, drop_last=False)

    len_trainset = train_dataset.__len__()
    len_valset = val_dataset.__len__()
    print("Size of training set: ", len_trainset, ", size of validation set: ", len_valset)

    ######### Training Config ###########
    # Start GAN training after some warmup iterations (pixel-only first)
    gan_warmup_epochs = 5
    print(f"GAN warmup epochs: {gan_warmup_epochs} (pixel loss only, then enable GAN)")

    with open(logname, 'a') as f:
        f.write(f"GAN warmup epochs: {gan_warmup_epochs}\n")

    ######### Training Loop ###########
    print('===> Start Epoch {} End Epoch {}'.format(start_epoch, opt.nepoch))
    print('===> LWTformer+ GAN + Stroke-Aware Training')

    loss_scaler = NativeScaler()
    torch.cuda.empty_cache()

    for epoch in range(start_epoch, opt.nepoch + 1):
        epoch_start_time = time.time()
        epoch_loss_g = 0
        epoch_loss_d = 0
        epoch_loss_stroke = 0
        epoch_loss_gan = 0

        # Enable GAN after warmup
        use_gan = (epoch > gan_warmup_epochs)

        train_loader_tqdm = tqdm(train_loader, desc=f'Epoch {epoch}/{opt.nepoch}')
        for i, data in enumerate(train_loader_tqdm, 0):
            target = data[0].cuda()
            input_ = data[1].cuda()

            if epoch > 5:
                target, input_ = utils.MixUp_AUG().aug(target, input_)

            # ============================================
            # 1. Update Generator
            # ============================================
            for p in net_d.parameters():
                p.requires_grad = False

            optimizer_g.zero_grad()

            with torch.amp.autocast(device_type='cuda'):
                restored = net_g(input_)

                # Stroke-aware loss (primary)
                l_stroke, loss_dict = criterion_stroke(restored, target)
                l_g_total = l_stroke

                # GAN loss
                if use_gan:
                    fake_pred = net_d(restored)
                    l_g_gan = criterion_gan(fake_pred, True, is_disc=False)
                    l_g_total = l_g_total + l_g_gan
                    epoch_loss_gan += l_g_gan.item()

            loss_scaler(l_g_total, optimizer_g, parameters=net_g.parameters())

            epoch_loss_g += l_g_total.item()
            epoch_loss_stroke += l_stroke.item()

            # ============================================
            # 2. Update Discriminator
            # ============================================
            if use_gan:
                for p in net_d.parameters():
                    p.requires_grad = True

                optimizer_d.zero_grad()

                with torch.amp.autocast(device_type='cuda'):
                    # Real
                    real_pred = net_d(target)
                    l_d_real = criterion_gan(real_pred, True, is_disc=True)

                    # R1 regularization
                    if r1_weight > 0:
                        r1_loss = r1_penalty(real_pred, target)
                        l_d_real = l_d_real + r1_weight * r1_loss

                    # Fake
                    fake_pred = net_d(restored.detach())
                    l_d_fake = criterion_gan(fake_pred, False, is_disc=True)

                    l_d_total = (l_d_real + l_d_fake) / 2

                loss_scaler(l_d_total, optimizer_d, parameters=net_d.parameters())
                epoch_loss_d += l_d_total.item()
            else:
                epoch_loss_d = 0

            # Update progress bar
            if use_gan:
                train_loader_tqdm.set_postfix({
                    'G': f'{l_g_total.item():.3f}',
                    'D': f'{l_d_total.item():.3f}',
                    'Stroke': f'{l_stroke.item():.3f}'
                })
            else:
                train_loader_tqdm.set_postfix({
                    'G': f'{l_g_total.item():.3f}',
                    'Stroke': f'{l_stroke.item():.3f}'
                })

        # ============================================
        # End of Epoch
        # ============================================
        scheduler_g.step()
        scheduler_d.step()

        curr_lr_g = scheduler_g.get_lr()[0]
        curr_lr_d = scheduler_d.get_lr()[0]

        print("------------------------------------------------------------------")
        print("Epoch: {}\tTime: {:.4f}\tG_Loss: {:.4f}\tD_Loss: {:.4f}\tStroke: {:.4f}\tGAN: {:.4f}".format(
            epoch, time.time() - epoch_start_time, epoch_loss_g, epoch_loss_d,
            epoch_loss_stroke, epoch_loss_gan))
        print("LR_G: {:.7f}\tLR_D: {:.7f}\tGAN: {}".format(curr_lr_g, curr_lr_d, "ON" if use_gan else "OFF (warmup)"))
        print("------------------------------------------------------------------")

        # TensorBoard
        tb_writer.add_scalar('Loss/G_total', epoch_loss_g, epoch)
        tb_writer.add_scalar('Loss/D_total', epoch_loss_d, epoch)
        tb_writer.add_scalar('Loss/Stroke', epoch_loss_stroke, epoch)
        tb_writer.add_scalar('Loss/GAN', epoch_loss_gan, epoch)
        tb_writer.add_scalar('LR/G', curr_lr_g, epoch)
        tb_writer.add_scalar('LR/D', curr_lr_d, epoch)

        with open(logname, 'a') as f:
            f.write("Epoch: {}\tTime: {:.4f}\tG_Loss: {:.4f}\tD_Loss: {:.4f}\tStroke: {:.4f}\tGAN: {:.4f}\tLR_G: {:.7f}\tLR_D: {:.7f}\n".format(
                epoch, time.time() - epoch_start_time, epoch_loss_g, epoch_loss_d,
                epoch_loss_stroke, epoch_loss_gan, curr_lr_g, curr_lr_d))

        # Save checkpoint
        torch.save({
            'epoch': epoch,
            'state_dict': net_g.state_dict(),
            'discriminator': net_d.state_dict(),
            'optimizer_g': optimizer_g.state_dict(),
            'optimizer_d': optimizer_d.state_dict(),
        }, os.path.join(model_dir, "model_latest.pth"))

        # Save periodic checkpoint
        if epoch % 100 == 0:
            torch.save({
                'epoch': epoch,
                'state_dict': net_g.state_dict(),
                'discriminator': net_d.state_dict(),
                'optimizer_g': optimizer_g.state_dict(),
                'optimizer_d': optimizer_d.state_dict(),
            }, os.path.join(model_dir, f"model_epoch_{epoch}.pth"))

    print("Current time: ", datetime.datetime.now().isoformat())
    print("=== LWTformer+ Training Complete! ===")


if __name__ == '__main__':
    main()
