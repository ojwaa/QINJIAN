import os
import torch


class Options():
    """docstring for Options"""

    def __init__(self):
        pass

    def init(self, parser):
        # global settings
        parser.add_argument('--batch_size', type=int, default=4, help='batch size')
        parser.add_argument('--nepoch', type=int, default=500, help='training epochs')
        parser.add_argument('--train_workers', type=int, default=0, help='train_dataloader workers')
        parser.add_argument('--eval_workers', type=int, default=0, help='eval_dataloader workers')
        parser.add_argument('--optimizer', type=str, default='adamw', help='optimizer for training')
        parser.add_argument('--beta1', type=float, default=0.9, help='beta1 for adam & adamw')
        parser.add_argument('--beta2', type=float, default=0.999, help='beta2 for adam & adamw')
        parser.add_argument('--lr_initial', type=float, default=3e-4, help='initial learning rate')
        parser.add_argument('--lr_end', type=float, default=1e-6, help='CosineAnnealingLR end learning rate')
        parser.add_argument('--weight_decay', type=float, default=1e-2, help='weight decay')
        parser.add_argument('--gpu', type=str, default='0', help='GPUs')

        # args for saving
        parser.add_argument('--save_dir', type=str, default='logs', help='save dir')
        parser.add_argument('--dataset', type=str, default='QinJian',
                            help='dataset name, Oracle, WSC41K_mix_128')
        parser.add_argument('--task', type=str, default='Restoration',
                            help='task name,')
        parser.add_argument('--save_images', action='store_true', default=False, help='if save images')

        # args for Model
        parser.add_argument('--arch', type=str, default='LWTformer', help='archtechture, LWTformer, LWTformer-B, LWTformer-L')
        parser.add_argument('--dim', type=int, default=32, help='dim of emdeding features')
        parser.add_argument('--loss_type', type=str, default='CharFreqPerceptualLoss',
                            help='loss type for training, CharbonnierLoss, CharFreqLoss, PSNRLoss, FreqLoss, CharFreqPerceptualLoss, Stripformer_Loss, L1Loss, CompositeLoss,CharPerceptualLoss, CharFreqLoss')

        # args for training
        parser.add_argument('--train_ps', type=int, default=128, help='patch size of training sample')
        parser.add_argument('--val_ps', type=int, default=128, help='patch size of validation sample')
        parser.add_argument('--resume', action='store_true', default=False)
        parser.add_argument('--pretrain_weights', type=str,
                            default='./logs/QinJian/Restoration/LWTformer/models/model_latest.pth',
                            help='path of pretrained_weights')
        parser.add_argument('--train_dir', type=str, default='./data/data_new_128/train',
                            help='dir of train data')
        parser.add_argument('--val_dir', type=str, default='./data/data_new_128/val',
                            help='dir of test data')
        parser.add_argument('--warmup', action='store_true', default=True, help='warmup')
        parser.add_argument('--warmup_epochs', type=int, default=3, help='epochs for warmup')
        parser.add_argument('--debug_batches', type=int, default=0,
                            help='run only N training batches per epoch for quick smoke experiments; 0 means full epoch')
        parser.add_argument('--debug_val_batches', type=int, default=0,
                            help='run only N validation batches in quick experiments; 0 means full validation')
        parser.add_argument('--val_interval', type=int, default=5,
                            help='validate and check best model every N epochs')
        parser.add_argument('--early_stop_patience', type=int, default=10,
                            help='early stop after N consecutive validations without PSNR improvement')
        parser.add_argument('--min_delta', type=float, default=1e-4,
                            help='minimum PSNR improvement required to reset early-stop patience')
        parser.add_argument('--use_precomputed_masks', action='store_true', default=False,
                            help='load offline stroke masks from <train_dir>/masks to speed up StrokeAwareLoss/SBD training')
        parser.add_argument('--mask_dir', type=str, default='',
                            help='optional explicit mask directory; default is <train_dir>/masks')

        # ddp
        parser.add_argument("--local_rank", type=int, default=-1,
                            help='DDP parameter, do not modify')
        parser.add_argument("--distribute", action='store_true', help='whether using multi gpu train')
        parser.add_argument("--distribute_mode", type=str, default='DDP', help="using which mode to ")
        return parser
