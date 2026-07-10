"""
SBD-LWTformer vs LWTformer 对比测试
"""
import os, sys, argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

dir_name = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(dir_name, 'dataset'))
sys.path.append(dir_name)

from dataset.dataset_denoise import get_validation_data
import utils
from utils.metrics import calculate_batch_psnr_ssim_color

parser = argparse.ArgumentParser()
parser.add_argument('--gpu', default='0')
parser.add_argument('--val_dir', default='./data/data_new_128/val')
parser.add_argument('--sbd_weights', default='./logs/QinJian/Restoration/SBD_LWTformer_PA/models/model_latest.pth')
parser.add_argument('--baseline_weights', default='./logs/QinJian/Restoration/LWTformer/models/model_latest.pth')
parser.add_argument('--dim', type=int, default=32)
parser.add_argument('--batch_size', type=int, default=1)
args = parser.parse_args()

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

val_dataset = get_validation_data(args.val_dir)
val_loader = DataLoader(dataset=val_dataset, batch_size=args.batch_size, shuffle=False,
                         num_workers=0, drop_last=False)
print(f"Val samples: {val_dataset.__len__()}")

results = {}

for name, weights, model_type in [
    ("SBD-LWTformer", args.sbd_weights, "sbd"),
    ("LWTformer", args.baseline_weights, "baseline"),
]:
    print(f"\n{'='*50}")
    print(f"Testing {name}")
    print(f"{'='*50}")

    # Build model
    if model_type == "sbd":
        from models.SBD_LWTformer import SBDLWTformer
        model = SBDLWTformer(dim=args.dim, LayerNorm_type='BiasFree',
                              ffn_expansion_factor=2.66, bias=False)
    else:
        from models.LWTformer import LWTformer
        model = LWTformer(dim=args.dim, LayerNorm_type='BiasFree',
                          ffn_expansion_factor=2.66, bias=False)

    # Load weights
    ckpt = torch.load(weights, map_location='cpu')
    state = ckpt['state_dict'] if 'state_dict' in ckpt else ckpt
    state = {k.replace('module.', ''): v for k, v in state.items()}
    model.load_state_dict(state, strict=False)
    model.cuda()
    model.eval()
    print(f"Loaded epoch {ckpt.get('epoch', '?')}")

    # Inference
    fake_dir = f'results/fake_{name}'
    os.makedirs(fake_dir, exist_ok=True)

    with torch.no_grad():
        for data_val in tqdm(val_loader, desc=f'{name} inference'):
            target = data_val[0].cuda()
            input_ = data_val[1].cuda()
            filenames = data_val[2]

            with torch.amp.autocast(device_type='cuda'):
                if model_type == "sbd":
                    output, _, _, _ = model(input_)
                else:
                    output = model(input_)

            output = torch.clamp(output, 0, 1)

            for j in range(output.shape[0]):
                utils.save_img(os.path.join(fake_dir, filenames[j]),
                               output[j].unsqueeze(0))

    # Metrics
    psnr, ssim = calculate_batch_psnr_ssim_color(
        os.path.join(args.val_dir, 'target'), fake_dir, target_size=(128, 128))
    results[name] = {'PSNR': psnr, 'SSIM': ssim}
    print(f"  PSNR: {psnr:.4f} dB   SSIM: {ssim:.4f}")

print(f"\n{'='*50}")
print("Summary")
print(f"{'='*50}")
for name, m in results.items():
    print(f"  {name:20s}:  PSNR={m['PSNR']:.4f}  SSIM={m['SSIM']:.4f}")
if 'SBD-LWTformer' in results and 'LWTformer' in results:
    d_psnr = results['SBD-LWTformer']['PSNR'] - results['LWTformer']['PSNR']
    d_ssim = results['SBD-LWTformer']['SSIM'] - results['LWTformer']['SSIM']
    print(f"  Δ:  PSNR={'+' if d_psnr > 0 else ''}{d_psnr:.2f}  SSIM={'+' if d_ssim > 0 else ''}{d_ssim:.4f}")
