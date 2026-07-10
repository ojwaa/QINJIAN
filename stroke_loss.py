"""
Stroke-Aware Loss for Ancient Chinese Character Restoration
------------------------------------------------------------
创新点：基于字形骨架的笔画感知约束

核心思路：
1. 从 ground truth 图像中提取字符骨架（形态学细化）
2. 将骨架膨胀得到笔画区域 soft mask
3. 在笔画区域施加更强的像素级 + 感知级约束
4. 结合边缘检测捕捉笔画轮廓的精细结构

This is a novel contribution for the LWTformer+ paper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion


def _to_gray_uint8(image_np):
    """Convert an RGB/grayscale image in [0, 1] or [0, 255] to uint8 gray."""
    img = image_np
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 1) if img.max() <= 1.5 else np.clip(img / 255.0, 0, 1)
        img = (img * 255).astype(np.uint8)
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return img


def estimate_stroke_mask(image_np, polarity='auto'):
    """
    Estimate a binary stroke mask for both black-on-white and white-on-black characters.

    Returns:
        mask: float32 array, 1 indicates character stroke, 0 indicates background.
    """
    gray = _to_gray_uint8(image_np)
    if gray.size == 0:
        return gray.astype(np.float32)

    # Otsu is more robust than a fixed threshold for aged/uneven backgrounds.
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    th, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    if polarity == 'auto':
        # Most ancient-character crops are dominated by background; border pixels
        # give a stable polarity cue.
        border = np.concatenate([
            gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]
        ])
        bg_is_bright = float(border.mean()) >= float(gray.mean())
        polarity = 'black' if bg_is_bright else 'white'

    if polarity == 'black':
        mask = (gray <= th).astype(np.uint8)
    elif polarity == 'white':
        mask = (gray > th).astype(np.uint8)
    else:
        raise ValueError(f"Unsupported polarity: {polarity}")

    # Remove isolated noise while keeping thin strokes.
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    return mask.astype(np.float32)


def extract_skeleton(image_np, polarity='auto'):
    """
    Extract character skeleton from a single grayscale image using morphological thinning.

    Args:
        image_np: numpy array of shape (H, W), values in [0, 1]

    Returns:
        skeleton: binary skeleton mask of shape (H, W)
    """
    # Binarize with polarity awareness.  The original fixed "bright = stroke"
    # assumption is wrong for black-character/white-background datasets.
    binary = (estimate_stroke_mask(image_np, polarity=polarity) > 0.5).astype(np.uint8) * 255

    # Zhang-Suen thinning algorithm
    skeleton = zhang_suen_thinning(binary)

    return skeleton.astype(np.float32)


def zhang_suen_thinning(img):
    """
    Zhang-Suen thinning algorithm for skeleton extraction.

    Args:
        img: binary image (uint8, 0 or 255)

    Returns:
        thinned: thinned binary image
    """
    # Ensure binary
    img = img.copy() // 255

    # Pad to avoid border issues
    img = np.pad(img, pad_width=1, mode='constant', constant_values=0)

    changing = True
    while changing:
        changing = False

        # Sub-iteration 1: remove south-east boundary points
        to_remove = []
        for i in range(1, img.shape[0] - 1):
            for j in range(1, img.shape[1] - 1):
                if img[i, j] != 1:
                    continue
                # 8-neighbors in order: P2...P9 (clockwise from top)
                p2 = img[i-1, j]
                p3 = img[i-1, j+1]
                p4 = img[i, j+1]
                p5 = img[i+1, j+1]
                p6 = img[i+1, j]
                p7 = img[i+1, j-1]
                p8 = img[i, j-1]
                p9 = img[i-1, j-1]

                neighbors = [p2, p3, p4, p5, p6, p7, p8, p9]
                n_nonzero = sum(neighbors)

                # Count 0->1 transitions
                transitions = 0
                for k in range(8):
                    if neighbors[k] == 0 and neighbors[(k+1)%8] == 1:
                        transitions += 1

                # Conditions for removal
                if (2 <= n_nonzero <= 6 and
                    transitions == 1 and
                    p2 * p4 * p6 == 0 and
                    p4 * p6 * p8 == 0):
                    to_remove.append((i, j))

        for i, j in to_remove:
            img[i, j] = 0
        if to_remove:
            changing = True

        # Sub-iteration 2: remove north-west boundary points
        to_remove = []
        for i in range(1, img.shape[0] - 1):
            for j in range(1, img.shape[1] - 1):
                if img[i, j] != 1:
                    continue
                p2 = img[i-1, j]
                p3 = img[i-1, j+1]
                p4 = img[i, j+1]
                p5 = img[i+1, j+1]
                p6 = img[i+1, j]
                p7 = img[i+1, j-1]
                p8 = img[i, j-1]
                p9 = img[i-1, j-1]

                neighbors = [p2, p3, p4, p5, p6, p7, p8, p9]
                n_nonzero = sum(neighbors)

                transitions = 0
                for k in range(8):
                    if neighbors[k] == 0 and neighbors[(k+1)%8] == 1:
                        transitions += 1

                if (2 <= n_nonzero <= 6 and
                    transitions == 1 and
                    p2 * p4 * p8 == 0 and
                    p2 * p6 * p8 == 0):
                    to_remove.append((i, j))

        for i, j in to_remove:
            img[i, j] = 0
        if to_remove:
            changing = True

    # Remove padding
    return img[1:-1, 1:-1] * 255


def create_stroke_weight_map(gt_image_np, skeleton_dilate_radius=3, edge_weight=0.3,
                             polarity='auto', stroke_boost=2.0):
    """
    Create a stroke-aware weight map from ground truth image.

    Combines:
    1. Skeleton mask (dilated) - focuses on stroke centerlines
    2. Edge map (Canny) - focuses on stroke boundaries

    Args:
        gt_image_np: numpy array of shape (H, W, C) or (H, W), values in [0, 1]
        skeleton_dilate_radius: radius for dilating skeleton
        edge_weight: weight for edge contribution

    Returns:
        weight_map: numpy array of shape (H, W), higher values on stroke regions
    """
    gray = _to_gray_uint8(gt_image_np)
    stroke_mask = estimate_stroke_mask(gt_image_np, polarity=polarity)

    # 1. Edge detection for stroke boundaries
    edges = cv2.Canny(gray, 50, 150).astype(np.float32) / 255.0

    # 2. Skeleton extraction
    skeleton_bin = zhang_suen_thinning((stroke_mask * 255).astype(np.uint8))
    skeleton = skeleton_bin.astype(np.float32) / 255.0

    # 3. Dilate skeleton to cover stroke region
    kernel_size = skeleton_dilate_radius * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    skeleton_dilated = cv2.dilate(skeleton, kernel, iterations=1)

    # 4. Distance transform around the real stroke region.
    # Previous logic computed distance inside the dilated skeleton and made
    # background weights high (dist=0 -> exp(0)=1).  Here weight is highest on
    # strokes and decays with distance from strokes.
    dist = cv2.distanceTransform(
        ((1.0 - np.clip(stroke_mask, 0, 1)) * 255).astype(np.uint8),
        cv2.DIST_L2,
        cv2.DIST_MASK_PRECISE
    )
    sigma = max(float(skeleton_dilate_radius), 1.0) * 1.5
    dist_weight = np.exp(-(dist ** 2) / (2.0 * sigma ** 2))
    dist_weight = np.maximum(dist_weight, skeleton_dilated)

    # 5. Minimum 1 everywhere for stable scale; larger weights near strokes/edges.
    weight_map = 1.0 + stroke_boost * dist_weight + edge_weight * edges

    return weight_map.astype(np.float32)


def batch_create_stroke_weight_maps(gt_tensor, dilate_radius=3, polarity='auto'):
    """
    Create stroke weight maps for a batch of ground truth images.

    Args:
        gt_tensor: torch.Tensor of shape (B, C, H, W), values in [0, 1]
        dilate_radius: skeleton dilation radius

    Returns:
        weight_maps: torch.Tensor of shape (B, 1, H, W)
    """
    B = gt_tensor.shape[0]
    weight_maps = []

    for b in range(B):
        # Convert to numpy (H, W, C)
        img_np = gt_tensor[b].permute(1, 2, 0).cpu().numpy()
        wm = create_stroke_weight_map(img_np, skeleton_dilate_radius=dilate_radius,
                                      polarity=polarity)
        weight_maps.append(torch.from_numpy(wm).unsqueeze(0))  # (1, H, W)

    weight_maps = torch.stack(weight_maps, dim=0).to(gt_tensor.device)  # (B, 1, H, W)
    return weight_maps


def batch_create_stroke_binary_masks(gt_tensor, dilate_radius=0, polarity='auto'):
    """Create binary stroke masks from GT.  1 means character stroke."""
    masks = []
    for b in range(gt_tensor.shape[0]):
        img_np = gt_tensor[b].permute(1, 2, 0).detach().cpu().numpy()
        mask = estimate_stroke_mask(img_np, polarity=polarity)
        if dilate_radius and dilate_radius > 0:
            k = dilate_radius * 2 + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            mask = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1).astype(np.float32)
        masks.append(torch.from_numpy(mask).unsqueeze(0))
    return torch.stack(masks, dim=0).to(gt_tensor.device).float()


def batch_create_skeleton_masks(gt_tensor, dilate_radius=1, polarity='auto'):
    """Create thin/dilated skeleton masks for multi-scale skeleton supervision."""
    masks = []
    for b in range(gt_tensor.shape[0]):
        img_np = gt_tensor[b].permute(1, 2, 0).detach().cpu().numpy()
        stroke = estimate_stroke_mask(img_np, polarity=polarity)
        skel = zhang_suen_thinning((stroke * 255).astype(np.uint8)).astype(np.float32) / 255.0
        if dilate_radius and dilate_radius > 0:
            k = dilate_radius * 2 + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            skel = cv2.dilate(skel.astype(np.uint8), kernel, iterations=1).astype(np.float32)
        masks.append(torch.from_numpy(skel).unsqueeze(0))
    return torch.stack(masks, dim=0).to(gt_tensor.device).float()


class StrokeAwareLoss(nn.Module):
    """
    Stroke-Aware Loss for Ancient Character Restoration.

    创新点：对笔画骨架及边缘区域施加更高的损失权重，
    引导模型更关注古文字的结构细节。

    Loss = mean(weight_map * (alpha * L1 + beta * FFT_loss))

    Args:
        alpha: weight for L1 (Charbonnier) loss
        beta: weight for frequency domain loss
        stroke_weight: weight for stroke-aware component
        dilate_radius: skeleton dilation radius
        use_perceptual: whether to also include perceptual loss
    """

    def __init__(self, alpha=1.0, beta=0.01, stroke_weight=1.0,
                 dilate_radius=3, use_perceptual=True, polarity='auto',
                 bw_weight=0.2, chroma_weight=0.05, bg_hf_weight=0.02):
        super(StrokeAwareLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.stroke_weight = stroke_weight
        self.dilate_radius = dilate_radius
        self.use_perceptual = use_perceptual
        self.polarity = polarity
        self.bw_weight = bw_weight
        self.chroma_weight = chroma_weight
        self.bg_hf_weight = bg_hf_weight

        # Base losses
        self.l1_loss = nn.L1Loss()

        # Perceptual loss (VGG-based)
        if use_perceptual:
            from basicsr.losses.basic_loss import PerceptualLoss
            self.perceptual_loss = PerceptualLoss(
                layer_weights={'conv5_4': 1.0},
                perceptual_weight=1.0
            )

        # Edge-aware component
        self.edge_weight = 0.3

    def _compute_stroke_mask(self, gt):
        """Compute stroke weight map for a batch."""
        return batch_create_stroke_weight_maps(gt, self.dilate_radius, self.polarity)

    @staticmethod
    def _rgb_to_y(x):
        return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]

    @staticmethod
    def _masked_mean(x, mask, eps=1e-6):
        return (x * mask).sum() / (mask.sum() * x.shape[1] + eps)

    def forward(self, pred, gt, stroke_mask=None, stroke_binary=None):
        """
        Args:
            pred: predicted image (B, C, H, W)
            gt: ground truth image (B, C, H, W)

        Returns:
            total_loss: combined stroke-aware loss
            loss_dict: dict of individual loss components
        """
        # Compute stroke masks from GT, unless precomputed masks are supplied by
        # the dataloader.  Precomputing avoids expensive OpenCV/thinning work in
        # every training iteration.
        with torch.no_grad():
            if stroke_mask is None:
                stroke_mask = self._compute_stroke_mask(gt)  # (B, 1, H, W)
            else:
                stroke_mask = stroke_mask.to(device=gt.device, dtype=gt.dtype)

            if stroke_binary is None:
                stroke_binary = batch_create_stroke_binary_masks(
                    gt, dilate_radius=1, polarity=self.polarity)
            else:
                stroke_binary = stroke_binary.to(device=gt.device, dtype=gt.dtype).clamp(0, 1)

            bg_binary = 1.0 - stroke_binary

        # 1. Stroke-weighted Charbonnier (L1) loss
        diff = pred - gt
        charbonnier = torch.sqrt(diff ** 2 + 1e-6)  # (B, C, H, W)

        # Apply stroke mask: higher weight on strokes
        weighted_charbonnier = charbonnier * stroke_mask  # (B, C, H, W)
        l_pix_stroke = weighted_charbonnier.mean() / (stroke_mask.mean() + 1e-6)
        l_pix_uniform = charbonnier.mean()
        l_pix = l_pix_stroke * self.stroke_weight + l_pix_uniform * 0.5

        # 2. Frequency domain loss (FFT) - stroke-weighted
        pred_fft = torch.fft.rfft2(pred)
        gt_fft = torch.fft.rfft2(gt)
        fft_diff = torch.abs(pred_fft - gt_fft)
        l_fft = fft_diff.mean()

        # 3. Edge-aware component
        # Downsample stroke_mask to match spatial dims for edge computation
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                                dtype=torch.float32, device=pred.device).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                                dtype=torch.float32, device=pred.device).view(1, 1, 3, 3)

        # Compute edge maps
        pred_gray = self._rgb_to_y(pred)
        gt_gray = self._rgb_to_y(gt)

        pred_edge_x = F.conv2d(F.pad(pred_gray, (1, 1, 1, 1), mode='reflect'), sobel_x)
        pred_edge_y = F.conv2d(F.pad(pred_gray, (1, 1, 1, 1), mode='reflect'), sobel_y)
        gt_edge_x = F.conv2d(F.pad(gt_gray, (1, 1, 1, 1), mode='reflect'), sobel_x)
        gt_edge_y = F.conv2d(F.pad(gt_gray, (1, 1, 1, 1), mode='reflect'), sobel_y)

        pred_edge = torch.sqrt(pred_edge_x ** 2 + pred_edge_y ** 2 + 1e-6)
        gt_edge = torch.sqrt(gt_edge_x ** 2 + gt_edge_y ** 2 + 1e-6)

        l_edge = F.l1_loss(pred_edge, gt_edge)

        # 4. Binary/tonal anchor: prevents black strokes from becoming gray and
        # keeps clean backgrounds close to their GT tone.  It is polarity-agnostic:
        # the desired stroke/background tones are estimated from GT masks.
        with torch.no_grad():
            stroke_den = stroke_binary.sum(dim=[2, 3], keepdim=True).clamp_min(1.0)
            bg_den = bg_binary.sum(dim=[2, 3], keepdim=True).clamp_min(1.0)
            stroke_tone = (gt_gray * stroke_binary).sum(dim=[2, 3], keepdim=True) / stroke_den
            bg_tone = (gt_gray * bg_binary).sum(dim=[2, 3], keepdim=True) / bg_den
        l_bw_stroke = self._masked_mean(torch.abs(pred_gray - stroke_tone), stroke_binary)
        l_bw_bg = self._masked_mean(torch.abs(pred_gray - bg_tone), bg_binary)
        l_bw = l_bw_stroke + l_bw_bg

        # 5. Monochrome consistency: suppress RGB color noise for grayscale glyphs.
        l_chroma = (
            torch.abs(pred[:, 0:1] - pred[:, 1:2]).mean() +
            torch.abs(pred[:, 1:2] - pred[:, 2:3]).mean() +
            torch.abs(pred[:, 0:1] - pred[:, 2:3]).mean()
        )

        # 6. Background high-frequency suppression: reduce wave/ringing artifacts
        # in non-stroke regions using a Laplacian high-pass proxy.
        lap = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]],
                           dtype=torch.float32, device=pred.device).view(1, 1, 3, 3)
        pred_lap = F.conv2d(F.pad(pred_gray, (1, 1, 1, 1), mode='reflect'), lap)
        l_bg_hf = self._masked_mean(torch.abs(pred_lap), bg_binary)

        # 7. Perceptual loss (optional)
        total_loss = self.alpha * l_pix + self.beta * l_fft + self.edge_weight * l_edge
        total_loss = total_loss + self.bw_weight * l_bw + self.chroma_weight * l_chroma + self.bg_hf_weight * l_bg_hf

        loss_dict = {
            'l_pix': l_pix.detach().item(),
            'l_pix_stroke': l_pix_stroke.detach().item(),
            'l_fft': l_fft.detach().item(),
            'l_edge': l_edge.detach().item(),
            'l_bw': l_bw.detach().item(),
            'l_chroma': l_chroma.detach().item(),
            'l_bg_hf': l_bg_hf.detach().item(),
        }

        if self.use_perceptual:
            l_percep, _ = self.perceptual_loss(pred, gt)
            if l_percep is not None:
                total_loss = total_loss + 0.05 * l_percep
                loss_dict['l_percep'] = l_percep.detach().item()

        loss_dict['total'] = total_loss.detach().item()

        return total_loss, loss_dict


# For ablation study: standard loss without stroke awareness
class BaselineLoss(nn.Module):
    """Baseline loss without stroke awareness, for ablation comparison."""

    def __init__(self):
        super(BaselineLoss, self).__init__()
        self.l1 = nn.L1Loss()
        from basicsr.losses.basic_loss import PerceptualLoss
        self.perceptual = PerceptualLoss(
            layer_weights={'conv5_4': 1.0},
            perceptual_weight=1.0
        )

    def forward(self, pred, gt):
        l_pix = self.l1(pred, gt)

        diff = torch.fft.rfft2(pred) - torch.fft.rfft2(gt)
        l_fft = torch.mean(torch.abs(diff))

        l_percep, _ = self.perceptual(pred, gt)

        total = l_pix + 0.01 * l_fft + 0.05 * l_percep

        return total, {
            'l_pix': l_pix.item(),
            'l_fft': l_fft.item(),
            'l_percep': l_percep.item() if l_percep is not None else 0,
            'total': total.item()
        }


if __name__ == '__main__':
    # Quick test
    print("Testing StrokeAwareLoss...")

    # Create a simple test image with a line (simulating a stroke)
    test_img = np.zeros((128, 128, 3), dtype=np.float32)
    cv2.line(test_img, (30, 64), (98, 64), (1.0, 1.0, 1.0), thickness=4)
    cv2.line(test_img, (64, 30), (64, 98), (1.0, 1.0, 1.0), thickness=4)

    wm = create_stroke_weight_map(test_img, skeleton_dilate_radius=3)
    print(f"Weight map shape: {wm.shape}, range: [{wm.min():.3f}, {wm.max():.3f}]")

    # Test batch version
    gt_tensor = torch.from_numpy(test_img).permute(2, 0, 1).unsqueeze(0)  # (1, 3, 128, 128)
    wm_batch = batch_create_stroke_weight_maps(gt_tensor)
    print(f"Batch weight map shape: {wm_batch.shape}")

    # Test loss
    loss_fn = StrokeAwareLoss(use_perceptual=False)
    pred = gt_tensor + 0.1 * torch.randn_like(gt_tensor)
    total, d = loss_fn(pred, gt_tensor)
    print(f"Loss: {d}")
    print("StrokeAwareLoss test passed!")
