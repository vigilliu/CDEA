import os
import argparse
import torch
import pdb
from data.pro_seg_data_pre_process import MRIUSDataset
from data.dataset_2d_from_3d import TimeFrame2DDataset,TestTimeFrame2DDataset,TimeClipsDataset,TestPolarTimeFrame2DDataset
from network.hmt_unet import HMTUNet
from network.segformer import SegFormer
from network.mambamixer import MambaVision
from torch.utils.data import DataLoader
from test_utils import test
import numpy as np
import torch.nn.functional as F
from skimage.measure import label
from PIL import Image
import nibabel as nib
from collections import defaultdict
from medpy import metric

# ============ 指标计算函数 ============
def calculate_metric_percase(pred, gt):
    dice = metric.binary.dc(pred, gt)
    jc = metric.binary.jc(pred, gt)
    hd = metric.binary.hd95(pred, gt)
    asd = metric.binary.asd(pred, gt)
    return dice, jc, hd, asd

# ============ 连通域处理函数 ============
def getLargestNCC(segmentation, N=1):
    labels = label(segmentation)
    if labels.max() != 0:
        counts = np.bincount(labels.flat)[1:]
        largest_labels = np.argsort(counts)[-N:] + 1
        largestCC = np.isin(labels, largest_labels)
    else:
        largestCC = segmentation
    return largestCC.astype(segmentation.dtype)

# ============ 模型加载 ============
model = MambaVision(
    dim=96, in_dim=64, depths=[2, 2, 2, 2],
    window_size=[8, 8, 14, 7], mlp_ratio=4,
    num_heads=[2, 4, 8, 16], drop_path_rate=0.1,
    in_chans=1, num_classes=2, qkv_bias=True,
    qk_scale=None, drop_rate=0.1, attn_drop_rate=0.1,
    layer_scale=None, layer_scale_conv=None
).cuda()

model.eval()
save_model_path = '/public/home/jiacheng.liu/reg_mamba_0710_2d_pro/model/ablation_1.5_CEDA_short_1337_lr0.001_d2222_W5551_ks2_factor32_loss1c6d_mlp2/iter_2000.pth'
model.load_state_dict(torch.load(save_model_path))

# =========================================================
# ============ Model Complexity & Speed Benchmark =========
# =========================================================

import time
from thop import profile

model.eval()

# ---------- dummy input（必须与你真实推理一致） ----------
dummy_input = torch.randn(1, 1, 256, 256).cuda()

# ================== 1. Parameter ==================
from torchinfo import summary
# 打印模型的参数摘要，包括可训练的参数
summary(model, col_names=["num_params", "trainable"])

num_params = sum(p.numel() for p in model.parameters())
num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

print("====== Model Parameters ======")
print(f"Total Params: {num_params / 1e6:.2f} M")
print(f"Trainable Params: {num_trainable / 1e6:.2f} M")

# ================== 2. FLOPs ==================
macs, params = profile(
    model,
    inputs=(dummy_input,),
    verbose=False
)
flops = macs * 2

print("====== Model FLOPs ======")
print(f"MACs: {macs / 1e9:.2f} G")
print(f"FLOPs: {flops / 1e9:.2f} G")

# ================== 3. Inference Speed ==================
# warm-up
with torch.no_grad():
    for _ in range(20):
        _ = model(dummy_input)

torch.cuda.synchronize()

# timing
N = 100
start = time.time()
with torch.no_grad():
    for _ in range(N):
        _ = model(dummy_input)
torch.cuda.synchronize()
end = time.time()

latency = (end - start) / N * 1000  # ms
fps = 1000.0 / latency

print("====== Inference Speed ======")
print(f"Latency: {latency:.2f} ms / image")
print(f"FPS: {fps:.2f}")


# ============ 数据加载 ============
frame_root_path = '../dataset/preprocessed_short_output_TEST5'
dataset = TimeFrame2DDataset(root_dir=frame_root_path, target_size=(256, 256))
testloader = DataLoader(dataset=dataset, batch_size=1)

save_frames = []
pred_dict = defaultdict(list)
metric_list = []  # 存储每个case的四个指标

# ============ 推理 + 指标计算 ============
with torch.no_grad():
    for i_batch, (us_imgs, us_labels) in enumerate(testloader):
        # 假设 us_imgs: [B, C, H, W], us_labels: [B, H, W] or [B,1,H,W]
        us_imgs = us_imgs.cuda()
        # 处理标签 shape，保证为 [B, H, W]
        if us_labels is not None:
            if isinstance(us_labels, torch.Tensor):
                if us_labels.dim() == 4 and us_labels.size(1) == 1:
                    gt_batch = us_labels.squeeze(1).cpu().numpy().astype(np.uint8)  # [B,H,W]
                else:
                    gt_batch = us_labels.cpu().numpy().astype(np.uint8)
            else:
                # 如果 loader 返回 numpy already
                gt_batch = np.array(us_labels).astype(np.uint8)
        else:
            gt_batch = None

        # 前向
        output = model(us_imgs)
        # 如果 model 返回 list/tuple（例如多级输出），取最后一个
        if isinstance(output, (list, tuple)):
            output = output[-1]
        # 输出 softmax -> numpy
        y = F.softmax(output, dim=1)  # [B, C, H, W]
        y_np = y.cpu().detach().numpy()
        B = y_np.shape[0]

        for i in range(B):
            # 预测 mask
            y_pred = np.argmax(y_np[i], axis=0).astype(np.uint8)  # [H,W], 0/1 等类别
            # 保留最大的连通域（按需可以改 N）
            pred_mask = getLargestNCC(y_pred, N=3).astype(np.uint8)

            # 真实 mask
            if gt_batch is not None:
                gt_mask = gt_batch[i]
                # 有时候 gt 是 one-hot 或者取值为 {0,1,2} 等，保证转为二值（目标为1）
                gt_mask = (gt_mask > 0).astype(np.uint8)
            else:
                gt_mask = None

            # 计算四项指标：dice, jaccard, hd95, asd
            if gt_mask is None:
                # 没有真值时，只保存预测，不计算指标
                metric_list.append((np.nan, np.nan, np.nan, np.nan))
            else:
                # 处理特殊情况：若 gt 和 pred 都为空（全背景），定义为 perfect
                if gt_mask.sum() == 0 and pred_mask.sum() == 0:
                    dice, jc, hd, asd = 1.0, 1.0, 0.0, 0.0
                else:
                    # 使用 medpy.metric.binary 计算，hd/asd 可能抛异常或返回 inf
                    try:
                        dice = float(metric.binary.dc(pred_mask, gt_mask))
                    except Exception:
                        dice = float(np.nan)
                    try:
                        jc = float(metric.binary.jc(pred_mask, gt_mask))
                    except Exception:
                        jc = float(np.nan)
                    try:
                        hd = float(metric.binary.hd95(pred_mask, gt_mask))
                        if np.isinf(hd):
                            hd = float(np.nan)
                    except Exception:
                        hd = float(np.nan)
                    try:
                        asd = float(metric.binary.asd(pred_mask, gt_mask))
                        if np.isinf(asd):
                            asd = float(np.nan)
                    except Exception:
                        asd = float(np.nan)

                metric_list.append((dice, jc, hd, asd))

            # 保存预测（按 case 索引或其它标识保存）
            # 这里用 i_batch 做 key（如果你的 dataloader 能返回 path，建议用 path）
            pred_dict[i_batch].append(pred_mask)

            # 可视化/保存单帧（可选）
            # 将单通道图像标准化并叠加红色掩码（如果你有原始图像）
            try:
                img_np = us_imgs[i].cpu().numpy()
                # 若 channel 在第1维，取第0个通道
                if img_np.ndim == 3:
                    img_gray = img_np[0]
                else:
                    img_gray = img_np
                img_norm = (img_gray - img_gray.min()) / (img_gray.max() - img_gray.min() + 1e-8)
                img_uint8 = (img_norm * 255).astype(np.uint8)
                img_rgb = np.stack([img_uint8]*3, axis=-1)
                overlay = img_rgb.copy()
                overlay[pred_mask == 1] = [255, 0, 0]
                dice_str = f"{dice:.4f}" if not np.isnan(dice) else "NAN"
                save_path = f"./CDEA_short_visual_results/batch{i_batch}_frame{i}_dice{dice_str}.png"
                Image.fromarray(overlay.astype(np.uint8)).save(save_path)
            except Exception:
                # 如果无法构建可视化（例如没有原始图像），跳过
                pass

        # 可选：打印进度
        print(f"[Batch {i_batch}] processed {B} slices. total saved frames: {len(save_frames)}")

# ============ 推理后处理：把每个 case 的切片堆叠并保存为 NIfTI（如果需要） ============
# for key, mask_slices in pred_dict.items():
#     # mask_slices: list of [H, W]
#     if len(mask_slices) == 0:
#         continue
#     pred_mask_3d = np.stack(mask_slices, axis=-1)  # [H, W, D]
#     # 保存为 NIfTI，仿射设为单位矩阵（根据需要改）
#     nii_pred = nib.Nifti1Image(pred_mask_3d.astype(np.uint8), affine=np.eye(4))
#     save_name = f"pred_case_{key}.nii"
#     nib.save(nii_pred, save_name)
#     print(f"Saved prediction NIfTI: {save_name} (shape {pred_mask_3d.shape})")

# ============ 指标汇总并打印 ============
metric_arr = np.array(metric_list)  # shape: [num_cases, 4]
if metric_arr.size == 0:
    print("No metrics were computed (maybe no ground-truth present).")
else:
    # 分别计算平均（对 nan 忽略）
    mean_dice = np.nanmean(metric_arr[:, 0])
    mean_jc = np.nanmean(metric_arr[:, 1])
    mean_hd = np.nanmean(metric_arr[:, 2])
    mean_asd = np.nanmean(metric_arr[:, 3])

    print("Per-case metrics (first 10 shown):")
    for idx, (d, j, h, a) in enumerate(metric_list[:400]):
        print(f"case {idx}: Dice={d:.4f}, Jaccard={j:.4f}, HD95={h if np.isnan(h) else f'{h:.4f}'}, ASD={a if np.isnan(a) else f'{a:.4f}'}")

    print("==== Summary ====")
    print(f"Mean Dice = {mean_dice:.4f}")
    print(f"Mean Jaccard = {mean_jc:.4f}")
    print(f"Mean HD95 = {mean_hd if np.isnan(mean_hd) else f'{mean_hd:.4f}'}")
    print(f"Mean ASD = {mean_asd if np.isnan(mean_asd) else f'{mean_asd:.4f}'}")


