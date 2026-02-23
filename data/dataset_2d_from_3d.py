import os
import glob
import torch
import numpy as np
import nibabel as nib
from torch.utils.data import Dataset
import torch.nn.functional as F
import math

import os
import glob
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

def polar_coord_channels(H, W, center=None):
    if center is None:
        center = (H // 2, 0)
    y, x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
    y, x = y.float(), x.float()
    cy, cx = center
    r = torch.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    r = r / r.max()  # 半径归一化到 [0,1]
    theta = torch.atan2(y - cy, x - cx) / math.pi  # 角度归一化到 [-1,1]

    return torch.stack([r, theta], dim=0)  # [2, H, W]



class TimeFrame2DDataset(Dataset):
    def __init__(self, root_dir, target_size=(256, 256)):
        """
        从 3D 帧中提取每一帧做 2D 分割。
        
        Args:
            root_dir (str): 数据集根目录，形如 /.../preprocessed_short_output/short/
            target_size (tuple): 输出图像尺寸 (H, W)
        """
        self.data = []
        self.target_size = target_size
        
        # 遍历所有子文件夹
        sub_dirs = sorted(glob.glob(os.path.join(root_dir, '*')))
        for sub_dir in sub_dirs:
            img_files = glob.glob(os.path.join(sub_dir, '*_img.nii.gz'))
            label_files = glob.glob(os.path.join(sub_dir, '*_label.nii.gz'))
            if len(img_files) == 1 and len(label_files) == 1:
                img_path = img_files[0]
                label_path = label_files[0]

                # 读取维度以决定有多少帧
                img = nib.load(img_path).get_fdata()
                print(img.shape)
                num_frames = img.shape[2]  # 第三维是时间轴
                print(num_frames,'->num_frames')

                for i in range(num_frames):
                    self.data.append((img_path, label_path, i))
            else:
                print(f"Warning: {sub_dir} 中的图像或标签数量不为1，跳过。")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path, label_path, frame_idx = self.data[idx]

        # 加载指定帧
        img_data = nib.load(img_path).get_fdata()[:, :, frame_idx]
        label_data = nib.load(label_path).get_fdata()[:, :, frame_idx]
        # print("Unique label values:", np.unique(label_data))
        # print(img_data.shape)
        # print(label_data.shape)

        # 归一化（单帧）
        img_data = (img_data - np.min(img_data)) / (np.max(img_data) - np.min(img_data) + 1e-8)

        # 转为 tensor
        img = torch.tensor(img_data, dtype=torch.float32).unsqueeze(0)  # [1, H, W]
        label = torch.tensor(label_data, dtype=torch.float64)              # [H, W]
        # print("Unique label values:", torch.unique(label))
        # exit()




        # resize 到统一大小
        if self.target_size is not None:
            img = F.interpolate(img.unsqueeze(0), size=self.target_size, mode='bilinear', align_corners=False).squeeze(0)
            label = F.interpolate(label.unsqueeze(0).unsqueeze(0).float(), size=self.target_size, mode='nearest').squeeze(0).long()
        # print("Unique label values:", torch.unique(label))
        # print(label.dtype)
        return (img, label)
    # def __getitem__(self, idx):
    #     img_path, label_path, frame_idx = self.data[idx]

    #     # 选取连续的n帧，作为3D输入
    #     frames = []
    #     for i in range(frame_idx, frame_idx + n):
    #         img_data = nib.load(img_path).get_fdata()[:, :, i]
    #         label_data = nib.load(label_path).get_fdata()[:, :, i]
    #         frames.append(img_data)
        
    #     # 转换为Tensor
    #     img = torch.tensor(frames, dtype=torch.float32)  # [n, H, W]
    #     label = torch.tensor(label_data, dtype=torch.long)

    #     # resize 和其他处理
    #     if self.target_size is not None:
    #         img = F.interpolate(img.unsqueeze(0), size=self.target_size, mode='bilinear', align_corners=False).squeeze(0)
    #         label = F.interpolate(label.unsqueeze(0).unsqueeze(0).float(), size=self.target_size, mode='nearest').squeeze(0).long()

    #     return img, label

import os
import glob
import torch
import numpy as np
import nibabel as nib
from torch.utils.data import Dataset
import torch.nn.functional as F


class TimeClipsDataset(Dataset):
    def __init__(self, root_dir, target_size=(128, 128), nframes=5):
        """
        生成以当前帧为目标的连续 clip 数据集。前n帧不足时复制第一帧补齐。

        Args:
            root_dir (str): 数据集根目录。
            target_size (tuple): 输出图像尺寸 (H, W)
            nframes (int): 每个 clip 的帧数
        """
        self.data = []
        self.target_size = target_size
        self.nframes = nframes

        sub_dirs = sorted(glob.glob(os.path.join(root_dir, '*')))
        for sub_dir in sub_dirs:
            img_files = glob.glob(os.path.join(sub_dir, '*_img.nii.gz'))
            label_files = glob.glob(os.path.join(sub_dir, '*_label.nii.gz'))
            if len(img_files) == 1 and len(label_files) == 1:
                img_path = img_files[0]
                label_path = label_files[0]

                img = nib.load(img_path).get_fdata()
                num_frames = img.shape[2]

                # 每一帧都作为一个训练样本
                for i in range(num_frames):
                    self.data.append((img_path, label_path, i))
            else:
                print(f"Warning: {sub_dir} 中的图像或标签数量不为1，跳过。")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path, label_path, cur_idx = self.data[idx]

        # 加载数据
        img_data = nib.load(img_path).get_fdata()  # [H, W, T]
        label_data = nib.load(label_path).get_fdata()

        H, W, T = img_data.shape
        frames = []

        # 构建 [cur_idx - nframes + 1, ..., cur_idx] 的 clip
        start_idx = cur_idx - self.nframes + 1
        for i in range(start_idx, cur_idx + 1):
            if i < 0:
                frame = img_data[:, :, 0]  # 用第一帧补
            else:
                frame = img_data[:, :, i]
            # 归一化
            frame = (frame - np.min(frame)) / (np.max(frame) - np.min(frame) + 1e-8)
            frames.append(torch.tensor(frame, dtype=torch.float32))

        img = torch.stack(frames, dim=0)  # [nframes, H, W]
        label_frame = label_data[:, :, cur_idx]
        label = torch.tensor(label_frame, dtype=torch.float32)

        # resize
        if self.target_size is not None:
            img = F.interpolate(img.unsqueeze(0), size=self.target_size, mode='bilinear', align_corners=False).squeeze(0)
            label = F.interpolate(label.unsqueeze(0).unsqueeze(0), size=self.target_size, mode='nearest').squeeze(0).long()

        return img, label


class Img2labelClipsDataset(Dataset):
    def __init__(self, root_dir, target_size=(256, 256), nframes=5):
        """
        生成图像与标签一一对应的 clip 数据集。
        每个 clip 有 nframes 帧图像和 nframes 帧标签。
        前n帧不足时复制第一帧补齐。

        Args:
            root_dir (str): 数据集根目录。
            target_size (tuple): 输出图像尺寸 (H, W)
            nframes (int): 每个 clip 的帧数
        """
        self.data = []
        self.target_size = target_size
        self.nframes = nframes

        sub_dirs = sorted(glob.glob(os.path.join(root_dir, '*')))
        for sub_dir in sub_dirs:
            img_files = glob.glob(os.path.join(sub_dir, '*_img.nii.gz'))
            label_files = glob.glob(os.path.join(sub_dir, '*_label.nii.gz'))
            if len(img_files) == 1 and len(label_files) == 1:
                img_path = img_files[0]
                label_path = label_files[0]

                img = nib.load(img_path).get_fdata()
                num_frames = img.shape[2]

                # 每一帧作为clip的最后一帧
                for i in range(num_frames):
                    self.data.append((img_path, label_path, i))
            else:
                print(f"Warning: {sub_dir} 中的图像或标签数量不为1，跳过。")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path, label_path, cur_idx = self.data[idx]

        # 加载数据
        img_data = nib.load(img_path).get_fdata()    # [H, W, T]
        label_data = nib.load(label_path).get_fdata()  # [H, W, T]

        H, W, T = img_data.shape
        img_frames = []
        label_frames = []

        # 构建 [cur_idx - nframes + 1, ..., cur_idx] 的 clip
        start_idx = cur_idx - self.nframes + 1
        for i in range(start_idx, cur_idx + 1):
            if i < 0:
                img_frame = img_data[:, :, 0]    # 图像第一帧补齐
                label_frame = label_data[:, :, 0]  # 标签第一帧补齐
            else:
                img_frame = img_data[:, :, i]
                label_frame = label_data[:, :, i]

            # 图像归一化
            img_frame = (img_frame - np.min(img_frame)) / (np.max(img_frame) - np.min(img_frame) + 1e-8)

            img_frames.append(torch.tensor(img_frame, dtype=torch.float32))
            label_frames.append(torch.tensor(label_frame, dtype=torch.float32))  # 注意这里保持 float，resize 后再转 long

        # [nframes, H, W]
        img = torch.stack(img_frames, dim=0)
        label = torch.stack(label_frames, dim=0)

        # resize
        if self.target_size is not None:
            img = F.interpolate(img.unsqueeze(0), size=self.target_size, mode='bilinear', align_corners=False).squeeze(0)
            label = F.interpolate(label.unsqueeze(0), size=self.target_size, mode='nearest').squeeze(0).long()

        return img, label  # img:[nframes,H,W], label:[nframes,H,W]

 
class TestTimeFrame2DDataset(Dataset):
    def __init__(self, root_dir, target_size=(256, 256)):
        """
        从 3D 帧中提取每一帧做 2D 分割。
        
        Args:
            root_dir (str): 数据集根目录，形如 /.../preprocessed_short_output/short/
            target_size (tuple): 输出图像尺寸 (H, W)
        """
        self.data = []
        self.target_size = target_size
        
        # 遍历所有子文件夹
        sub_dirs = sorted(glob.glob(os.path.join(root_dir, '*')))
        for sub_dir in sub_dirs:
            img_files = glob.glob(os.path.join(sub_dir, '*_img.nii.gz'))
            
            if len(img_files) == 1:
                img_path = img_files[0]

                # 读取维度以决定有多少帧
                img = nib.load(img_path).get_fdata()
                print(img.shape)
                num_frames = img.shape[2]  # 第三维是时间轴
                print(num_frames,'->num_frames')

                for i in range(num_frames):
                    self.data.append((img_path, i))
            else:
                print(f"Warning: {sub_dir} 中的图像或标签数量不为1，跳过。")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path, frame_idx = self.data[idx]

        # 加载指定帧
        img_data = nib.load(img_path).get_fdata()[:, :, frame_idx]
        # print("Unique label values:", np.unique(label_data))
        # print(img_data.shape)
        # print(label_data.shape)

        # 归一化（单帧）
        img_data = (img_data - np.min(img_data)) / (np.max(img_data) - np.min(img_data) + 1e-8)

        # 转为 tensor
        img = torch.tensor(img_data, dtype=torch.float32).unsqueeze(0)  # [1, H, W]


        # resize 到统一大小
        if self.target_size is not None:
            img = F.interpolate(img.unsqueeze(0), size=self.target_size, mode='bilinear', align_corners=False).squeeze(0)

        return (img, img_path)


class PolarTimeFrame2DDataset(Dataset):
    def __init__(self, root_dir, target_size=(128, 128)):
        """
        从 3D 帧中提取每一帧做 2D 分割。
        
        Args:
            root_dir (str): 数据集根目录，形如 /.../preprocessed_short_output/short/
            target_size (tuple): 输出图像尺寸 (H, W)
        """
        self.data = []
        self.target_size = target_size
        
        # 遍历所有子文件夹
        sub_dirs = sorted(glob.glob(os.path.join(root_dir, '*')))
        for sub_dir in sub_dirs:
            img_files = glob.glob(os.path.join(sub_dir, '*_img.nii.gz'))
            label_files = glob.glob(os.path.join(sub_dir, '*_label.nii.gz'))
            if len(img_files) == 1 and len(label_files) == 1:
                img_path = img_files[0]
                label_path = label_files[0]

                # 读取维度以决定有多少帧
                img = nib.load(img_path).get_fdata()
                print(img.shape)
                num_frames = img.shape[2]  # 第三维是时间轴
                print(num_frames,'->num_frames')

                for i in range(num_frames):
                    self.data.append((img_path, label_path, i))
            else:
                print(f"Warning: {sub_dir} 中的图像或标签数量不为1，跳过。")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path, label_path, frame_idx = self.data[idx]

        # 加载指定帧
        img_data = nib.load(img_path).get_fdata()[:, :, frame_idx]
        label_data = nib.load(label_path).get_fdata()[:, :, frame_idx]
        r_theta = polar_coord_channels(img_data.shape[0], img_data.shape[1])#img_data.shape[0]627
        
        # print("Unique label values:", np.unique(label_data))
        # print(img_data.shape)
        # print(label_data.shape)

        # 归一化（单帧）
        img_data = (img_data - np.min(img_data)) / (np.max(img_data) - np.min(img_data) + 1e-8)

        # 转为 tensor
        img = torch.tensor(img_data, dtype=torch.float32).unsqueeze(0)  # [1, H, W]
        img = torch.cat([img, r_theta], dim=0)
        label = torch.tensor(label_data, dtype=torch.float64)              # [H, W]
        # print("Unique label values:", torch.unique(label))
        # exit()




        # resize 到统一大小
        if self.target_size is not None:
            img = F.interpolate(img.unsqueeze(0), size=self.target_size, mode='bilinear', align_corners=False).squeeze(0)
            label = F.interpolate(label.unsqueeze(0).unsqueeze(0).float(), size=self.target_size, mode='nearest').squeeze(0).long()
        # print("Unique label values:", torch.unique(label))
        # print(label.dtype)
        return (img, label)

class TestPolarTimeFrame2DDataset(Dataset):
    def __init__(self, root_dir, target_size=(256, 256)):
        """
        从 3D 帧中提取每一帧做 2D 分割。
        
        Args:
            root_dir (str): 数据集根目录，形如 /.../preprocessed_short_output/short/
            target_size (tuple): 输出图像尺寸 (H, W)
        """
        self.data = []
        self.target_size = target_size
        
        # 遍历所有子文件夹
        sub_dirs = sorted(glob.glob(os.path.join(root_dir, '*')))
        for sub_dir in sub_dirs:
            img_files = glob.glob(os.path.join(sub_dir, '*_img.nii.gz'))
            
            if len(img_files) == 1:
                img_path = img_files[0]

                # 读取维度以决定有多少帧
                img = nib.load(img_path).get_fdata()
                print(img.shape)
                num_frames = img.shape[2]  # 第三维是时间轴
                print(num_frames,'->num_frames')

                for i in range(num_frames):
                    self.data.append((img_path, i))
            else:
                print(f"Warning: {sub_dir} 中的图像或标签数量不为1，跳过。")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path, frame_idx = self.data[idx]

        # 加载指定帧
        img_data = nib.load(img_path).get_fdata()[:, :, frame_idx]
        r_theta = polar_coord_channels(img_data.shape[0], img_data.shape[1])#img_data.shape[0]627
        # print("Unique label values:", np.unique(label_data))
        # print(img_data.shape)
        # print(label_data.shape)

        # 归一化（单帧）
        img_data = (img_data - np.min(img_data)) / (np.max(img_data) - np.min(img_data) + 1e-8)

        # 转为 tensor
        img = torch.tensor(img_data, dtype=torch.float32).unsqueeze(0)  # [1, H, W]
        img = torch.cat([img, r_theta], dim=0)


        # resize 到统一大小
        if self.target_size is not None:
            img = F.interpolate(img.unsqueeze(0), size=self.target_size, mode='bilinear', align_corners=False).squeeze(0)

        return (img, img_path)