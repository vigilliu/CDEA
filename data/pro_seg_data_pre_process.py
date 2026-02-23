import os
import sys

# import nibabel as nib
import SimpleITK as sitk
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

data_root = os.path.abspath(os.path.dirname(__file__))
sys.path.append(os.path.join(data_root, os.path.pardir))

def ToTensor(img):
    return torch.from_numpy(img).float()


def ToTensor1(img):
    return torch.from_numpy((img - img.min()) / (img.max() - img.min())).float()


def norm(img):
    return (img - img.min()) / (img.max() - img.min())


class LPBADataset(Dataset):
    def __init__(self,
                 us_dir,
                 test_size = 0.2,
                 for_test=False):

        self.for_test = for_test
        self.us_dir = us_dir
        self.case_list = os.listdir(self.us_dir)
        self.len_ = len(self.case_list)

        self.train_cases, self.test_cases = train_test_split(self.case_list, test_size=test_size, random_state=42)
        self.len_ = len(self.train_cases) if not for_test else len(self.test_cases)


    def __len__(self):
        return self.len_

    def __getitem__(self, idx):
        # mr be moving, us be fixed

        self.case_list = self.test_cases if self.for_test else self.train_cases

        img_name = self.case_list[idx]
        

        us_img_path = os.path.join(self.us_dir, self.case_list[idx])
        us_label_path = us_img_path.replace('images', 'labels')  # 'labels_prostate'

        us_imgs = sitk.GetArrayFromImage(sitk.ReadImage(us_img_path)).astype(np.float32)
        us_labels = sitk.GetArrayFromImage(sitk.ReadImage(us_label_path)).astype(np.uint8)

        # exclude the region outside prostate
        us_imgs = norm(us_imgs)
        

        # us_imgs = np.pad(us_imgs, pad_width=((0, 0),
        #                                             (0, 0),
        #                                             (4, 4)),
        #                     mode="constant")[np.newaxis, ...]
        # us_labels = us_labels[0,:,:,:]
        # us_labels = np.pad(us_labels, pad_width=((0, 0),
        #                                                 (0, 0),
        #                                                 (4, 4)),
        #                         mode="constant")[np.newaxis, ...]

        # 计算每个维度的填充量
        pad_x = (128 - us_imgs.shape[0]) // 2  # 计算 x 方向填充的大小
        pad_y = (128 - us_imgs.shape[1]) // 2  # 计算 y 方向填充的大小
        pad_z = (128 - us_imgs.shape[2]) // 2  # 计算 z 方向填充的大小

        # 如果填充量是奇数，后面的维度需要填充一个额外的单位
        pad_x_end = 128 - us_imgs.shape[0] - pad_x
        pad_y_end = 128 - us_imgs.shape[1] - pad_y
        pad_z_end = 128 - us_imgs.shape[2] - pad_z

        # 对数据进行填充，模式使用 'constant'，也可以设置填充值为 0
        us_imgs = np.pad(us_imgs, 
                                pad_width=((pad_x, pad_x_end), 
                                        (pad_y, pad_y_end), 
                                        (pad_z, pad_z_end)), 
                                mode='constant', 
                                constant_values=0)[np.newaxis, ...]
        us_labels = us_labels[0,:,:,:]
        us_labels = np.where(us_labels == 255, 1, 0)
        us_labels = np.pad(us_labels, 
                                pad_width=((pad_x, pad_x_end), 
                                        (pad_y, pad_y_end), 
                                        (pad_z, pad_z_end)), 
                                mode='constant', 
                                constant_values=0)


        # moving_labels[np.where(moving_labels >= 5)] = 1
        # fixed_labels[np.where(fixed_labels >= 5)] = 1

        # moving_labels[moving_labels == 6] = 1
        # fixed_labels[fixed_labels == 6] = 1

        # normalization
        us_imgs = ToTensor(us_imgs)
        us_labels = torch.from_numpy(us_labels).long()

        return (us_imgs, us_labels, img_name)
        


    def get_labels_num(self):
        # a_label = nib.load(self.label_paths[0]).get_fdata()
        a_label = sitk.GetArrayFromImage(
            sitk.ReadImage(os.path.join(self.us_dir, self.case_list[0]).replace('images', 'labels_prostate')))

        return int(len(np.unique(a_label)))
    
class MRIUSDataset(Dataset):
    def __init__(self,
                 us_dir,
                 test_size = 0.2,
                 for_test=False, random_state=42):

        self.for_test = for_test
        self.us_dir = us_dir
        self.case_list = os.listdir(self.us_dir)
        self.len_ = len(self.case_list)

        self.train_cases, self.test_cases = train_test_split(self.case_list, test_size=test_size, random_state=42)
        self.len_ = len(self.train_cases) if not for_test else len(self.test_cases)


    def __len__(self):
        return self.len_

    def __getitem__(self, idx):
        # mr be moving, us be fixed

        self.case_list = self.test_cases if self.for_test else self.train_cases

        img_name = self.case_list[idx]
        

        us_img_path = os.path.join(self.us_dir, self.case_list[idx])
        mr_img_path = us_img_path.replace('us','mr')

        us_label_path = us_img_path.replace('images', 'labels')  # 'labels_prostate'
        mr_label_path = us_label_path.replace('us','mr')

        us_imgs = sitk.GetArrayFromImage(sitk.ReadImage(us_img_path)).astype(np.float32)
        us_labels = sitk.GetArrayFromImage(sitk.ReadImage(us_label_path)).astype(np.uint8)

        mr_imgs = sitk.GetArrayFromImage(sitk.ReadImage(mr_img_path)).astype(np.float32)
        mr_labels = sitk.GetArrayFromImage(sitk.ReadImage(mr_label_path)).astype(np.uint8)
        # exclude the region outside prostate
        us_imgs = norm(us_imgs)
        mr_imgs = norm(mr_imgs)

        # 计算每个维度的填充量
        pad_x = (128 - us_imgs.shape[0]) // 2  # 计算 x 方向填充的大小
        pad_y = (128 - us_imgs.shape[1]) // 2  # 计算 y 方向填充的大小
        pad_z = (128 - us_imgs.shape[2]) // 2  # 计算 z 方向填充的大小

        # 如果填充量是奇数，后面的维度需要填充一个额外的单位
        pad_x_end = 128 - us_imgs.shape[0] - pad_x
        pad_y_end = 128 - us_imgs.shape[1] - pad_y
        pad_z_end = 128 - us_imgs.shape[2] - pad_z

        # 对数据进行填充，模式使用 'constant'，也可以设置填充值为 0
        us_imgs = np.pad(us_imgs, 
                                pad_width=((pad_x, pad_x_end), 
                                        (pad_y, pad_y_end), 
                                        (pad_z, pad_z_end)), 
                                mode='constant', 
                                constant_values=0)[np.newaxis, ...]
        us_labels = us_labels[0,:,:,:]
        us_labels = np.where(us_labels == 255, 1, 0)
        us_labels = np.pad(us_labels, 
                                pad_width=((pad_x, pad_x_end), 
                                        (pad_y, pad_y_end), 
                                        (pad_z, pad_z_end)), 
                                mode='constant', 
                                constant_values=0)
        
                # 计算每个维度的填充量
        mrpad_x = (128 - mr_imgs.shape[0]) // 2  # 计算 x 方向填充的大小
        mrpad_y = (128 - mr_imgs.shape[1]) // 2  # 计算 y 方向填充的大小
        mrpad_z = (128 - mr_imgs.shape[2]) // 2  # 计算 z 方向填充的大小

        # 如果填充量是奇数，后面的维度需要填充一个额外的单位
        mrpad_x_end = 128 - mr_imgs.shape[0] - mrpad_x
        mrpad_y_end = 128 - mr_imgs.shape[1] - mrpad_y
        mrpad_z_end = 128 - mr_imgs.shape[2] - mrpad_z

        # 对数据进行填充，模式使用 'constant'，也可以设置填充值为 0
        mr_imgs = np.pad(mr_imgs, 
                                pad_width=((mrpad_x, mrpad_x_end), 
                                        (mrpad_y, mrpad_y_end), 
                                        (mrpad_z, mrpad_z_end)), 
                                mode='constant', 
                                constant_values=0)[np.newaxis, ...]
        mr_labels = mr_labels[0,:,:,:]
        mr_labels = np.where(mr_labels == 255, 1, 0)
        mr_labels = np.pad(mr_labels, 
                                pad_width=((mrpad_x, mrpad_x_end), 
                                        (mrpad_y, mrpad_y_end), 
                                        (mrpad_z, mrpad_z_end)), 
                                mode='constant', 
                                constant_values=0)


        # moving_labels[np.where(moving_labels >= 5)] = 1
        # fixed_labels[np.where(fixed_labels >= 5)] = 1

        # moving_labels[moving_labels == 6] = 1
        # fixed_labels[fixed_labels == 6] = 1

        # normalization
        us_imgs = ToTensor(us_imgs)
        us_labels = torch.from_numpy(us_labels).long()
        mr_imgs = ToTensor(mr_imgs)
        mr_labels = torch.from_numpy(mr_labels).long()

        return (us_imgs, us_labels, mr_imgs, mr_labels, img_name)
        


    def get_labels_num(self):
        # a_label = nib.load(self.label_paths[0]).get_fdata()
        a_label = sitk.GetArrayFromImage(
            sitk.ReadImage(os.path.join(self.us_dir, self.case_list[0]).replace('images', 'labels_prostate')))

        return int(len(np.unique(a_label)))


def seg_pro_us(logger,
         us_dir,
         batch_size=2,
         is_shuffle=True,
         for_test=False,
         num_workers=2):
    if for_test:
        test_dataset = LPBADataset(us_dir,
                                   for_test=for_test)
        test_loader = DataLoader(dataset=test_dataset,
                                 batch_size=1, num_workers=num_workers)
        return test_loader

    else:

        train_dataset = LPBADataset(us_dir)

        val_dataset = LPBADataset(us_dir.replace('train', 'val'), for_test=False)

        train_loader = DataLoader(dataset=train_dataset,
                                  batch_size=batch_size,
                                  shuffle=is_shuffle,
                                  drop_last=True,
                                  num_workers=num_workers)

        val_loader = DataLoader(dataset=val_dataset,
                                batch_size=1, num_workers=num_workers)

        # num_labels = train_dataset.get_labels_num()
        logger.info(f'Training set sizes: {len(train_dataset)}, Train loader size: {len(train_loader)}, '
                    f'Validation set sizes: {len(val_dataset)}')

        return train_loader, val_loader