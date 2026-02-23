import os
import sys
from tqdm import tqdm
from tensorboardX import SummaryWriter
import shutil
import argparse
import logging
import time
import random
import numpy as np

import torch
import torch.optim as optim
from torchvision import transforms
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from torchvision.utils import make_grid

from network.vnet import VNet
from network.vent_reg import DualVNetDecoder,VecInt
from network.STN import SpatialTransformer
from utils.losses import dice_loss,MutualInformation
from data.pro_seg_data_pre_process import LPBADataset,MRIUSDataset
from data.dataset_2d_from_3d import TimeFrame2DDataset
from network.hmt_unet import HMTUNet
from network.mambamixer import MambaVision
from torchsummary import summary
import matplotlib.pyplot as plt
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument('--frame_root_path', type=str, default='../dataset/preprocessed_short_output/short/', help='data root')
parser.add_argument('--exp', type=str,  default='ablation_1.5_CEDA_short_1337_lr0.001_d2222_W0511_ks2_factor32_loss1c6d_mlp2', help='model_name')
parser.add_argument('--max_iterations', type=int,  default=3000, help='maximum epoch number to train')
parser.add_argument('--test_data_ratio', type=float,  default=0.2, help='test_data_ratio')
parser.add_argument('--batch_size', type=int, default=16, help='batch_size per gpu')
parser.add_argument('--base_lr', type=float,  default=0.001, help='maximum epoch number to train')
parser.add_argument('--deterministic', type=int,  default=1, help='whether use deterministic training')
parser.add_argument('--seed', type=int,  default=1337, help='random seed')
parser.add_argument('--gpu', type=str,  default='0', help='GPU to use')
parser.add_argument('--num_classes', type=int,  default=2, help='seg classes')
args = parser.parse_args()

snapshot_path = "./model/" + args.exp + "/"

os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
batch_size = args.batch_size
max_iterations = args.max_iterations
base_lr = args.base_lr
num_classes = args.num_classes

import torch
import torch.nn.functional as F
import numpy as np
from scipy.ndimage import label

# def get_cut_mask(out, thres=0.5, nms=0):
#     probs = F.softmax(out, dim=1)
#     masks = (probs >= thres).type(torch.int64)
#     masks = masks[:, 1, :, :].contiguous()
#     if nms == 1:
#         masks = LargestCC_pancreas(masks)
#     return masks

# def LargestCC_pancreas(segmentation):
#     N = segmentation.shape[0]
#     batch_list = []
#     for n in range(N):
#         n_prob = segmentation[n].detach().cpu().numpy()
#         labels = label(n_prob)
#         if labels.max() != 0:
#             largestCC = labels == (np.argmax(np.bincount(labels.flat)[1:]) + 1)
#         else:
#             largestCC = n_prob
#         batch_list.append(largestCC)
#     return torch.from_numpy(np.array(batch_list)).float().cuda()


if args.deterministic:
    cudnn.benchmark = False
    cudnn.deterministic = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

# patch_size = (112, 112, 80)

mse_fn = torch.nn.MSELoss()

if __name__ == "__main__":
    ## make logger file
    if not os.path.exists(snapshot_path):
        os.makedirs(snapshot_path)

    logging.basicConfig(filename=snapshot_path+"/log.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    
    model = MambaVision(
        dim=96,  # 增加特征维度以捕捉更多细节
        in_dim=64,  # 输入维度
        depths=[2, 2, 2, 2],  # 每个阶段的层数，适用于中等大小的分割任务
        window_size=[8, 8, 14, 7],  # 中等大小的窗口，以捕捉图像上下文
        mlp_ratio=4,  # 默认比例，适用于较复杂的任务
        num_heads=[2, 4, 8, 16],  # 适当增加头数以捕捉更多信息
        drop_path_rate=0.1,  # 正则化，防止过拟合
        in_chans=1,  # 输入通道数，假设是灰度图像
        num_classes=2,  # 二分类任务（背景与目标组织）
        qkv_bias=True,  # 使用 QKV 偏置
        qk_scale=None,  # 默认设置，无需缩放因子
        drop_rate=0.1,  # 增加 dropout 防止过拟合
        attn_drop_rate=0.1,  # attention dropout
        layer_scale=None,  # 不使用层缩放
        layer_scale_conv=None  # 不使用卷积层缩放
    ).cuda()

    print(model)
    frame_root_path = args.frame_root_path

    # 创建Dataset
    dataset = TimeFrame2DDataset(root_dir=frame_root_path, target_size=(256, 256))

    # 创建DataLoader
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)
    writer = SummaryWriter(snapshot_path+'/log')
    logging.info("{} itertations per epoch".format(len(dataloader)))

    iter_num = 0
    max_epoch = max_iterations//len(dataloader)+1
    lr_ = base_lr
    model.train()
    for epoch_num in tqdm(range(max_epoch), ncols=70):
        time1 = time.time()
        for i_batch, (us_imgs, us_labels) in enumerate(dataloader):

            print("i_batch:",i_batch)
            time2 = time.time()

            us_imgs = us_imgs.cuda()
            us_labels = us_labels.cuda()
            
            #print(us_imgs.size())torch.Size([16, 1, 256, 256])
            #print(us_labels.size())torch.Size([16, 1, 256, 256])
            # print(torch.unique(us_labels)) 
            # torch.Size([128, 1, 128, 128])
            # tensor([0, 1], device='cuda:0')
            # 检查是否包含非法值torch.Size([128, 1, 128, 128])

            us_img = us_imgs.cpu().squeeze(0).numpy()  # [H, W]
            us_label = us_labels.squeeze(0).cpu().numpy()        # [H, W]
            print(us_imgs.size())
            print(us_labels.size())

            # # 创建图像和标签的可视化
            # fig, ax = plt.subplots(1, 2, figsize=(12, 6))

            # # 显示 us_img（灰度图）
            # ax[0].imshow(us_img, cmap='gray')
            # ax[0].set_title("US Image")
            # ax[0].axis('off')

            # # 显示 us_label（用 jet 色图区分不同标签）
            # ax[1].imshow(us_label, cmap='jet')
            # ax[1].set_title("US Label")
            # ax[1].axis('off')

            # # 保存为 PNG 文件
            # plt.savefig('us_img_and_label.png', bbox_inches='tight')
            # exit()
            
            output = model(us_imgs)
            us_labels = us_labels.squeeze(1)  # 去掉通道维
            weights = [0, 0, 0, 1.0] # p4_up, p3_up, p2_up, p1_up 
            loss = 0 
            for w, out in zip(weights, output): 
                # 交叉熵 
                loss_seg = F.cross_entropy(out, us_labels)
                outputs_soft = F.softmax(out, dim=1) 
                loss_dice = dice_loss(outputs_soft[:, 1, :, :], us_labels == 1) 
                loss += w * (1 * loss_seg + 6 * loss_dice)
                #loss += loss_seg + loss_dice

            

            #print("Output min/max:", output.min().item(), output.max().item())

            #Output shape: torch.Size([2, 1, 128, 128])

            # print("Output shape:", output.shape)

            # if iter_num % 500 == 0:
            #     save_npy_path = os.path.join(snapshot_path, 'iter_' + str(iter_num) + '.npy')
            #     np.save(save_npy_path,output.cpu().detach().numpy())
            #     print(save_npy_path)
            #     logging.info("save npy to {}".format(save_npy_path))

            # 输出是 logits，不要过 sigmoid
            # 标签 shape 应为 [B, 1, H, W]
            # us_labels = us_labels.unsqueeze(1).float()  # [B, H, W] → [B, 1, H, W]

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            logging.info(f'iteration {iter_num} : loss_seg {loss_seg.item():.4f}, loss_dice {loss_dice.item():.4f}')
            iter_num = iter_num + 1
            # print('loss:',loss.item(),'loss_seg:',loss_seg.item(),'loss_dice:',loss_dice.item())

        #     ## change lr
            if iter_num % 500 == 0:
                lr_ = base_lr * 0.1 ** (iter_num // 1000)
                for param_group in optimizer.param_groups:
                    param_group['lr'] = lr_

            if iter_num % 200 == 0:
                save_mode_path = os.path.join(snapshot_path, 'iter_' + str(iter_num) + '.pth')
                torch.save(model.state_dict(), save_mode_path)
                logging.info("save model to {}".format(save_mode_path))

            if iter_num > max_iterations:
                break
            
            time1 = time.time()
        if iter_num > max_iterations:
            break

    save_mode_path = os.path.join(snapshot_path, 'iter_'+str(max_iterations+1)+'.pth')
    torch.save(model.state_dict(), save_mode_path)
    logging.info("save model to {}".format(save_mode_path))
    writer.close()
