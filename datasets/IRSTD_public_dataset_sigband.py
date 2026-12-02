import os
import torch
from torch.utils.data.dataset import Dataset
import random
import os
import random
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image, ImageFilter, ImageOps
from torch.utils.data import Dataset
import cv2
from utils import DATASETS
from scipy.ndimage import distance_transform_edt as eucl_distance



def split_5fold(data_list, fold_num,shuffle,random_seed,test=True):
    """
    获取文件夹下所有文件名，按五折交叉验证划分训练/验证/测试集。

    分组规则（5个折叠组记为 0~4）：
      - 训练集：fold_num, (fold_num+1)%5, (fold_num+2)%5 三个组
      - 验证集：(fold_num+3)%5 一个组
      - 测试集：(fold_num+4)%5 一个组

    当 fold_num=0：组 0-2 训练，组 3 验证，组 4 测试
    当 fold_num=1：组 1-3 训练，组 4 验证，组 0 测试

    Args:
        data_dir (str): 数据文件夹路径
        fold_num (int): 折叠编号，取值 0~4

    Returns:
        train_names (list): 训练集文件名列表
        val_names   (list): 验证集文件名列表
        test_names  (list): 测试集文件名列表
    """
    assert 0 <= fold_num <= 4, f"fold_num must be in [0, 4], got {fold_num}"
    if shuffle:
        random.seed(random_seed)
        random.shuffle(data_list)
    total = len(data_list)
    # 将文件名尽可能均分为 5 份（余数依次分配到前几份）
    fold_size, remainder = divmod(total, 5)
    folds = []
    start = 0
    for i in range(5):
        end = start + fold_size + (1 if i < remainder else 0)
        folds.append(data_list[start:end])
        start = end
    if test:
        train_names = folds[fold_num % 5] + folds[(fold_num + 1) % 5] + folds[(fold_num + 2) % 5]
        val_names   = folds[(fold_num + 3) % 5]
        test_names  = folds[(fold_num + 4) % 5]
        return train_names, val_names, test_names
    else:
        train_names = folds[fold_num % 5] + folds[(fold_num + 1) % 5] + folds[(fold_num + 2) % 5] + folds[(fold_num + 3) % 5]
        val_names   = folds[(fold_num + 4) % 5]
        return train_names, val_names
def add_png_suffix(names):
    return [name + '.png' for name in names]
    
@DATASETS.register_module(name="IRSTD_public_dataset_sg")
class IRSTD_public_dataset_sg(Dataset):
    def __init__(
        self,
        ds_name,
        data_path,
        label_path,
        fold_num,
        mode,
        split_path,
        random_seed,
        shuffle,
        istraining=True,
        base_size=256,
        copy_paste=True,
        num_classes=2
    ):
        self.copy_paste = copy_paste
        self.ds_name = ds_name
        self.data_path = data_path
        self.label_path = label_path
        self.fold_num = fold_num
        self.num_classes=num_classes

        if isinstance(split_path, str): #所有数据都在一个文件夹里
            split_file=split_path
        elif isinstance(split_path, dict) and mode == 'test':
            split_file = split_path.get('test')
        elif isinstance(split_path, dict) and (mode == 'train' or mode == 'val'):
            split_file = split_path.get('train_val')

        if split_path is None or isinstance(split_path, str):
            if split_path is None:
                all_files=sorted(os.listdir(self.data_path))
            else:
                all_files = [line.strip() for line in open(split_file, encoding="utf-8") if line.strip()]

            all_files = [f for f in all_files if f.lower().endswith((".png", ".jpg", ".jpeg"))]
            train_names, val_names, test_names = split_5fold(all_files, fold_num, shuffle, random_seed,test=True)
            
        if isinstance(split_path, dict) and (mode == 'train' or mode == 'val'):
            all_files = [line.strip() for line in open(split_file, encoding="utf-8") if line.strip()]
            train_names, val_names=split_5fold(all_files, fold_num, shuffle, random_seed,test=False)
        elif isinstance(split_path, dict) and mode == 'test':
            all_files = [line.strip() for line in open(split_file, encoding="utf-8") if line.strip()]
            test_names = all_files
        
        if mode == 'train':
            self.file_names = train_names
        elif mode == 'val':
            self.file_names = val_names
        elif mode == 'test':
            self.file_names = test_names
        else:
            raise ValueError(f"mode must be 'train', 'val' or 'test', got {mode}")

        if self.ds_name == "IRSTD-1K":
            self.file_names = add_png_suffix(self.file_names)
            
        self.images, self.masks = [], [] 
        for name in self.file_names:
            img_path = os.path.join(self.data_path, name)
            label_path = os.path.join(self.label_path, name)
            self.images.append(img_path)
            self.masks.append(label_path)

        self.base_size = base_size
        self.crop_size = base_size
        self.istraining = istraining

        self.img_norm_cfg = get_img_norm_cfg(self.ds_name)
        self.tranform = augumentation()

    def __len__(self):
        return len(self.images)

    
    def __getitem__(self, index):
        image_path = self.images[index]
        mask_path = self.masks[index]
        image = Image.open(image_path).convert('I')
        mask = Image.open(mask_path)
        if self.istraining:
            img = Normalized(np.array(image, dtype=np.float32), self.img_norm_cfg)  # convert PIL to numpy  and  normalize
            mask = np.array(mask, dtype=np.float32) / 255.0
            if len(mask.shape) > 2:
                mask = mask[:, :, 0]

            img_patch, mask_patch = random_crop(img, mask, self.base_size, pos_prob=0.5)  # 把短的一边先pad至256 把长的一边 随机裁出256  输出 256 256
            img_patch, mask_patch = self.tranform(img_patch, mask_patch)  # 数据翻转增强
            img_patch, mask_patch = img_patch[np.newaxis, :], mask_patch[np.newaxis, :]  # 升维
            img_patch = torch.from_numpy(np.ascontiguousarray(img_patch))  # numpy 转tensor
            mask_patch = torch.from_numpy(np.ascontiguousarray(mask_patch))  # numpy 转tensor
            return img_patch, mask_patch
        else:
            if image.size != (self.base_size, self.base_size):
                image = image.resize((self.base_size, self.base_size), Image.BILINEAR)
                mask = mask.resize((self.base_size, self.base_size), Image.NEAREST)

            mask_pred = Normalized(np.array(image, dtype=np.float32), self.img_norm_cfg)
            mask_gt = np.array(mask, dtype=np.float32) / 255.0
            
            if len(mask_pred.shape) == 3:
                mask_pred = mask_pred[:, :, 0]

            mask_pred, mask_gt = mask_pred[np.newaxis, :], mask_gt[np.newaxis, :]

            mask_pred = torch.from_numpy(np.ascontiguousarray(mask_pred))
            mask_gt = torch.from_numpy(np.ascontiguousarray(mask_gt))
            return mask_pred, mask_gt





        


def random_crop(img, mask, patch_size, pos_prob=None):
    h, w = img.shape
    if min(h, w) < patch_size:
        img = np.pad(img, ((0, max(h, patch_size) - h), (0, max(w, patch_size) - w)),
                     mode='constant')  # 将不足 256的一边填充至256
        mask = np.pad(mask, ((0, max(h, patch_size) - h), (0, max(w, patch_size) - w)),
                      mode='constant')  # label 与image 进行相同的变换
        h, w = img.shape

    while 1:
        h_start = random.randint(0, h - patch_size)
        h_end = h_start + patch_size
        w_start = random.randint(0, w - patch_size)
        w_end = w_start + patch_size

        img_patch = img[h_start:h_end, w_start:w_end]
        mask_patch = mask[h_start:h_end, w_start:w_end]

        if pos_prob == None or random.random() > pos_prob:
            break
        elif mask_patch.sum() > 0:
            break

    return img_patch, mask_patch


def Normalized(img, img_norm_cfg):
    return (img - img_norm_cfg['mean']) / img_norm_cfg['std']


def Denormalization(img, img_norm_cfg):
    return img * img_norm_cfg['std'] + img_norm_cfg['mean']


def get_img_norm_cfg(dataset_name, dataset_dir=None):
    if dataset_name == 'NUAA-SIRST':
        img_norm_cfg = dict(mean=101.06385040283203, std=34.619606018066406)
    elif dataset_name == 'NUDT-SIRST':
        img_norm_cfg = dict(mean=107.80905151367188, std=33.02274703979492)
    elif dataset_name == 'IRSTD-1K':
        img_norm_cfg = dict(mean=87.4661865234375, std=39.71953201293945)
    elif dataset_name == 'SIRST2':
        img_norm_cfg = dict(mean=101.06385040283203, std=34.619606018066406)
    elif dataset_name == 'SIRST3':
        img_norm_cfg = dict(mean=101.06385040283203, std=34.619606018066406)
    elif dataset_name == 'NUDT-SIRST-Sea':
        img_norm_cfg = dict(mean=43.62403869628906, std=18.91838264465332)
    elif dataset_name == 'SIRST4':
        img_norm_cfg = dict(mean=101.06385040283203, std=34.619606018066406)
    elif dataset_name == 'SIRST5':
        img_norm_cfg = dict(mean=101.06385040283203, std=34.619606018066406)
    elif dataset_name == 'SIRST6':
        img_norm_cfg = dict(mean=101.06385040283203, std=34.619606018066406)
    elif dataset_name == 'SIRST7':
        img_norm_cfg = dict(mean=101.06385040283203, std=34.619606018066406)
    elif dataset_name == 'IRDST-real':
        img_norm_cfg = {'mean': 101.54053497314453, 'std': 56.49856185913086}
    else:
        with open(dataset_dir + '/' + dataset_name + '/img_idx/train_' + dataset_name + '.txt', 'r') as f:
            train_list = f.read().splitlines()
        with open(dataset_dir + '/' + dataset_name + '/img_idx/test_' + dataset_name + '.txt', 'r') as f:
            test_list = f.read().splitlines()
        img_list = train_list + test_list
        img_dir = dataset_dir + '/' + dataset_name + '/images/'
        mean_list = []
        std_list = []
        for img_pth in img_list:
            try:
                img = Image.open((img_dir + img_pth).replace('//', '/') + '.png').convert('I')
            except:
                try:
                    img = Image.open((img_dir + img_pth).replace('//', '/') + '.jpg').convert('I')
                except:
                    img = Image.open((img_dir + img_pth).replace('//', '/') + '.bmp').convert('I')
            img = np.array(img, dtype=np.float32)
            mean_list.append(img.mean())
            std_list.append(img.std())
        img_norm_cfg = dict(mean=float(np.array(mean_list).mean()), std=float(np.array(std_list).mean()))
    return img_norm_cfg



class augumentation(object):
    def __call__(self, input, target):
        if random.random() < 0.5:  # 水平反转
            input = input[::-1, :]
            target = target[::-1, :]
        if random.random() < 0.5:  # 垂直反转
            input = input[:, ::-1]
            target = target[:, ::-1]
        if random.random() < 0.5:  # 转置反转
            input = input.transpose(1, 0)
            target = target.transpose(1, 0)
        return input, target