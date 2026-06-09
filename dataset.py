import os
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import random

class CODDataset(Dataset):
    def __init__(self, root_dir, mode='train', image_size=352, return_meta=False):
        self.mode = mode
        self.image_size = image_size
        self.return_meta = return_meta
        
        # 规范化目录结构
        self.image_root = os.path.join(root_dir, 'Imgs')
        self.gt_root = os.path.join(root_dir, 'GT')
        self.depth_root = os.path.join(root_dir, 'Depth')
        
        self.image_list = sorted([f for f in os.listdir(self.image_root) if f.endswith(('.jpg', '.png'))])
        
        # 定义基础 Transform
        self.img_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        self.mask_transform = transforms.Compose([
            transforms.Resize((image_size, image_size), interpolation=Image.NEAREST),
            transforms.ToTensor()
        ])
        
        self.depth_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor()
        ])

    def __getitem__(self, index):
        img_name = self.image_list[index]
        name_base = os.path.splitext(img_name)[0]
        
        image = Image.open(os.path.join(self.image_root, img_name)).convert('RGB')
        
        if self.return_meta:
            w, h = image.size
            orig_shape = (h, w)

        # 兼容 .png 和 .jpg 后缀
        gt_path = os.path.join(self.gt_root, name_base + '.png')
        if not os.path.exists(gt_path): gt_path = os.path.join(self.gt_root, name_base + '.jpg')
        gt = Image.open(gt_path).convert('L') if os.path.exists(gt_path) else Image.new('L', image.size)

        depth_path = os.path.join(self.depth_root, name_base + '.png')
        if not os.path.exists(depth_path): depth_path = os.path.join(self.depth_root, name_base + '.jpg')
        depth = Image.open(depth_path).convert('L') if os.path.exists(depth_path) else Image.new('L', image.size)

        # 数据增强策略
        if self.mode == 'train':
            if random.random() < 0.5:
                image = image.transpose(Image.FLIP_LEFT_RIGHT)
                gt = gt.transpose(Image.FLIP_LEFT_RIGHT)
                depth = depth.transpose(Image.FLIP_LEFT_RIGHT)
            
            if random.random() < 0.5:
                image = image.transpose(Image.FLIP_TOP_BOTTOM)
                gt = gt.transpose(Image.FLIP_TOP_BOTTOM)
                depth = depth.transpose(Image.FLIP_TOP_BOTTOM)

            if random.random() < 0.3:
                image = image.transpose(Image.ROTATE_90)
                gt = gt.transpose(Image.ROTATE_90)
                depth = depth.transpose(Image.ROTATE_90)
        
        image = self.img_transform(image)
        gt = self.mask_transform(gt)
        depth = self.depth_transform(depth)
        
        # ⚠️ 关键修改：将返回顺序调整为 image, depth, gt，以严格匹配 train.py 的解包顺序
        if self.return_meta:
            return image, depth, gt, torch.tensor(orig_shape), name_base
        else:
            return image, depth, gt

    def __len__(self):
        return len(self.image_list)

# ================= 新增：供 train.py 调用的 DataLoader 工厂函数 =================
def get_loader(root_dir, batchsize, trainsize, is_train=True, num_workers=4):
    """
    包装 Dataset 并返回 DataLoader
    """
    mode = 'train' if is_train else 'test'
    dataset = CODDataset(root_dir=root_dir, mode=mode, image_size=trainsize, return_meta=False)
    
    data_loader = DataLoader(
        dataset=dataset,
        batch_size=batchsize,
        shuffle=is_train,
        num_workers=num_workers,
        pin_memory=True
    )
    return data_loader