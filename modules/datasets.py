
import json
import os

import torch
from PIL import Image
from torch.utils.data import Dataset
import pickle
import numpy as np


class BaseDataset(Dataset):
    def __init__(self, args, tokenizer, split, transform=None):
        self.image_dir = args.image_dir
        self.ann_path = args.ann_path
        self.max_seq_length = args.max_seq_length
        self.split = split
        self.tokenizer = tokenizer
        self.transform = transform
        self.ann = json.loads(open(self.ann_path, 'r').read())
        self.examples = self.ann[self.split]
        with open(args.label_path, 'rb') as f:
            self.labels = pickle.load(f)

        for i in range(len(self.examples)):
            self.examples[i]['ids'] = tokenizer(self.examples[i]['report'])[:self.max_seq_length]
            self.examples[i]['mask'] = [1] * len(self.examples[i]['ids'])

    def __len__(self):
        return len(self.examples)


class IuxrayMultiImageDataset(BaseDataset):
    def __getitem__(self, idx):
        example = self.examples[idx]
        image_id = example['id']
        image_paths = example['image_path']  # 假设这是一个列表

        # 初始化图像列表
        images = []

        # 处理第一个图像
        img_path_1 = os.path.join(self.image_dir, image_paths[0])
        if os.path.exists(img_path_1):
            try:
                image_1 = Image.open(img_path_1).convert('RGB')
                if self.transform is not None:
                    image_1 = self.transform(image_1)
            except Exception as e:
                print(f"警告：无法打开图像 {img_path_1}，错误：{e}")
                # 使用默认图像（例如黑色图像）或其他处理方式
                image_1 = Image.new('RGB', (224, 224), color=(0, 0, 0))
                if self.transform is not None:
                    image_1 = self.transform(image_1)
        else:
            print(f"警告：图像文件不存在：{img_path_1}")
            image_1 = Image.new('RGB', (224, 224), color=(0, 0, 0))
            if self.transform is not None:
                image_1 = self.transform(image_1)

        images.append(image_1)

        # 处理第二个图像（如果存在）
        if len(image_paths) > 1:
            img_path_2 = os.path.join(self.image_dir, image_paths[1])
            if os.path.exists(img_path_2):
                try:
                    image_2 = Image.open(img_path_2).convert('RGB')
                    if self.transform is not None:
                        image_2 = self.transform(image_2)
                except Exception as e:
                    print(f"警告：无法打开图像 {img_path_2}，错误：{e}")
                    image_2 = Image.new('RGB', (224, 224), color=(0, 0, 0))
                    if self.transform is not None:
                        image_2 = self.transform(image_2)
            else:
                print(f"警告：图像文件不存在：{img_path_2}")
                image_2 = Image.new('RGB', (224, 224), color=(0, 0, 0))
                if self.transform is not None:
                    image_2 = self.transform(image_2)
            images.append(image_2)
        else:
            # 如果只有一个图像，可以选择重复第一个图像或使用默认图像
            print(f"警告：索引 {idx} 只有一个图像路径。")
            image_2 = Image.new('RGB', (224, 224), color=(0, 0, 0))
            if self.transform is not None:
                image_2 = self.transform(image_2)
            images.append(image_2)

        # 将图像堆叠成一个张量
        image = torch.stack(images, 0)  # 形状为 (2, C, H, W)

        # 处理标签
        array = image_id.split('-')
        if len(array) < 2:
            print(f"警告：图像ID格式不正确：{image_id}")
            modified_id = image_id  # 或者其他处理方式
        else:
            modified_id = array[0] + '-' + array[1]

        if modified_id in self.labels:
            label = torch.FloatTensor(self.labels[modified_id])
        else:
            print(f"警告：标签不存在于 labels 字典中：{modified_id}")
            label = torch.zeros(len(self.labels[next(iter(self.labels))]))  # 使用全零向量或其他默认值

        # 处理报告
        report_ids = example['ids']
        report_masks = example['mask']
        seq_length = len(report_ids)

        sample = (image_id, image, report_ids, report_masks, seq_length, label)
        return sample

class MimiccxrSingleImageDataset(BaseDataset):
    def __getitem__(self, idx):
        example = self.examples[idx]
        image_id = example['id']
        image_path = example['image_path']
        image = Image.open(os.path.join(self.image_dir, image_path[0])).convert('RGB')
        image_id = os.path.join(self.image_dir, image_path[0])
        label = torch.FloatTensor(self.labels[example['id']])
        if self.transform is not None:
            image = self.transform(image)
        report_ids = example['ids']
        report_masks = example['mask']
        seq_length = len(report_ids)
        sample = (image_id, image, report_ids, report_masks, seq_length, label)
        return sample