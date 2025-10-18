import torch
import torch.nn as nn
import torchvision.models as models


class VisualExtractor(nn.Module):
    def __init__(self, args):
        super(VisualExtractor, self).__init__()
        self.visual_extractor = args.visual_extractor  #从参数args中获取visual_extractor的值，并将其保存到类的实例变量self.visual_extractor中。
        self.pretrained = args.visual_extractor_pretrained
        model = getattr(models, self.visual_extractor)(pretrained=self.pretrained) #根据self.visual_extractor的值从models模块中获取对应的模型，并用pretrained=self.pretrained参数进行实例化

        modules = list(model.children())[:-2]  #获取模型的所有子模块，将最后两个子模块（最后的全局平均池化层和分类器）排除在外，并将剩余的子模块保存到modules列表中
        self.model = nn.Sequential(*modules)  #使用剩余的子模块构建一个nn.Sequential模型，并将其保存到类的实例变量self.model中。这样做可以将输入图像传递给这些子模块进行特征提取。
        
        self.avg_fnt = torch.nn.AvgPool2d(kernel_size=7, stride=1, padding=0)  #创建一个平均池化层，用于对特征图进行平均池化。池化窗口的大小为7x7

    def forward(self, images):
        patch_feats = self.model(images)  # 将输入图像传递给模型的子模块进行特征提取，得到特征图patch_feats
        avg_feats = self.avg_fnt(patch_feats).squeeze().reshape(-1, patch_feats.size(1))  #对特征图进行平均池化操作，并将结果进行压缩和重新形状变换，得到全局平均特征avg_feats
        batch_size, feat_size, _, _ = patch_feats.shape   #获取特征图patch_feats的形状信息，其中batch_size表示批量大小，feat_size表示特征大小。
        patch_feats = patch_feats.reshape(batch_size, feat_size, -1).permute(0, 2, 1)  #特征图patch_feats进行形状变换，使得每个像素位置的特征都成为一个独立的通道，即将特征图的宽和高维度合并到通道维度上。
        return patch_feats, avg_feats
