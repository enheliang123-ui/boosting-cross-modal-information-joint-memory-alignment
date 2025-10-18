import numpy as np
import torch
import torch.nn as nn

from modules.encoder_decoder6 import EncoderDecoder
from modules.visual_extractor import VisualExtractor


class XProNet(nn.Module):
    def __init__(self, args, tokenizer, mode = 'train'):
        super(XProNet, self).__init__()
        self.args = args
        self.tokenizer = tokenizer
        self.visual_extractor = VisualExtractor(args)# # 将 VisualExtractor 实例化，而不是将其设为字符串
        self.encoder_decoder = EncoderDecoder(args, tokenizer, mode = mode)
        if args.dataset_name == 'iu_xray':
           self.forward = self.forward_iu_xray
        else:
           self.forward = self.forward_mimic_cxr

    def __str__(self):
        model_parameters = filter(lambda p: p.requires_grad, self.parameters())
        params = sum([np.prod(p.size()) for p in model_parameters])
        return super().__str__() + '\nTrainable parameters: {}'.format(params)



    def forward_iu_xray(self, images, targets=None, labels=None, mode='train', update_opts={}):
            att_feats_0, fc_feats_0 = self.visual_extractor(images[:, 0])  #对输入图像images的第一个通道进行特征提取，得到注意力特征att_feats_0和全连接特征fc_feats_0。
            att_feats_1, fc_feats_1 = self.visual_extractor(images[:, 1])   #输入图像images的第二个通道进行特征提取，得到注意力特征att_feats_1和全连接特征fc_feats_1。

            fc_feats = torch.cat((fc_feats_0, fc_feats_1), dim=1)  #将两个通道的全连接特征在维度1上进行拼接
            att_feats = torch.cat((att_feats_0, att_feats_1), dim=1)  #将两个通道的注意力特征在维度1上进行拼接
            if mode == 'train':  #检查mode是否为'train'，进入训练模式
                output = self.encoder_decoder(fc_feats, att_feats, targets, labels = labels, mode='forward')  #调用encoder_decoder模型的forward方法，传入全连接特征fc_feats、注意力特征att_feats、目标值targets和标签labels，执行前向传播得到输出output。
                return output
            elif mode == 'sample':  #检查mode是否为'sample'，进入采样模式。
                output, output_probs = self.encoder_decoder(fc_feats, att_feats, labels = labels, mode='sample', update_opts=update_opts)  #调用encoder_decoder模型的forward方法，传入全连接特征fc_feats、注意力特征att_feats和标签labels，执行采样操作得到输出output和输出概率output_probs。
                return output, output_probs
            else:
                raise ValueError

    def forward_mimic_cxr(self, images, targets=None, labels=None, mode='train', update_opts={}):
            att_feats, fc_feats = self.visual_extractor(images)  #对输入图像images进行特征提取，得到注意力特征att_feats和全连接特征fc_feats。
            if mode == 'train':
                output = self.encoder_decoder(fc_feats, att_feats, targets, labels=labels, mode='forward')
                return output
            elif mode == 'sample':
                output, output_probs = self.encoder_decoder(fc_feats, att_feats, labels=labels, mode='sample', update_opts=update_opts)
                return output, output_probs
            else:
                raise ValueError
