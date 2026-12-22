import torch
from rich import print
import torchvision.transforms.functional as F
import torch.utils.data
import numpy as np

def getpatches(data, location, size, is_train=True, k_fold=True):
    """
    提取像素邻域
    输入：待处理数据，像素位置，领域大小
    输出：提取的邻域集合，对应的类别/全部像素的邻域集合
    """
    patches = [] 
    labels = []
    #先为原始数据所有维度补0，对四边填充，防止提取边缘位置时越界
    data = F.pad(data, padding=[size//2,size//2,size//2,size//2], padding_mode="constant")
    if is_train:
        for i in range(len(location)):
            for l in location[i]:
                x=l[0]+size//2
                y=l[1]+size//2 #补0后原始数据的位置也相应发生了改变，因此也要变化
                #对填充后的数据的所有维度同时切片提取邻域
                half = size // 2
                patch = data[:, x - half: x - half + size, y - half: y - half + size]
                # patches.append(patch.numpy())
                patches.append(patch)
                labels.append(i) #把每个patch对应的类别加入列表
        #转换为tensor
        patches = torch.stack(patches, dim=0)
        labels = torch.tensor(labels)
        #将划分后的数据进行打乱（对tensor直接进行打乱操作，会导致里面的数据出现重复复制的问题）
        #先转为np数组
        # patches = np.array(patches)
        # labels = np.array(labels)
        # #获取乱序索引，根据索引同时打乱数据和标签
        # shuffle_ix = np.random.permutation(np.arange(len(patches)))
        # patches = patches[shuffle_ix,...]
        # labels = labels[shuffle_ix]
        # #再将打乱后的数据转为tensor
        # # patches = torch.stack(patches, dim=0) #将包含tensor的列表转为tensor
        # patches = torch.from_numpy(patches)
        # labels = torch.from_numpy(labels)
        # # labels = labels.to(torch.int64)
        return patches, labels  
    else: #对全部像素取邻域用于预测
        for l in location:
            x=l[0]+size//2
            y=l[1]+size//2 #补0后原始数据的位置也相应发生了改变，因此也要变化
            #对填充后的数据的所有维度同时切片提取邻域
            half = size // 2
            patch = data[:, x - half: x - half + size, y - half: y - half + size]
            patches.append(patch)
        patches = torch.stack(patches, dim=0) #将包含tensor的列表转为tensor
        return patches





