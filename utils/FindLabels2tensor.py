from rich import print
import matplotlib.pyplot as plt
import torch
import random

"""
处理标签图
"""

def image2tensor(image):
    """
    读取标准图，将其转换为张量矩阵
    """
    img = plt.imread(image) #读取图片
    # imgtensor = transforms.ToTensor()(img) #将图片转为张量(c*h*w)
    #踩坑：plt.imread读取.bpm图片返回的是未经过归一化的值，读取.png图片返回的是经过归一化的值！
    imgtensor = torch.tensor(img).permute(2,0,1).contiguous()/255.0 #此处不能直接使用reshape或者view或者ToTensor，会导致位置信息变化，原因未知
    return imgtensor

# print(image2tensor(imagepath))

def get_labels(image):
    """
    读取标准图，将其转换为像素矩阵，得到标签，包含颜色空间，个数信息
    输入：标准图
    输出：特征标签池[类别索引，颜色空间，每种颜色个数(即每类标注数据个数，白色表示未标注数据)]，颜色空间，每个像素对应的特征类别索引
    """
    imgtensor = image2tensor(image) #图片转为张量矩阵(c*h*w)
    imgtensor = torch.flatten(imgtensor,1) #将张量按行展开(c*(h*w))
    #按列挑出tensor中的独立不重复元素，并统计原始张量中每个独立元素的个数
    #即可得到颜色空间(c*颜色个数)，及每种颜色个数(1*颜色个数)
    color_pool, labels, numeverycolor = torch.unique(imgtensor, return_inverse=True, return_counts=True, dim=1) 
    color_pool = torch.t(color_pool) #转置将形状变为(颜色个数*c)这样每行表示一种颜色
    # numeverycolor = numeverycolor.reshape(-1,1) #将个数变为列向量
    # ind = torch.arange(color_pool.shape[0]).reshape((-1, 1)) #类别索引
    # label_pool = torch.cat([ind, color_pool, numeverycolor], dim=1) #将个数添加到颜色空间的最后一列得到特征池
    return color_pool, labels#, numeverycolor

def image2labels(image):
    """
    将标准图每个像素转换为对应的标签，得到标签矩阵，未标注数据位置集合，全部标注数据位置集合
    输入：标准图
    输出：标签矩阵
    """
    color_pool, labels = get_labels(image)
    imgtensor = image2tensor(image) #图像转为像素矩阵
    c, h ,w = imgtensor.shape #获得张量形状
    # print(c,h,w)
    labels = labels.view(h, w).contiguous() #将一维索引变为和图片形状相同的二维张量
    # imglabels = torch.zeros([h, w, 5]) #创建用于存放标签矩阵的0矩阵
    unlabeledSet = [] #未标注数据位置集合
    labeledSet = [[] for _ in range(color_pool.shape[0]-1)] #全部标注数据位置集合，索引代表类别
    allpixSet = [] #所有像素的位置信息，用于预测
    for i in range(h):
        for j in range(w): #遍历全部像素
            # imglabels[i][j] = label_pool[indimgincolor[i][j]] #按照每个像素对应的特征类别索引重建标签矩阵
            #未标注数据位置集合，全部标注数据位置集合[按类别索引放置]
            if color_pool[labels[i][j]].equal(color_pool[-1]): #若是白色则为未标注数据，将其位置添加到集合中
            # if color_pool[labels[i][j]].equal(color_pool[0]):  # 有些数据集黑色为未标注数据，将其位置添加到集合中
                unlabeledSet.append([i, j])
            else: #否则将标注数据按类别添加到标注数据集合中
                for c in range(color_pool.shape[0]-1):
                    if labels[i][j] == c:
                        labeledSet[c].append([i, j])
            allpixSet.append([i,j])
    return unlabeledSet, labeledSet, allpixSet


def data_split(labeledSet, num):
    """
    划分训练集,按每类多少个或者每类多少比例
    """
    trainSet = [] #存放训练数据
    # testSet = [] #存放测试数据
    for ind in labeledSet:
        # numtrain = int(len(ind) * rate) #用于训练的标注数据的比例个数
        numtrain = num #进行5折交叉验证时训练数据（300*类别数*0.8）
        indcp = ind #复制一份，防止后续打乱操作将原始列表顺序打乱
        random.shuffle(indcp) #将位置进行随机打乱
        if numtrain > len(ind):
            trainSet.append(indcp)
        else:
            trainSet.append(indcp[0:numtrain]) #ind类添加到用于训练的数据集
        # testSet.append(ind[numtrain:-1])
    # print(len(trainSet[1])/len(labeledSet[1]))
    return trainSet #, testSet

if __name__ == '__main__': #用于测试当前文件，不参与调用
    # get_labels(imagepath)
    # imagepath = 'F:\\Database\\20221013-数据T矩阵\\AIRSAR_San_Francisco_bay1380-1800_LEE\\standard image\\标准图.bmp'#0.0007 #0.0073
    imagepath = 'F:\\Database\\20221013-数据T矩阵\\farm1024-750_LEE\\standard image\\标准图.bmp' #0.0002 #0.0022
    # imagepath = 'F:\\Database\\20221013-数据T矩阵\\ESAR_Oberpfaffenhofen1200-1300_LEE\\standard image\\标准图.bmp'#0.0009 #0.0088
    # img = image2tensor(imagepath)
    # print(img)
    color_pool, labels = get_labels(imagepath)
    print(color_pool)
    # print(sum(a[2][0:-1])) 
    #将标准图转换为类别索引矩阵
    labels = labels.view(750, 1024).contiguous()
    import scipy.io as io
    labels = labels.cpu().detach().numpy()
    io.savemat('Farm_W.mat', {'labels': labels})

#Farm 每类标注数据个数:
# [[600288], #未标注数据
# [ 13232],
# [ 18044],
# [ 10181],
# [  7058],
# [  9582],
# [  7595],
# [  5109],
# [ 10033],
# [ 11159],
# [ 22241],
# [  6338],
# [ 13863],
# [ 16386],
# [   735],
# [ 16156]]) #标注数据共167712
# [[0.0000, 0.0000, 0.0000],
# [0.0000, 0.0000, 1.0000],
# [0.0000, 0.5137, 0.2902],
# [0.0000, 0.9882, 1.0000],
# [0.0000, 1.0000, 0.0000],
# [0.3529, 0.0431, 1.0000],
# [0.5020, 0.0000, 0.0000],
# [0.6706, 0.5412, 0.3137],
# [0.7176, 0.0000, 1.0000],
# [0.7490, 0.7490, 1.0000],
# [0.7490, 1.0000, 0.7490],
# [1.0000, 0.0000, 0.0000],
# [1.0000, 0.5020, 0.0000],
# [1.0000, 0.7137, 0.8980],
# [1.0000, 0.8510, 0.6157],
# [1.0000, 1.0000, 0.0000]]

#旧金山
# tensor([[0., 0., 1.],
#         [0., 1., 0.],
#         [1., 0., 0.],
#         [1., 0., 1.],
#         [1., 1., 0.],
#         [1., 1., 1.]])
# tensor([[852078],
#         [237237],
#         [282975],
#         [ 80616],
#         [351181],
#         [679913]]) #标注数据共1804087







