import os
import numpy as np
from rich import print
import torch
from pylab import *


def all_path(dirname):
    '''
    将T3矩阵所在的文件夹中所有.bin文件的路径都添加到同一个列表中
    '''
    binlist = []#所有的文件路径
    for maindir, subdir, file_name_list in os.walk(dirname):
        for filename in file_name_list:
             if filename in [
                 'T11.bin','T22.bin','T33.bin',
                 'T12_real.bin','T12_imag.bin',
                 'T13_real.bin','T13_imag.bin',
                 'T23_real.bin','T23_imag.bin'
             ]:
                 apath = os.path.join(maindir, filename)  # 合并成一个完整路径
                 binlist.append(apath)
    # print(binlist)
    return binlist

def readbin(datapath):
    '''读取二进制bin文件'''
    # T3 = np.zeros([row,col], dtype=float)
    # T3 = torch.zeros(row,col)
    T3 = []
    binlist = all_path(datapath)
    for bin in binlist:
        with open(bin, "rb") as f:  
            tem = np.fromfile(f, dtype=float32)#必须指定数据格式为32位浮点数才能正确读出
            # tem = (tem-np.mean(tem)) / np.std(tem,dtype=np.float64)
            T3.append(tem)
    T3 = np.array(T3) #list->array
    T3 = torch.Tensor(T3) #array->tensor
    return T3

if __name__ == '__main__':
    b = 'F:\\Database\\20221013-数据T矩阵\\AIRSAR_San_Francisco_bay1380-1800_LEE\\T3'
    T3 = readbin(b)
    print(T3)


















