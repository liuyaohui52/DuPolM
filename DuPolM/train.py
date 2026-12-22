import os
import json
import argparse
import torch
import torch.utils.data
from tqdm import tqdm
import time
import scipy.io
import numpy as np
import math
from d2l import torch as d2l
from rich import print
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torchmetrics import Accuracy, CohenKappa, MetricCollection
import re
from utils.FindLabels2tensor import data_split
from utils.getpatches import getpatches
from utils.Readbin import readbin
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset
from mynet import DuPolM
from resnet import resnet56
from CCT import CCT
from MCPT import MPViT
from ViT1 import vit_for_PolSAR
from vim import vim_tiny_patch1_15
from rsmamba import get_rsmamba
from vssd import get_vssd

# ---------------- 命令行参数 ----------------
_parser = argparse.ArgumentParser(description='DuPolM training and evaluation')
_parser.add_argument('--data_root', type=str, required=True,
                     help='Root directory containing PolSAR dataset folders')
_parser.add_argument('--output_root', type=str, default='./outputs')
_parser.add_argument('--dataset', type=str, default='Oberpfaffenhofen',
                     choices=['Farm', 'SF1380', 'SF900', 'Oberpfaffenhofen'])
_parser.add_argument('--model', type=str, default='DuPolM',
                     choices=['DuPolM', 'ResNet', 'CCT', 'ViT', 'MCPT', 'Vim', 'RSMamba', 'VSSD'])
_parser.add_argument('--ablation', type=str, default='T5',
                     choices=['T0', 'T1', 'T2', 'T3', 'T4', 'T5'])
_parser.add_argument('--epochs', type=int, default=50)
_parser.add_argument('--lr', type=float, default=3e-4)
_parser.add_argument('--weight_decay', type=float, default=0.01)
_parser.add_argument('--batch_size', type=int, default=128)
_parser.add_argument('--k_folds', type=int, default=5)
args = _parser.parse_args()

def format_params(num):
    if num >= 1e6:
        return f"{num/1e6:.2f}M"
    elif num >= 1e3:
        return f"{num/1e3:.2f}K"
    else:
        return str(num)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

GLOBAL_WINDOW_SIZE = 15
CURRENT_DEPTH = 3
CURRENT_D_STATE = 8
CURRENT_SAMPLES_PER_CLASS = 100

DATASET_META = {
    "SF1380": {
        "datapath": os.path.join(args.data_root, 'AIRSAR_San_Francisco_bay1380-1800_LEE/T3'),
        "labelpath": os.path.join(args.data_root, 'AIRSAR_San_Francisco_bay1380-1800_LEE/standard image/San_Francisco_W.mat'),
        "size": (1800, 1380),
        "classes": 5,
        "colors": torch.tensor([[0., 0., 1.], [0., 1., 0.], [1., 0., 0.], [1., 0., 1.], [1., 1., 0.]]),
        "outputpath": os.path.join(args.output_root, 'SF1380'),
    },
    "Farm": {
        "datapath": os.path.join(args.data_root, 'farm1024-750_LEE/T3'),
        "labelpath": os.path.join(args.data_root, 'farm1024-750_LEE/standard image/Farm_W.mat'),
        "size": (750, 1024),
        "classes": 15,
        "colors": torch.tensor([[0.0000, 0.0000, 1.0000], [0.0000, 0.5137, 0.2902], [0.0000, 0.9882, 1.0000],
                                [0.0000, 1.0000, 0.0000], [0.3529, 0.0431, 1.0000], [0.5020, 0.0000, 0.0000],
                                [0.6706, 0.5412, 0.3137], [0.7176, 0.0000, 1.0000], [0.7490, 0.7490, 1.0000],
                                [0.7490, 1.0000, 0.7490], [1.0000, 0.0000, 0.0000], [1.0000, 0.5020, 0.0000],
                                [1.0000, 0.7137, 0.8980], [1.0000, 0.8510, 0.6157], [1.0000, 1.0000, 0.0000]]),
        "outputpath": os.path.join(args.output_root, 'Farm'),
    },
    "Oberpfaffenhofen": {
        "datapath": os.path.join(args.data_root, 'ESAR_Oberpfaffenhofen1200-1300_LEE/T3'),
        "labelpath": os.path.join(args.data_root, 'ESAR_Oberpfaffenhofen1200-1300_LEE/standard image/Oberpfaffenhofen_W.mat'),
        "size": (1300, 1200),
        "classes": 3,
        "colors": torch.tensor([[0., 1., 0.], [1., 0., 0.], [1., 1., 0.]]),
        "outputpath": os.path.join(args.output_root, 'Oberpfaffenhofen'),
    },
    "SF900": {
        "datapath": os.path.join(args.data_root, 'AIRSAR_San_Francisco_bay900-1024_LEE/T3'),
        "labelpath": os.path.join(args.data_root, 'AIRSAR_San_Francisco_bay900-1024_LEE/standard image/AIRSAR_SF_W.mat'),
        "size": (900, 1024),
        "classes": 5,
        "colors": torch.tensor([[0.0000, 0.0000, 1.0000], [0.0000, 1.0000, 0.0000], [0.0000, 1.0000, 1.0000],
                                [1.0000, 0.0000, 0.0000], [1.0000, 1.0000, 0.0000]]),
        "outputpath": os.path.join(args.output_root, 'SF900'),
    }
}

DATASET_SPECIFIC_CONFIG = {
    'Farm': {'dropout': 0.2, 'emb_dropout': 0.2, 'early_stop_patience': 30},
    'Oberpfaffenhofen': {'dropout': 0.2, 'emb_dropout': 0.2, 'early_stop_patience': 30},
    'SF1380': {'dropout': 0.2, 'emb_dropout': 0.2, 'early_stop_patience': 30},
    'SF900': {'dropout': 0.12, 'emb_dropout': 0.12, 'early_stop_patience': 30}
}

ABLATION_ABD = {
    'T0': {'use_ms': False, 'use_lagpe': False, 'use_eocg': False, 'use_sgarr': False},
    'T1': {'use_ms': True,  'use_lagpe': False, 'use_eocg': False, 'use_sgarr': False},
    'T2': {'use_ms': False, 'use_lagpe': True,  'use_eocg': False, 'use_sgarr': False},
    'T3': {'use_ms': True,  'use_lagpe': True,  'use_eocg': False, 'use_sgarr': False},
    'T4': {'use_ms': True,  'use_lagpe': True,  'use_eocg': True,  'use_sgarr': False},
    'T5': {'use_ms': True,  'use_lagpe': True,  'use_eocg': True,  'use_sgarr': True},
}

SAMPLES_PER_CLASS = {'Farm': 100, 'SF1380': 300, 'Oberpfaffenhofen': 5000, 'SF900': 900}
CURRENT_ABLATION_KEY = args.ablation


def compute_polarimetric_features(t3):
    eps = 1e-12
    H, W = t3.shape[1], t3.shape[2]
    t11 = t3[0].reshape(-1)
    t22 = t3[1].reshape(-1)
    t33 = t3[2].reshape(-1)
    t12_real = t3[3].reshape(-1); t12_imag = t3[4].reshape(-1)
    t13_real = t3[5].reshape(-1); t13_imag = t3[6].reshape(-1)
    t23_real = t3[7].reshape(-1); t23_imag = t3[8].reshape(-1)
    t12 = t12_real + 1j * t12_imag
    t13 = t13_real + 1j * t13_imag
    t23 = t23_real + 1j * t23_imag
    mat = torch.stack([
        torch.stack([t11, t12, t13], dim=1),
        torch.stack([t12.conj(), t22, t23], dim=1),
        torch.stack([t13.conj(), t23.conj(), t33], dim=1)
    ], dim=1)
    try:
        eigvals, eigvecs = torch.linalg.eigh(mat)
    except RuntimeError:
        span = t11 + t22 + t33
        return torch.stack([
            span.reshape(H, W),
            torch.zeros(H, W, dtype=torch.float32, device=t3.device),
            torch.zeros(H, W, dtype=torch.float32, device=t3.device),
            torch.zeros(H, W, dtype=torch.float32, device=t3.device)
        ], dim=0)
    eigvals = eigvals.flip(dims=[1]).clamp(min=0.0)
    span = t11 + t22 + t33
    sum_eig = eigvals.sum(dim=1, keepdim=True).clamp(min=eps)
    p = (eigvals / sum_eig).clamp(min=eps, max=1.0)
    H_entropy = -(p * torch.log(p)).sum(dim=1) / math.log(3)
    H_entropy = torch.clamp(H_entropy, 0.0, 1.0)
    A = (eigvals[:, 0] - eigvals[:, 1]) / (eigvals[:, 0] + eigvals[:, 1] + eps)
    A = torch.clamp(A, 0.0, 1.0)
    v1 = eigvecs[:, :, 2]
    alpha = torch.acos(torch.abs(v1[:, 0]).clamp(min=0.0, max=1.0))
    alpha = torch.clamp(alpha, 0.0, math.pi / 2)
    return torch.stack([span.reshape(H, W), H_entropy.reshape(H, W),
                        A.reshape(H, W), alpha.reshape(H, W)], dim=0)


def data_processing(dataset_name, window_size=GLOBAL_WINDOW_SIZE):
    label_path = DATASET_META[dataset_name]['labelpath']
    h, w = DATASET_META[dataset_name]['size']
    classes = DATASET_META[dataset_name]['classes']
    labels = scipy.io.loadmat(label_path)['labels']
    labeledSet = [[] for _ in range(classes)]
    for i in range(h):
        for j in range(w):
            if labels[i][j] != classes:
                labeledSet[labels[i][j]].append([i, j])

    n_samples = SAMPLES_PER_CLASS.get(dataset_name, 500)
    trainSet = data_split(labeledSet, n_samples)

    train_positions_set = set()
    for class_list in trainSet:
        for pos in class_list:
            train_positions_set.add(tuple(pos))
    print(f"训练集样本数: {sum(len(lst) for lst in trainSet)} (每类配额={n_samples})")

    rawData = readbin(DATASET_META[dataset_name]['datapath'])
    rawData_reshaped = rawData.reshape(9, h, w)

    ab_cfg = ABLATION_ABD.get(CURRENT_ABLATION_KEY, ABLATION_ABD['T0'])
    use_lagpe = ab_cfg.get('use_lagpe', False)

    physData = None
    if use_lagpe:
        print("  计算 LAGPE 物理先验特征 (Span / H_pol / A / alpha_pol)...")
        physData = compute_polarimetric_features(rawData_reshaped.cpu()).to(rawData.device)
        mean_p = physData.mean(dim=(1, 2), keepdim=True)
        std_p = physData.std(dim=(1, 2), keepdim=True).clamp(min=1e-6)
        physData = (physData - mean_p) / std_p

    mean = torch.mean(rawData_reshaped, dim=(1, 2), keepdim=True)
    std = torch.std(rawData_reshaped, dim=(1, 2), keepdim=True).clamp(min=1e-6)
    t3Data = (rawData_reshaped - mean) / std

    train_data_t3, train_labels = getpatches(t3Data, trainSet, window_size)
    train_data_phys = None
    if use_lagpe:
        train_data_phys, _ = getpatches(physData, trainSet, window_size)

    all_positions = []
    all_labels_flat = []
    for cls_idx, pos_list in enumerate(labeledSet):
        for pos in pos_list:
            if tuple(pos) not in train_positions_set:
                all_positions.append(pos)
                all_labels_flat.append(cls_idx)
    print(f"全局测试集(剔除训练后)样本数: {len(all_positions)}")
    all_positions_tensor = torch.tensor(all_positions, dtype=torch.long)
    all_labels_tensor = torch.tensor(all_labels_flat, dtype=torch.long)

    return train_data_t3, train_labels, train_data_phys, all_positions_tensor, all_labels_tensor, t3Data, physData


def get_net(num_classes, dataset_name, model_type='DuPolM', window_size=GLOBAL_WINDOW_SIZE):
    config = DATASET_SPECIFIC_CONFIG.get(dataset_name, {'dropout': 0.1, 'emb_dropout': 0.1})
    ab_cfg = ABLATION_ABD.get(CURRENT_ABLATION_KEY, ABLATION_ABD['T0'])
    use_ms = ab_cfg['use_ms']
    use_eocg = ab_cfg['use_eocg']
    use_lagpe = ab_cfg['use_lagpe']
    use_sgarr = ab_cfg.get('use_sgarr', False)
    in_channels_for_baselines = 13 if use_lagpe else 9

    if model_type == 'DuPolM':
        single_kernel = 3 if not use_ms else 7
        net = DuPolM(
            num_classes=num_classes, dim=128, depth=CURRENT_DEPTH,
            d_state=CURRENT_D_STATE, d_conv=3, expand=1,
            dropout=config.get('dropout', 0.1),
            use_ms=use_ms, use_eocg=use_eocg, use_lagpe=use_lagpe,
            use_sgarr=use_sgarr, window_size=window_size,
            single_kernel=single_kernel, in_channels=9
        )
    elif model_type == 'ResNet':
        net = resnet56(num_classes)
    elif model_type == 'CCT':
        net = CCT(img_size=window_size, n_input_channels=in_channels_for_baselines,
                  embedding_dim=81, n_conv_layers=1, kernel_size=5, stride=2,
                  padding=3, pooling_kernel_size=3, pooling_stride=2, pooling_padding=1,
                  num_layers=3, num_heads=3, mlp_ratio=3., num_classes=num_classes,
                  positional_embedding='none')
    elif model_type == 'MCPT':
        net = MPViT(image_size=window_size, kernel_size=(3, 5, 7), stride=3,
                    pooling_kernel_size=3, pooling_stride=1, pooling_padding=0,
                    num_classes=num_classes, embedding_dim=225, depth=3, heads=4,
                    mlp_dim=225 * 4, pool='mean', num_parallel_branches=2,
                    n_input_channels=in_channels_for_baselines, dim_head=75,
                    dropout=config.get('dropout', 0.1), emb_dropout=config.get('emb_dropout', 0.1))
    elif model_type == 'ViT':
        net = vit_for_PolSAR(num_classes, img_size=window_size, in_c=in_channels_for_baselines)
    elif model_type == 'Vim':
        net = vim_tiny_patch1_15(num_classes=num_classes, img_size=window_size,
                                 channels=in_channels_for_baselines)
    elif model_type == 'RSMamba':
        net = get_rsmamba(num_classes=num_classes, img_size=window_size,
                          in_channels=in_channels_for_baselines)
    elif model_type == 'VSSD':
        net = get_vssd(num_classes=num_classes, img_size=window_size,
                       in_chans=in_channels_for_baselines,
                       embed_dim=64, depths=[2, 2, 6, 2], num_heads=[2, 4, 8, 16])
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    return net


def evaluate_accuracy(net, data_iter, num_classes, device=None, is_test=False,
                      model_type='DuPolM', return_details=False,
                      save_tsne=False, tsne_path=None):
    if isinstance(net, torch.nn.Module):
        net.eval()
        if not device:
            device = next(iter(net.parameters())).device
    if is_test:
        test_collection = MetricCollection({
            'OA': Accuracy(task='multiclass', num_classes=num_classes, average='micro').to(device),
            'EA': Accuracy(task='multiclass', num_classes=num_classes, average='none').to(device),
            'Kappa': CohenKappa(task='multiclass', num_classes=num_classes).to(device),
            'AA': Accuracy(task='multiclass', num_classes=num_classes, average='macro').to(device)
        })
        all_features, all_targets, all_preds, all_labels = [], [], [], []
        with torch.no_grad():
            for batch in tqdm(data_iter):
                if len(batch) == 3:
                    X_t3, X_phys, y = batch
                    X_t3, X_phys, y = X_t3.to(device), X_phys.to(device), y.to(device)
                    if model_type == 'DuPolM':
                        y_hat = torch.argmax(net(X_t3, X_phys), dim=1)
                        if save_tsne and hasattr(net, 'sgarr') and hasattr(net.sgarr, 'extracted_features'):
                            all_features.append(net.sgarr.extracted_features)
                    else:
                        y_hat = torch.argmax(net(X_t3), dim=1)
                        if save_tsne and hasattr(net, 'extracted_features'):
                            all_features.append(net.extracted_features)
                else:
                    X_t3, y = batch
                    X_t3, y = X_t3.to(device), y.to(device)
                    if model_type == 'DuPolM':
                        y_hat = torch.argmax(net(X_t3, None), dim=1)
                        if save_tsne and hasattr(net, 'sgarr') and hasattr(net.sgarr, 'extracted_features'):
                            all_features.append(net.sgarr.extracted_features)
                    else:
                        y_hat = torch.argmax(net(X_t3), dim=1)
                        if save_tsne and hasattr(net, 'extracted_features'):
                            all_features.append(net.extracted_features)
                if save_tsne:
                    all_targets.append(y.cpu())
                if return_details:
                    all_preds.append(y_hat.cpu())
                    all_labels.append(y.cpu())
                test_collection.update(y_hat, y)
        if save_tsne and len(all_features) > 0 and tsne_path is not None:
            feats = torch.cat(all_features, dim=0).numpy()
            tgts = torch.cat(all_targets, dim=0).numpy()
            os.makedirs(os.path.dirname(tsne_path), exist_ok=True)
            np.savez(tsne_path, features=feats, targets=tgts)
            print(f"✓ 已保存 t-SNE 特征到 {tsne_path}")
        metrics = test_collection.compute()
        if return_details:
            pred_tensor = torch.cat(all_preds)
            label_tensor = torch.cat(all_labels)
            confusion = torch.zeros(num_classes, num_classes, dtype=torch.long)
            for t, p in zip(label_tensor, pred_tensor):
                confusion[t.item(), p.item()] += 1
            support = confusion.sum(dim=1)
            return (metrics['OA'], metrics['EA'], metrics['AA'], metrics['Kappa'],
                    confusion, support, pred_tensor, label_tensor)
        return metrics['OA'], metrics['EA'], metrics['AA'], metrics['Kappa']
    else:
        valid_OA = Accuracy(task='multiclass', num_classes=num_classes, average='micro').to(device)
        with torch.no_grad():
            for batch in data_iter:
                if len(batch) == 3:
                    X_t3, X_phys, y = batch
                    X_t3, X_phys, y = X_t3.to(device), X_phys.to(device), y.to(device)
                    if model_type == 'DuPolM':
                        valid_OA.update(net(X_t3, X_phys), y)
                    else:
                        valid_OA.update(net(X_t3), y)
                else:
                    X_t3, y = batch
                    X_t3, y = X_t3.to(device), y.to(device)
                    if model_type == 'DuPolM':
                        valid_OA.update(net(X_t3, None), y)
                    else:
                        valid_OA.update(net(X_t3), y)
        return valid_OA.compute()


def train(k, net, dataset_name, foldername, train_iter, valid_iter, num_epochs,
          lr, weight_decay, device, model_type):
    def init_weights(m):
        if type(m) in (nn.Linear, nn.Conv2d):
            nn.init.xavier_uniform_(m.weight)
    if not hasattr(net, 'pretrained_loaded') or not net.pretrained_loaded:
        net.apply(init_weights)
    net.to(device)
    num_classes = DATASET_META[dataset_name]['classes']

    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.999))
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=lr * 0.01)

    all_labels = []
    dataset_len = len(train_iter.dataset)
    for idx in range(dataset_len):
        sample = train_iter.dataset[idx]
        all_labels.append(sample[-1].unsqueeze(0))
    all_labels = torch.cat(all_labels).cpu().numpy()
    class_counts = np.bincount(all_labels, minlength=num_classes)
    class_weights = 1.0 / np.sqrt(class_counts + 1e-6)
    class_weights = class_weights / class_weights.sum() * num_classes
    class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)

    loss = nn.CrossEntropyLoss(weight=class_weights)
    config = DATASET_SPECIFIC_CONFIG.get(dataset_name, {})
    early_stop_patience = config.get('early_stop_patience', 30)

    timer = d2l.Timer()
    train_OA = Accuracy(task='multiclass', num_classes=num_classes, average='micro').to(device)
    train_Kappa = CohenKappa(task='multiclass', num_classes=num_classes).to(device)
    per_class_acc = Accuracy(task='multiclass', num_classes=num_classes, average='none').to(device)

    best_valid_oa = 0.0
    best_valid_kappa = 0.0
    patience_counter = 0
    best_model_path = os.path.join(foldername, f"{dataset_name}{k+1}_best.pt")

    pbar = tqdm(range(num_epochs))
    for epoch in pbar:
        metric = d2l.Accumulator(2)
        net.train()
        for i, batch in enumerate(train_iter):
            timer.start()
            optimizer.zero_grad()
            if len(batch) == 3:
                X_t3, X_phys, y = batch
                X_t3, X_phys, y = X_t3.to(device), X_phys.to(device), y.to(device)
                y_hat = net(X_t3, X_phys) if model_type == 'DuPolM' else net(X_t3)
            else:
                X_t3, y = batch
                X_t3, y = X_t3.to(device), y.to(device)
                y_hat = net(X_t3, None) if model_type == 'DuPolM' else net(X_t3)
            l = loss(y_hat, y)
            if not torch.isfinite(l):
                optimizer.zero_grad(set_to_none=True)
                continue
            l.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
            if not torch.isfinite(grad_norm):
                optimizer.zero_grad(set_to_none=True)
                continue
            optimizer.step()
            timer.stop()
            with torch.no_grad():
                metric.add(l.item() * X_t3.shape[0], X_t3.shape[0])
                train_OA(y_hat, y); train_Kappa(y_hat, y); per_class_acc(y_hat, y)
            del y_hat, l
            if i % 50 == 0:
                torch.cuda.empty_cache()

        valid_OA, valid_EA, valid_AA, valid_Kappa = evaluate_accuracy(
            net, valid_iter, num_classes, device, is_test=True, model_type=model_type,
            return_details=False, save_tsne=False
        )
        scheduler.step()

        current_score = 0.6 * valid_Kappa + 0.4 * valid_OA
        best_score = 0.6 * best_valid_kappa + 0.4 * best_valid_oa
        if current_score > best_score:
            best_valid_kappa = valid_Kappa
            best_valid_oa = valid_OA
            patience_counter = 0
            torch.save(net.state_dict(), best_model_path)
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break

        pbar.set_postfix(loss='{:.3f}'.format(metric[0] / max(metric[1], 1)),
                         valid_Kappa='{:.3f}'.format(valid_Kappa))
        train_OA.reset(); train_Kappa.reset(); per_class_acc.reset()

    print(f"最佳验证Kappa: {best_valid_kappa:.4f}, 对应OA: {best_valid_oa:.4f}")
    return float(best_valid_kappa)


def k_fold(k, dataset_name, train_data_t3, train_labels, train_data_phys,
           full_test_positions, full_test_labels, t3Data, physData,
           num_epochs, lr, weight_decay, batch_size, foldername,
           model_type='DuPolM', window_size=GLOBAL_WINDOW_SIZE):
    timer = d2l.Timer()
    num_classes = DATASET_META[dataset_name]['classes']
    results_dir = os.path.join(foldername, 'results')
    os.makedirs(results_dir, exist_ok=True)

    if os.path.exists(foldername):
        for f in os.listdir(foldername):
            if f.endswith('.pt'):
                os.remove(os.path.join(foldername, f))

    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    best_valid_kappas = []
    for i, (train_idx, val_idx) in enumerate(skf.split(train_data_t3, train_labels)):
        timer.start()
        if train_data_phys is not None:
            train_dataset = TensorDataset(train_data_t3[train_idx], train_data_phys[train_idx], train_labels[train_idx])
            valid_dataset = TensorDataset(train_data_t3[val_idx], train_data_phys[val_idx], train_labels[val_idx])
        else:
            train_dataset = TensorDataset(train_data_t3[train_idx], train_labels[train_idx])
            valid_dataset = TensorDataset(train_data_t3[val_idx], train_labels[val_idx])
        train_iter = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
        valid_iter = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

        net = get_net(num_classes, dataset_name, model_type, window_size=window_size)
        print(f'*****************折{i+1} (lr={lr})*******************')
        best_val_kappa = train(i, net, dataset_name, foldername, train_iter, valid_iter,
                               num_epochs, lr, weight_decay, DEVICE, model_type)
        best_valid_kappas.append(best_val_kappa)
        timer.stop()

    srclist = []
    for fname in os.listdir(foldername):
        if fname.startswith(dataset_name) and fname.endswith('.pt'):
            srclist.append(os.path.join(foldername, fname))
    srclist.sort(key=lambda x: int(re.search(r'(\d+)(?:_best)?\.pt$', x).group(1)))
    if len(srclist) != k:
        raise RuntimeError(f"预期 {k} 个模型文件，实际 {len(srclist)} 个。")

    full_dataset = PatchDataset(t3Data, physData if physData is not None else None,
                                full_test_positions, full_test_labels, window_size=window_size)
    full_test_iter = DataLoader(full_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    print(f"全局测试集（剔除训练验证池后）总样本数：{len(full_dataset)}")

    test_support = torch.bincount(full_test_labels, minlength=num_classes).tolist()
    metrics = []
    OA_AA_KAs = []
    EAs = []
    fold_records = []

    for i in range(k):
        net = get_net(num_classes, dataset_name, model_type, window_size=window_size)
        net.to(DEVICE); net.eval()
        net.load_state_dict(torch.load(srclist[i], map_location=DEVICE))
        print(f'测试折{i+1}模型')
        tsne_path = os.path.join(results_dir, 'tsne',
                                 f"{dataset_name}_{model_type}_{CURRENT_ABLATION_KEY}_fold{i+1}_valKappa{best_valid_kappas[i]:.4f}.npz")
        total_test_OA, total_test_EA, total_test_AA, total_test_Kappa, confusion, support, y_pred, y_true = evaluate_accuracy(
            net, full_test_iter, num_classes, DEVICE, is_test=True, model_type=model_type,
            return_details=True, save_tsne=True, tsne_path=tsne_path
        )
        metrics.append([total_test_OA, total_test_EA, total_test_AA, total_test_Kappa])
        OA_AA_KAs.append(torch.stack([total_test_OA, total_test_AA, total_test_Kappa]))
        EAs.append(total_test_EA)

        fold_record = {
            'dataset': dataset_name, 'model': model_type, 'variant': CURRENT_ABLATION_KEY,
            'fold': i + 1, 'seed': 2024,
            'samples_per_class': SAMPLES_PER_CLASS.get(dataset_name),
            'num_classes': num_classes, 'checkpoint': os.path.basename(srclist[i]),
            'validation_kappa': float(best_valid_kappas[i]),
            'test_OA': float(total_test_OA), 'test_AA': float(total_test_AA),
            'test_Kappa': float(total_test_Kappa),
            'test_EA': [float(x) for x in total_test_EA],
            'confusion_matrix': confusion.tolist(),
            'test_support': support.tolist(),
            'num_test_samples': int(support.sum()),
            'tsne_path': tsne_path,
        }
        fold_records.append(fold_record)
        with open(os.path.join(results_dir, f'fold{i+1}.json'), 'w', encoding='utf-8') as f:
            json.dump(fold_record, f, indent=2, ensure_ascii=False)
        print(f'{i+1}模型测试 OA：{total_test_OA:.4f} AA：{total_test_AA:.4f} Kappa：{total_test_Kappa:.4f}')

    best_fold_idx = int(np.argmax(best_valid_kappas))
    print(f'验证集 Kappa 最高的折为第 {best_fold_idx+1} 折，用于生成分类图')

    OA_AA_KAs_stacked = torch.stack(OA_AA_KAs)
    mean_vals = OA_AA_KAs_stacked.mean(dim=0)
    std_vals = OA_AA_KAs_stacked.std(dim=0)
    EAs_tensor = torch.stack(EAs)
    EAs_mean = EAs_tensor.mean(dim=0)
    EAs_std = EAs_tensor.std(dim=0)

    summary = {
        'dataset': dataset_name, 'model': model_type, 'variant': CURRENT_ABLATION_KEY,
        'num_folds': k, 'samples_per_class': SAMPLES_PER_CLASS.get(dataset_name),
        'num_classes': num_classes, 'std_ddof': 1,
        'OA_mean': float(mean_vals[0]), 'OA_std': float(std_vals[0]),
        'AA_mean': float(mean_vals[1]), 'AA_std': float(std_vals[1]),
        'Kappa_mean': float(mean_vals[2]), 'Kappa_std': float(std_vals[2]),
        'EA_mean': [float(x) for x in EAs_mean], 'EA_std': [float(x) for x in EAs_std],
        'test_support': test_support,
        'best_fold': best_fold_idx + 1,
        'best_fold_validation_kappa': float(best_valid_kappas[best_fold_idx]),
        'folds': [r['fold'] for r in fold_records],
    }
    with open(os.path.join(results_dir, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f'\n生成分类效果图，使用第 {best_fold_idx+1} 折模型...')
    generate_classification_map(
        model_path=srclist[best_fold_idx], dataset_name=dataset_name, foldername=foldername,
        fold_index=best_fold_idx + 1, device=DEVICE, batch_size=batch_size,
        model_type=model_type, window_size=window_size, t3Data=t3Data, physData=physData
    )

    print('\n统计最佳模型参数量和计算量')
    ab_cfg = ABLATION_ABD.get(CURRENT_ABLATION_KEY, ABLATION_ABD['T0'])
    use_lagpe = ab_cfg.get('use_lagpe', False)
    in_channels = 13 if use_lagpe else 9
    stat_net = get_net(num_classes, dataset_name, model_type, window_size=window_size)
    stat_net.to(DEVICE)
    stat_net.load_state_dict(torch.load(srclist[best_fold_idx], map_location=DEVICE))
    stat_net.eval()
    total_params = sum(p.numel() for p in stat_net.parameters())
    params_str = format_params(total_params)
    try:
        from ptflops import get_model_complexity_info
        if model_type == 'DuPolM':
            mac_input_channels = 9
            mac_note = '仅统计 9 通道 T3 输入路径，未包含 LAGPE 物理先验编码器分支'
        else:
            mac_input_channels = in_channels
            mac_note = f'{in_channels} 通道输入'
        macs, _ = get_model_complexity_info(
            stat_net, (mac_input_channels, window_size, window_size),
            as_strings=True, print_per_layer_stat=False, verbose=False
        )
        print(f"参数量: {params_str}, MACs: {macs} ({mac_note})")
        summary['params'] = total_params
        summary['macs'] = macs
        summary['mac_note'] = mac_note
        with open(os.path.join(results_dir, 'summary.json'), 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"复杂度统计失败: {e}")
    del stat_net
    torch.cuda.empty_cache()
    return mean_vals, std_vals, EAs_mean, EAs_std


def generate_classification_map(model_path, dataset_name, foldername, fold_index, device,
                                batch_size=256, model_type='DuPolM',
                                window_size=GLOBAL_WINDOW_SIZE, t3Data=None, physData=None):
    import torchvision, gc, numpy as np
    from tqdm import tqdm
    num_classes = DATASET_META[dataset_name]['classes']
    h, w = DATASET_META[dataset_name]['size']
    colors = DATASET_META[dataset_name]['colors']
    if t3Data is None:
        dataSet = readbin(DATASET_META[dataset_name]['datapath'])
        mean = torch.mean(dataSet, dim=1, keepdim=True)
        std = torch.std(dataSet, dim=1, keepdim=True)
        t3Data = ((dataSet - mean) / std).reshape(9, h, w)
        ab_cfg = ABLATION_ABD.get(CURRENT_ABLATION_KEY, ABLATION_ABD['T0'])
        if ab_cfg.get('use_lagpe', False):
            physData = compute_polarimetric_features(t3Data)
            mean_p = physData.mean(dim=(1, 2), keepdim=True)
            std_p = physData.std(dim=(1, 2), keepdim=True).clamp(min=1e-6)
            physData = (physData - mean_p) / std_p
        else:
            physData = None
    label_path = DATASET_META[dataset_name]['labelpath']
    labels = scipy.io.loadmat(label_path)['labels']
    labeled_indices = np.where(labels != num_classes)
    net = get_net(num_classes, dataset_name, model_type, window_size=window_size)
    net.to(device); net.eval()
    net.load_state_dict(torch.load(model_path, map_location=device))
    all_rows = np.repeat(np.arange(h), w)
    all_cols = np.tile(np.arange(w), h)
    total_all = h * w
    patch_batch_size = 500 if (model_type == 'ViT' and window_size >= 25) else (2000 if dataset_name == 'SF1380' else 3000)
    y_hats_all = np.full(total_all, -1, dtype=np.int32)
    for start in tqdm(range(0, total_all, patch_batch_size), desc='全图预测'):
        end = min(start + patch_batch_size, total_all)
        batch_positions = list(zip(all_rows[start:end], all_cols[start:end]))
        t3_patches = getpatches(t3Data, batch_positions, window_size, is_train=False)
        phys_patches = getpatches(physData, batch_positions, window_size, is_train=False) if physData is not None else None
        with torch.no_grad():
            if phys_patches is not None:
                y_hat = torch.argmax(net(t3_patches.to(device), phys_patches.to(device)), dim=1) if model_type == 'DuPolM' else torch.argmax(net(t3_patches.to(device)), dim=1)
            else:
                y_hat = torch.argmax(net(t3_patches.to(device), None), dim=1) if model_type == 'DuPolM' else torch.argmax(net(t3_patches.to(device)), dim=1)
            y_hats_all[start:end] = y_hat.cpu().numpy().astype(np.int32)
        del t3_patches, y_hat
        if phys_patches is not None: del phys_patches
        gc.collect()
    pred_rgb_full = torch.ones(h, w, 3, dtype=torch.float32)
    colors_tensor = colors.to(pred_rgb_full.device)
    pred_rgb_full[all_rows, all_cols] = colors_tensor[y_hats_all]
    save_full = os.path.join(foldername, f"{dataset_name}_fold{fold_index}_full.jpg")
    torchvision.utils.save_image(pred_rgb_full.permute(2, 0, 1), save_full)
    total_labeled = labeled_indices[0].shape[0]
    y_hats_labeled = np.full(total_labeled, -1, dtype=np.int32)
    for start in tqdm(range(0, total_labeled, patch_batch_size), desc='标注区域预测'):
        end = min(start + patch_batch_size, total_labeled)
        batch_positions = list(zip(labeled_indices[0][start:end], labeled_indices[1][start:end]))
        t3_patches = getpatches(t3Data, batch_positions, window_size, is_train=False)
        phys_patches = getpatches(physData, batch_positions, window_size, is_train=False) if physData is not None else None
        with torch.no_grad():
            if phys_patches is not None:
                y_hat = torch.argmax(net(t3_patches.to(device), phys_patches.to(device)), dim=1) if model_type == 'DuPolM' else torch.argmax(net(t3_patches.to(device)), dim=1)
            else:
                y_hat = torch.argmax(net(t3_patches.to(device), None), dim=1) if model_type == 'DuPolM' else torch.argmax(net(t3_patches.to(device)), dim=1)
            y_hats_labeled[start:end] = y_hat.cpu().numpy().astype(np.int32)
        del t3_patches, y_hat
        if phys_patches is not None: del phys_patches
        gc.collect()
    pred_rgb_masked = torch.ones(h, w, 3, dtype=torch.float32)
    pred_rgb_masked[labeled_indices[0], labeled_indices[1]] = colors_tensor[y_hats_labeled]
    save_masked = os.path.join(foldername, f"{dataset_name}_fold{fold_index}_masked.jpg")
    torchvision.utils.save_image(pred_rgb_masked.permute(2, 0, 1), save_masked)
    del net, t3Data, physData
    gc.collect(); torch.cuda.empty_cache()


class PatchDataset(torch.utils.data.Dataset):
    def __init__(self, image_t3, image_phys, positions, labels, window_size=30):
        self.image_t3 = image_t3; self.image_phys = image_phys
        self.positions = positions; self.labels = labels
        self.window_size = window_size; self.half = window_size // 2
        self.C_t3, self.H, self.W = image_t3.shape
        self.dtype = image_t3.dtype; self.has_phys = (image_phys is not None)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        row, col = self.positions[idx].tolist()
        label = self.labels[idx].item()
        half = self.half
        top = max(0, row - half); bottom = min(self.H, row + half)
        left = max(0, col - half); right = min(self.W, col + half)
        patch_t3 = self.image_t3[:, top:bottom, left:right]
        target_t3 = torch.zeros((self.C_t3, self.window_size, self.window_size), dtype=self.dtype)
        offset_r = half - (row - top); offset_c = half - (col - left)
        target_t3[:, offset_r:offset_r + patch_t3.shape[1], offset_c:offset_c + patch_t3.shape[2]] = patch_t3
        if self.has_phys:
            patch_phys = self.image_phys[:, top:bottom, left:right]
            target_phys = torch.zeros((self.image_phys.shape[0], self.window_size, self.window_size), dtype=self.dtype)
            target_phys[:, offset_r:offset_r + patch_phys.shape[1], offset_c:offset_c + patch_phys.shape[2]] = patch_phys
            return target_t3, target_phys, label
        return target_t3, label


def setup_seed(seed=2024):
    import random
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


if __name__ == '__main__':
    setup_seed(2024)
    dataset_name = args.dataset
    model_type = args.model
    num_epochs = args.epochs
    lr = args.lr
    weight_decay = args.weight_decay
    batch_size = args.batch_size
    k = args.k_folds
    num_classes = DATASET_META[dataset_name]['classes']

    print(f"\n{'=' * 60}\n开始训练模型: {model_type}, 消融: {CURRENT_ABLATION_KEY}\n{'=' * 60}")
    train_data_t3, train_labels, train_data_phys, full_test_positions, full_test_labels, t3Data, physData = data_processing(
        dataset_name, window_size=GLOBAL_WINDOW_SIZE)
    now = time.strftime("log_%Y-%m-%d_%H-%M-%S", time.localtime(time.time()))
    foldername = DATASET_META[dataset_name]['outputpath'] + '/' + model_type + '_' + CURRENT_ABLATION_KEY + '_' + now
    os.makedirs(foldername, exist_ok=True)
    with open(foldername + '/log.txt', 'w', encoding='utf-8') as log:
        print(f'k={k}, dataset={dataset_name}, epochs={num_epochs}, lr={lr}, wd={weight_decay}, bs={batch_size}', file=log)
        print(f'model_type={model_type}, ablation={CURRENT_ABLATION_KEY}', file=log)
    k_fold(k, dataset_name, train_data_t3, train_labels, train_data_phys,
           full_test_positions, full_test_labels, t3Data, physData,
           num_epochs, lr, weight_decay, batch_size, foldername,
           model_type=model_type, window_size=GLOBAL_WINDOW_SIZE)