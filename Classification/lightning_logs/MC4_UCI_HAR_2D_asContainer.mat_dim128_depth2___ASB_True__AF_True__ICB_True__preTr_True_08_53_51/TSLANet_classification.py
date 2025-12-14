import argparse
import datetime
import os
import time   # 新增：计时

import lightning as L
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint, TQDMProgressBar

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from timm.loss import LabelSmoothingCrossEntropy
from timm.models.layers import DropPath
from timm.models.layers import trunc_normal_
from torchmetrics.classification import MulticlassF1Score

from dataloader import get_datasets
from utils import get_clf_report, save_copy_of_files, str2bool, random_masking_3D


# ================== 模型各个模块 ==================

class ICB(L.LightningModule):
    def __init__(self, in_features, hidden_features, drop=0.):
        super().__init__()
        self.conv1 = nn.Conv1d(in_features, hidden_features, 1)
        self.conv2 = nn.Conv1d(in_features, hidden_features, 3, 1, 1)
        self.conv3 = nn.Conv1d(hidden_features, in_features, 1)
        self.drop = nn.Dropout(drop)
        self.act = nn.GELU()

    def forward(self, x):
        x = x.transpose(1, 2)
        x1 = self.conv1(x)
        x1_1 = self.act(x1)
        x1_2 = self.drop(x1_1)

        x2 = self.conv2(x)
        x2_1 = self.act(x2)
        x2_2 = self.drop(x2_1)

        out1 = x1 * x2_2
        out2 = x2 * x1_2

        x = self.conv3(out1 + out2)
        x = x.transpose(1, 2)
        return x


class PatchEmbed(L.LightningModule):
    def __init__(self, seq_len, patch_size=8, in_chans=3, embed_dim=384):
        super().__init__()
        stride = patch_size // 2
        num_patches = int((seq_len - patch_size) / stride + 1)
        self.num_patches = num_patches
        self.proj = nn.Conv1d(in_chans, embed_dim, kernel_size=patch_size, stride=stride)

    def forward(self, x):
        x_out = self.proj(x).flatten(2).transpose(1, 2)
        return x_out


class Adaptive_Spectral_Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.complex_weight_high = nn.Parameter(torch.randn(dim, 2, dtype=torch.float32) * 0.02)
        self.complex_weight = nn.Parameter(torch.randn(dim, 2, dtype=torch.float32) * 0.02)

        trunc_normal_(self.complex_weight_high, std=.02)
        trunc_normal_(self.complex_weight, std=.02)
        self.threshold_param = nn.Parameter(torch.rand(1))

    def create_adaptive_high_freq_mask(self, x_fft):
        B, _, _ = x_fft.shape

        # 能量
        energy = torch.abs(x_fft).pow(2).sum(dim=-1)
        flat_energy = energy.view(B, -1)
        median_energy = flat_energy.median(dim=1, keepdim=True)[0]
        median_energy = median_energy.view(B, 1)

        epsilon = 1e-6
        normalized_energy = energy / (median_energy + epsilon)

        adaptive_mask = ((normalized_energy > self.threshold_param).float()
                         - self.threshold_param).detach() + self.threshold_param
        adaptive_mask = adaptive_mask.unsqueeze(-1)
        return adaptive_mask

    def forward(self, x_in):
        B, N, C = x_in.shape

        dtype = x_in.dtype
        x = x_in.to(torch.float32)

        # FFT
        x_fft = torch.fft.rfft(x, dim=1, norm='ortho')
        weight = torch.view_as_complex(self.complex_weight)
        x_weighted = x_fft * weight

        if args.adaptive_filter:
            freq_mask = self.create_adaptive_high_freq_mask(x_fft)
            x_masked = x_fft * freq_mask.to(x.device)

            weight_high = torch.view_as_complex(self.complex_weight_high)
            x_weighted2 = x_masked * weight_high
            x_weighted += x_weighted2

        # IFFT
        x = torch.fft.irfft(x_weighted, n=N, dim=1, norm='ortho')
        x = x.to(dtype)
        x = x.view(B, N, C)
        return x


class TSLANet_layer(L.LightningModule):
    def __init__(self, dim, mlp_ratio=3., drop=0., drop_path=0., norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.asb = Adaptive_Spectral_Block(dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.icb = ICB(in_features=dim, hidden_features=mlp_hidden_dim, drop=drop)

    def forward(self, x):
        if args.ICB and args.ASB:
            x = x + self.drop_path(self.icb(self.norm2(self.asb(self.norm1(x)))))
        elif args.ICB:
            x = x + self.drop_path(self.icb(self.norm2(x)))
        elif args.ASB:
            x = x + self.drop_path(self.asb(self.norm1(x)))
        return x


class TSLANet(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.patch_embed = PatchEmbed(
            seq_len=args.seq_len,
            patch_size=args.patch_size,
            in_chans=args.num_channels,
            embed_dim=args.emb_dim
        )
        num_patches = self.patch_embed.num_patches

        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, args.emb_dim), requires_grad=True)
        self.pos_drop = nn.Dropout(p=args.dropout_rate)

        dpr = [x.item() for x in torch.linspace(0, args.dropout_rate, args.depth)]

        self.tsla_blocks = nn.ModuleList([
            TSLANet_layer(dim=args.emb_dim, drop=args.dropout_rate, drop_path=dpr[i])
            for i in range(args.depth)
        ])

        self.head = nn.Linear(args.emb_dim, args.num_classes)

        trunc_normal_(self.pos_embed, std=.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def pretrain(self, x_in):
        x = self.patch_embed(x_in)
        x = x + self.pos_embed
        x_patched = self.pos_drop(x)

        x_masked, _, self.mask, _ = random_masking_3D(x, mask_ratio=args.masking_ratio)
        self.mask = self.mask.bool()

        for tsla_blk in self.tsla_blocks:
            x_masked = tsla_blk(x_masked)

        return x_masked, x_patched

    def forward(self, x):
        x = self.patch_embed(x)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        for tsla_blk in self.tsla_blocks:
            x = tsla_blk(x)

        x = x.mean(1)
        x = self.head(x)
        return x


# ================== Lightning 外壳 ==================

class model_pretraining(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.save_hyperparameters()
        self.model = TSLANet()

    def forward(self, x):
        return self.model(x)

    def configure_optimizers(self):
        optimizer = optim.AdamW(self.parameters(), lr=args.pretrain_lr, weight_decay=1e-4)
        return optimizer

    def _calculate_loss(self, batch, mode="train"):
        data = batch[0]
        preds, target = self.model.pretrain(data)

        loss = (preds - target) ** 2
        loss = loss.mean(dim=-1)
        loss = (loss * self.model.mask).sum() / self.model.mask.sum()

        self.log(f"{mode}_loss", loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        return loss

    def training_step(self, batch, batch_idx):
        return self._calculate_loss(batch, mode="train")

    def validation_step(self, batch, batch_idx):
        self._calculate_loss(batch, mode="val")

    def test_step(self, batch, batch_idx):
        self._calculate_loss(batch, mode="test")


class model_training(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.save_hyperparameters()
        self.model = TSLANet()
        # 多分类 macro F1
        self.f1 = MulticlassF1Score(num_classes=args.num_classes, average="macro")
        self.criterion = LabelSmoothingCrossEntropy()

    def forward(self, x):
        return self.model(x)

    def configure_optimizers(self):
        optimizer = optim.AdamW(self.parameters(), lr=args.train_lr, weight_decay=1e-4)
        return optimizer

    def _calculate_loss(self, batch, mode="train"):
        data, labels = batch
        labels = labels.long()

        # 调试：检查标签是否在 [0, num_classes-1]
        if labels.min() < 0 or labels.max() >= args.num_classes:
            raise ValueError(
                f"[{mode}] labels out of range: "
                f"min={labels.min().item()}, max={labels.max().item()}, "
                f"num_classes={args.num_classes}"
            )

        preds = self.model(data)
        loss = self.criterion(preds, labels)
        acc = (preds.argmax(dim=-1) == labels).float().mean()
        f1 = self.f1(preds, labels)

        self.log(f"{mode}_loss", loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        self.log(f"{mode}_acc",  acc,  on_step=False, on_epoch=True, prog_bar=True, logger=True)
        self.log(f"{mode}_f1",   f1,   on_step=False, on_epoch=True, prog_bar=True, logger=True)
        return loss

    def training_step(self, batch, batch_idx):
        return self._calculate_loss(batch, mode="train")

    def validation_step(self, batch, batch_idx):
        self._calculate_loss(batch, mode="val")

    def test_step(self, batch, batch_idx):
        self._calculate_loss(batch, mode="test")


# ================== 训练 / 预训练流程 ==================

def pretrain_model():
    PRETRAIN_MAX_EPOCHS = args.pretrain_epochs

    trainer = L.Trainer(
        default_root_dir=CHECKPOINT_PATH,
        accelerator="auto",
        devices=1,
        num_sanity_val_steps=0,
        max_epochs=PRETRAIN_MAX_EPOCHS,
        callbacks=[
            pretrain_checkpoint_callback,
            LearningRateMonitor("epoch"),
            TQDMProgressBar(refresh_rate=500)
        ],
    )
    trainer.logger._log_graph = False
    trainer.logger._default_hp_metric = None

    # 随机种子在外部统一设置
    model = model_pretraining()
    trainer.fit(model, train_loader, val_loader)

    return pretrain_checkpoint_callback.best_model_path


def train_model(pretrained_model_path):
    trainer = L.Trainer(
        default_root_dir=CHECKPOINT_PATH,
        accelerator="auto",
        devices=1,
        num_sanity_val_steps=0,
        max_epochs=MAX_EPOCHS,
        callbacks=[
            checkpoint_callback,
            LearningRateMonitor("epoch"),
            TQDMProgressBar(refresh_rate=500)
        ],
    )
    trainer.logger._log_graph = False
    trainer.logger._default_hp_metric = None

    # 随机种子在外部统一设置
    if args.load_from_pretrained and pretrained_model_path:
        model = model_training.load_from_checkpoint(pretrained_model_path)
    else:
        model = model_training()

    trainer.fit(model, train_loader, val_loader)

    # best model
    model = model_training.load_from_checkpoint(trainer.checkpoint_callback.best_model_path)

    val_result = trainer.test(model, dataloaders=val_loader, verbose=False)
    test_result = trainer.test(model, dataloaders=test_loader, verbose=False)

    acc_result = {"test": test_result[0]["test_acc"], "val": val_result[0]["test_acc"]}
    f1_result = {"test": test_result[0]["test_f1"], "val": val_result[0]["test_f1"]}

    get_clf_report(model, test_loader, CHECKPOINT_PATH, args.class_names)

    return model, acc_result, f1_result


# ================== 主入口 ==================

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--model_id', type=str, default='UCI_HAR_2D_asContainer_TSLA')
    # 默认当前目录下的 ECG5000.mat
    parser.add_argument('--data_path', type=str, default='UCI_HAR_2D_asContainer.mat')

    # Training parameters:
    parser.add_argument('--num_epochs', type=int, default=100)
    parser.add_argument('--pretrain_epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--train_lr', type=float, default=1e-3)
    parser.add_argument('--pretrain_lr', type=float, default=1e-3)

    # Model parameters:
    parser.add_argument('--emb_dim', type=int, default=128)
    parser.add_argument('--depth', type=int, default=2)
    parser.add_argument('--masking_ratio', type=float, default=0.4)
    parser.add_argument('--dropout_rate', type=float, default=0.15)
    parser.add_argument('--patch_size', type=int, default=8)

    # TSLANet components:
    parser.add_argument('--load_from_pretrained', type=str2bool, default=True)
    parser.add_argument('--ICB', type=str2bool, default=True)
    parser.add_argument('--ASB', type=str2bool, default=True)
    parser.add_argument('--adaptive_filter', type=str2bool, default=True)

    args = parser.parse_args()
    DATASET_PATH = args.data_path
    MAX_EPOCHS = args.num_epochs

    print(f"[INFO] DATASET_PATH = {DATASET_PATH}")

    # -------- Monte Carlo 次数 --------
    MC = 10

    # 统计列表
    acc_test_all, acc_val_all = [], []
    f1_test_all, f1_val_all = [], []
    train_time_all = []   # 每次总训练时间（秒）

    text_save_dir = "textFiles"
    os.makedirs(text_save_dir, exist_ok=True)

    for mc in range(MC):
        print(f"\n[INFO] ===== MC run {mc + 1}/{MC} =====")

        # 每次用不同的随机种子
        seed = 42 + mc
        L.seed_everything(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        run_description = (
            f"MC{mc + 1}_"
            f"{os.path.basename(args.data_path)}_dim{args.emb_dim}_depth{args.depth}___"
        )
        run_description += (
            f"ASB_{args.ASB}__AF_{args.adaptive_filter}"
            f"__ICB_{args.ICB}__preTr_{args.load_from_pretrained}_"
        )
        run_description += f"{datetime.datetime.now().strftime('%H_%M_%S')}"
        print(f"[INFO] Run: {run_description}")

        CHECKPOINT_PATH = f"lightning_logs/{run_description}"
        pretrain_checkpoint_callback = ModelCheckpoint(
            dirpath=CHECKPOINT_PATH,
            save_top_k=1,
            filename='pretrain-{epoch}',
            monitor='val_loss',
            mode='min'
        )

        checkpoint_callback = ModelCheckpoint(
            dirpath=CHECKPOINT_PATH,
            save_top_k=1,
            monitor='val_loss',
            mode='min'
        )

        save_copy_of_files(pretrain_checkpoint_callback)

        # -------- 加载数据 --------
        train_loader, val_loader, test_loader = get_datasets(DATASET_PATH, args)
        print("[INFO] Dataset loaded ...")

        # ========== 关键：统一标签编码到 0 ~ C-1 ==========
        def to_numpy_labels(y):
            if isinstance(y, torch.Tensor):
                return y.detach().cpu().numpy()
            else:
                return np.asarray(y)

        # 三个子集的标签全部取出来，统一映射
        y_train_np = to_numpy_labels(train_loader.dataset.y_data).reshape(-1).astype(int)
        y_val_np   = to_numpy_labels(val_loader.dataset.y_data).reshape(-1).astype(int)
        y_test_np  = to_numpy_labels(test_loader.dataset.y_data).reshape(-1).astype(int)

        all_labels = np.unique(np.concatenate([y_train_np, y_val_np, y_test_np], axis=0))
        class_to_idx = {int(c): i for i, c in enumerate(all_labels)}

        def remap_dataset_labels(ds):
            y_np = to_numpy_labels(ds.y_data).reshape(-1).astype(int)
            # 逐个映射，保证不会出现 None
            y_new = np.array([class_to_idx[int(v)] for v in y_np], dtype=np.int64)

            if isinstance(ds.y_data, torch.Tensor):
                ds.y_data = torch.from_numpy(y_new).long()
            else:
                ds.y_data = y_new

        # 对 train / val / test 三个子集全部做映射
        remap_dataset_labels(train_loader.dataset)
        remap_dataset_labels(val_loader.dataset)
        remap_dataset_labels(test_loader.dataset)

        # ===== 映射完成后再设置模型参数 =====
        args.num_classes = len(all_labels)
        args.class_names = [str(int(c)) for c in all_labels]
        args.seq_len      = train_loader.dataset.x_data.shape[-1]
        args.num_channels = train_loader.dataset.x_data.shape[1]

        print(f"[INFO] original classes: {all_labels} -> mapped to 0..{args.num_classes-1}")
        print(f"[INFO] num_classes = {args.num_classes}, "
              f"seq_len = {args.seq_len}, num_channels = {args.num_channels}")

        # -------- 预训练 + 监督训练 --------
        start_time = time.time()   # 计时开始

        if args.load_from_pretrained:
            best_model_path = pretrain_model()
            print(f"[INFO] Best pretrain ckpt: {best_model_path}")
        else:
            best_model_path = ''

        model, acc_results, f1_results = train_model(best_model_path)

        end_time = time.time()     # 计时结束
        elapsed = end_time - start_time
        train_time_all.append(elapsed)
        print(f"[INFO] Train time this run: {elapsed:.2f} s")

        print("[INFO] ACC results", acc_results)
        print("[INFO] F1  results", f1_results)

        # 累积结果
        acc_test_all.append(float(acc_results["test"]))
        acc_val_all.append(float(acc_results["val"]))
        f1_test_all.append(float(f1_results["test"]))
        f1_val_all.append(float(f1_results["val"]))

        # 每次运行写一段
        with open(f"{text_save_dir}/{args.model_id}.txt", 'a', encoding='utf-8') as f:
            f.write(run_description + "  \n")
            f.write(f"TSLANet_{os.path.basename(args.data_path)}_l_{args.depth}" + "  \n")
            f.write('acc:{}, mf1:{}'.format(acc_results, f1_results) + "\n")
            f.write(f"train_time_sec:{elapsed:.6f}\n\n")

    # -------- 计算 10 次的均值和标准差 --------
    acc_test_mean = np.mean(acc_test_all)
    acc_test_std = np.std(acc_test_all)
    acc_val_mean = np.mean(acc_val_all)
    acc_val_std = np.std(acc_val_all)

    f1_test_mean = np.mean(f1_test_all)
    f1_test_std = np.std(f1_test_all)
    f1_val_mean = np.mean(f1_val_all)
    f1_val_std = np.std(f1_val_all)

    train_time_mean = np.mean(train_time_all)
    train_time_std = np.std(train_time_all)

    print("\n[INFO] ===== Monte Carlo Summary over", MC, "runs =====")
    print(f"[INFO] Test ACC  mean={acc_test_mean:.4f}, std={acc_test_std:.4f}")
    print(f"[INFO] Val  ACC  mean={acc_val_mean:.4f}, std={acc_val_std:.4f}")
    print(f"[INFO] Test F1   mean={f1_test_mean:.4f}, std={f1_test_std:.4f}")
    print(f"[INFO] Val  F1   mean={f1_val_mean:.4f}, std={f1_val_std:.4f}")
    print(f"[INFO] Train time (s) mean={train_time_mean:.2f}, std={train_time_std:.2f}")

    # 也把汇总结果写到同一个文本文件里
    with open(f"{text_save_dir}/{args.model_id}.txt", 'a', encoding='utf-8') as f:
        f.write(f"===== Monte Carlo {MC} runs summary =====\n")
        f.write(f"Test ACC mean={acc_test_mean:.6f}, std={acc_test_std:.6f}\n")
        f.write(f"Val  ACC mean={acc_val_mean:.6f}, std={acc_val_std:.6f}\n")
        f.write(f"Test F1  mean={f1_test_mean:.6f}, std={f1_test_std:.6f}\n")
        f.write(f"Val  F1  mean={f1_val_mean:.6f}, std={f1_val_std:.6f}\n")
        f.write(f"Train time (s) mean={train_time_mean:.6f}, std={train_time_std:.6f}\n\n")

    print("[INFO] Done all Monte Carlo runs.")
