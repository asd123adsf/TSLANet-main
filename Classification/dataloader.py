import os

import numpy as np
import torch
import scipy.io as scio
from torch.utils.data import DataLoader


def normalize_time_series(data):
    mean = data.mean()
    std = data.std()
    if std == 0:
        std = 1.0
    normalized_data = (data - mean) / std
    return normalized_data


def zero_pad_sequence(input_tensor, pad_length):
    # 在最后一维右边补 0
    return torch.nn.functional.pad(input_tensor, (0, pad_length))


def calculate_padding(seq_len, patch_size):
    padding = patch_size - (seq_len % patch_size) if seq_len % patch_size != 0 else 0
    return padding


class Load_Dataset(torch.utils.data.Dataset):
    # Initialize your data, download, etc.
    def __init__(self, data_file):
        super(Load_Dataset, self).__init__()
        self.data_file = data_file

        # Load samples and labels
        x_data = data_file["samples"]  # dim: [#samples, #channels, Seq_len]

        y_data = data_file.get("labels")
        if y_data is not None and isinstance(y_data, np.ndarray):
            y_data = torch.from_numpy(y_data).squeeze()

        # Convert to torch tensor
        if isinstance(x_data, np.ndarray):
            x_data = torch.from_numpy(x_data)

        # Check samples dimensions.
        # The dimension of the data is expected to be (N, C, L)
        # where N is the #samples, C: #channels, and L is the sequence length
        if len(x_data.shape) == 2:
            # (N, L) -> (N, 1, L)
            x_data = x_data.unsqueeze(1)

        self.x_data = x_data.float()
        self.y_data = y_data.long().squeeze() if y_data is not None else None

        self.len = x_data.shape[0]

    def __getitem__(self, index):
        x = self.x_data[index]
        y = self.y_data[index] if self.y_data is not None else None
        return x, y

    def __len__(self):
        return self.len


# ========= 额外加一个：专门读你这种 .mat（dataContainer） =========
def load_mat_ucr(mat_path, val_ratio=0.2):
    """
    mat_path: 例如 'GunPoint.mat'
    要求里面有 1x1 struct：dataContainer 或 data，
    字段：TRAIN, TRAIN_label, TEST, TEST_label
    """
    mat = scio.loadmat(mat_path)

    if "dataContainer" in mat:
        s = mat["dataContainer"][0, 0]
    elif "data" in mat:
        s = mat["data"][0, 0]
    else:
        raise ValueError("mat 里既没有 'dataContainer' 也没有 'data'")

    x_train = np.array(s["TRAIN"], dtype=np.float32)          # [N_train, L]
    y_train = np.array(s["TRAIN_label"], dtype=np.int64).reshape(-1)
    x_test  = np.array(s["TEST"], dtype=np.float32)           # [N_test, L]
    y_test  = np.array(s["TEST_label"], dtype=np.int64).reshape(-1)

    # 标签平移成从 0 开始：0,1,...,C-1
    min_label = min(y_train.min(), y_test.min())
    y_train = y_train - min_label
    y_test  = y_test - min_label

    # 按列 z-score：和 MATLAB [train_x,mu,sigma]=zscore(train_x) 类似
    mu = x_train.mean(axis=0, keepdims=True)
    sigma = x_train.std(axis=0, ddof=1, keepdims=True)
    sigma[sigma == 0] = 1.0
    x_train = (x_train - mu) / sigma
    x_test  = (x_test - mu) / sigma

    # 增加通道维度 (N, 1, L)
    x_train = torch.from_numpy(x_train).unsqueeze(1)  # [N_train, 1, L]
    x_test  = torch.from_numpy(x_test).unsqueeze(1)   # [N_test, 1, L]

    y_train = torch.from_numpy(y_train)
    y_test  = torch.from_numpy(y_test)

    # 从训练集中再划一部分做验证集
    n_train = x_train.shape[0]
    n_val = max(1, int(n_train * val_ratio))
    idx = torch.randperm(n_train)
    val_idx = idx[:n_val]
    tr_idx = idx[n_val:]

    train_file = {
        "samples": x_train[tr_idx],
        "labels": y_train[tr_idx],
    }
    val_file = {
        "samples": x_train[val_idx],
        "labels": y_train[val_idx],
    }
    test_file = {
        "samples": x_test,
        "labels": y_test,
    }

    return train_file, val_file, test_file


# ========= 主入口：兼容 .pt 和 .mat 两种情况 =========
def get_datasets(DATASET_PATH, args):
    """
    DATASET_PATH:
      - 如果下面有 train.pt / val.pt / test.pt，就走原来的流程
      - 否则在这个目录里找 .mat（比如 GunPoint.mat），走自定义 .mat 流程
    """
    train_pt = os.path.join(DATASET_PATH, "train.pt")

    # ------- 情况 1：官方预处理好的 .pt -------
    if os.path.exists(train_pt):
        train_file = torch.load(train_pt)
        val_file = torch.load(os.path.join(DATASET_PATH, "val.pt"))
        test_file = torch.load(os.path.join(DATASET_PATH, "test.pt"))

    # ------- 情况 2：自己准备的 .mat（GunPoint.mat 这种） -------
    else:
        # DATASET_PATH 可能是目录，也可能直接就是某个 .mat 文件
        if os.path.isfile(DATASET_PATH) and DATASET_PATH.endswith(".mat"):
            mat_path = DATASET_PATH
        else:
            # 默认从目录里找第一个 .mat 文件，例如 GunPoint.mat
            mat_files = [f for f in os.listdir(DATASET_PATH) if f.endswith(".mat")]
            if len(mat_files) == 0:
                raise RuntimeError(
                    f"在 {DATASET_PATH} 里既没有 train.pt/val.pt/test.pt, 也没找到 .mat 文件"
                )
            mat_path = os.path.join(DATASET_PATH, mat_files[0])

        print(f"==> 使用 .mat 数据集: {mat_path}")
        train_file, val_file, test_file = load_mat_ucr(mat_path, val_ratio=0.2)

    # ------- 统一后续流程：补零 + DataLoader -------
    seq_len = train_file["samples"].shape[-1]
    required_padding = calculate_padding(seq_len, args.patch_size)

    if required_padding != 0:
        train_file["samples"] = zero_pad_sequence(train_file["samples"], required_padding)
        val_file["samples"]   = zero_pad_sequence(val_file["samples"], required_padding)
        test_file["samples"]  = zero_pad_sequence(test_file["samples"], required_padding)

    train_dataset = Load_Dataset(train_file)
    val_dataset   = Load_Dataset(val_file)
    test_dataset  = Load_Dataset(test_file)

    # in case the dataset is too small ...
    num_samples = train_dataset.x_data.shape[0]
    if num_samples < args.batch_size:
        batch_size = max(1, num_samples // 4)
    else:
        batch_size = args.batch_size

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, val_loader, test_loader
