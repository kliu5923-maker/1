import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler
from vmdpy import VMD
import joblib
import os
import json


# ==========================================
# 配置
# ==========================================
SELECTED_SITES = [
    '02035000', '01673000', '01654000', '01463500',
    '01668000', '01474500', '01646500', '01638500'
]
PARAM_CODES = ['00060', '00010', '00300', '00400']
PARAM_NAMES = ['Flow', 'WaterTemp', 'DO', 'pH']
TIME_FEATURES = ['dayofweek', 'month', 'dayofyear']
NUM_FEATURES = len(PARAM_CODES) + len(TIME_FEATURES)  # 4+3=7
VMD_K = 5
SAVE_DIR = '../data/processed/'


def apply_vmd(series, K=5):
    if np.std(series) < 1e-8:
        result = np.zeros((K, len(series)))
        result[0] = series
        return result

    alpha, tau, DC, init, tol = 2000, 0., 0, 1, 1e-7
    u, _, _ = VMD(series, alpha, tau, K, DC, init, tol)

    # 🔥 修复长度不匹配：补齐到原始长度
    target_len = len(series)
    if u.shape[1] < target_len:
        # 用最后一个值填充
        pad_len = target_len - u.shape[1]
        pad = np.repeat(u[:, -1:], pad_len, axis=1)
        u = np.concatenate([u, pad], axis=1)
    elif u.shape[1] > target_len:
        u = u[:, :target_len]

    return u


def preprocess():
    os.makedirs(SAVE_DIR, exist_ok=True)

    # ========== 1. 加载 ==========
    print("📖 加载数据...")
    df = pd.read_csv('./data/raw/water_quality.csv', index_col=0, low_memory=False)
    df.index = pd.to_datetime(df.index)
    print(f"  原始数据: {df.shape}")
    print(f"  时间范围: {df.index.min()} ~ {df.index.max()}")

    # ========== 2. 每个指标独立归一化 ==========
    print("\n📏 构建归一化器...")
    scalers = {}
    for code, name in zip(PARAM_CODES, PARAM_NAMES):
        code_data = []
        for site in SELECTED_SITES:
            prefix = f"S{site}_"
            matched = [c for c in df.columns
                       if c.startswith(prefix) and code in c and '_cd' not in c]
            if matched:
                vals = df[matched[0]].dropna().values
                if len(vals) > 0:
                    code_data.append(vals)

        if code_data:
            combined = np.concatenate(code_data)
            s = MinMaxScaler()
            s.fit(combined.reshape(-1, 1))
            scalers[code] = s
            print(f"  [{name:>10s}] range=[{combined.min():.2f}, {combined.max():.2f}], "
                  f"samples={len(combined)}")

    joblib.dump(scalers, os.path.join(SAVE_DIR, 'scalers.pkl'))

    # ========== 3. 提取特征 ==========
    print("\n🔧 提取特征...")
    processed = []

    for site in SELECTED_SITES:
        prefix = f"S{site}_"
        site_cols = [c for c in df.columns if c.startswith(prefix)]

        if not site_cols:
            print(f"  ⚠️ {site}: 无数据，用均值填充")
            processed.append(None)
            continue

        site_df = df[site_cols]

        # 4个水质特征
        features = []
        for code, name in zip(PARAM_CODES, PARAM_NAMES):
            matched = [c for c in site_cols if code in c and '_cd' not in c]
            if matched and code in scalers:
                series = site_df[matched[0]].interpolate('linear').bfill().ffill().fillna(0)
                normed = scalers[code].transform(series.values.reshape(-1, 1)).flatten()
                coverage = (site_df[matched[0]].notna().mean() * 100)
                features.append(normed)
                print(f"  {site} [{name:>10s}] 覆盖率: {coverage:.1f}%")
            else:
                # 缺失指标用0.5填充（归一化后的中间值）
                features.append(np.full(len(site_df), 0.5))
                print(f"  {site} [{name:>10s}] ❌ 缺失，用0.5填充")

        # 3个时间特征
        idx = site_df.index
        features.append(idx.dayofweek.values / 6.0)
        features.append((idx.month.values - 1) / 11.0)
        features.append(idx.dayofyear.values / 365.0)

        combined = np.stack(features, axis=1)  # [T, 7]
        processed.append(combined)

    # ========== 4. 对齐长度 ==========
    valid = [x for x in processed if x is not None]
    min_len = min(len(x) for x in valid)
    print(f"\n📐 统一长度: {min_len} 步")

    for i in range(len(processed)):
        if processed[i] is None:
            processed[i] = np.full((min_len, NUM_FEATURES), 0.5)
        else:
            processed[i] = processed[i][:min_len]

    data_array = np.array(processed).transpose(0, 2, 1)  # [N, C, T]
    N, C, T = data_array.shape
    print(f"  数据矩阵: [{N} 站点, {C} 特征, {T} 时间步]")

    # ========== 5. 数据质量检查 ==========
    print(f"\n{'特征':<12} {'min':>8} {'max':>8} {'mean':>8} {'std':>8} {'零值%':>8}")
    print("-" * 56)
    all_names = PARAM_NAMES + TIME_FEATURES
    for j in range(C):
        vals = data_array[:, j, :]
        zero_pct = (np.abs(vals) < 0.01).mean() * 100
        name = all_names[j] if j < len(all_names) else f'feat_{j}'
        print(f"{name:<12} {vals.min():>8.4f} {vals.max():>8.4f} "
              f"{vals.mean():>8.4f} {vals.std():>8.4f} {zero_pct:>7.1f}%")

    # ========== 6. VMD 分解 ==========
    K = VMD_K
    vmd_tensor = np.zeros((N, C, K + 1, T))

    print(f"\n🧬 VMD分解 [{N}, {C}, {K}+1, {T}]...")
    for i in range(N):
        for j in range(C):
            # K=0: 原始信号
            vmd_tensor[i, j, 0, :] = data_array[i, j, :]

            if j >= len(PARAM_CODES):  # 时间特征 → 广播
                for k in range(1, K + 1):
                    vmd_tensor[i, j, k, :] = data_array[i, j, :]
            elif np.std(data_array[i, j, :]) > 1e-6:
                vmd_tensor[i, j, 1:, :] = apply_vmd(data_array[i, j, :], K=K)
        print(f"  站点 {i+1}/{N} ({SELECTED_SITES[i]}) ✅")

    final = torch.tensor(vmd_tensor, dtype=torch.float32)
    print(f"\n最终张量: {final.shape}")
    # 预期: [8, 7, 6, ~3653]

    # ========== 7. 切分 ==========
    train_end = int(T * 0.7)
    val_end = int(T * 0.85)

    splits = {
        'train': final[:, :, :, :train_end],
        'val': final[:, :, :, train_end:val_end],
        'test': final[:, :, :, val_end:]
    }

    torch.save(final, os.path.join(SAVE_DIR, 'input_tensor.pt'))
    for name, tensor in splits.items():
        torch.save(tensor, os.path.join(SAVE_DIR, f'{name}_tensor.pt'))
        print(f"  {name}: {tensor.shape}")

    # 保存配置
    config = {
        'num_nodes': N,
        'num_features': C,
        'vmd_k': K + 1,
        'sites': SELECTED_SITES,
        'param_codes': PARAM_CODES,
        'param_names': PARAM_NAMES,
        'time_features': TIME_FEATURES,
    }
    torch.save(config, os.path.join(SAVE_DIR, 'data_config.pt'))

    print(f"\n🎉 预处理完成！配置: {config}")


if __name__ == "__main__":
    preprocess()