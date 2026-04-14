"""
download_robust.py — 稳健的数据下载脚本
解决: SSL错误 + 数据覆盖率低
"""
import dataretrieval.nwis as nwis
import pandas as pd
import numpy as np
import time
import os

# ==========================================
# 扩大候选站点范围（美国东部水质数据较全的大站）
# ==========================================
CANDIDATE_SITES = [
    # Potomac 流域
    '01646500', '01638500', '01636500',
    # Chesapeake Bay 周边（水质监测密集区）
    '01668000', '01674500', '01673000',
    # Susquehanna 流域
    '01570500', '01576000', '01578310',
    # James River
    '02035000', '02037500',
    # Delaware River
    '01463500', '01474500',
    # Rappahannock
    '01668000',
    # 更多备选
    '01491000', '02042500', '01654000',
    '01589440', '01589035', '01585200',
    '01586000', '01594440', '01578310',
]

# 去重
CANDIDATE_SITES = list(dict.fromkeys(CANDIDATE_SITES))

PARAM_CODES = ['00060', '00010', '00300', '00400']
PARAM_NAMES = {'00060': 'Flow', '00010': 'WaterTemp',
               '00300': 'DO', '00400': 'pH'}
START_DATE = '2015-01-01'
END_DATE = '2024-12-31'


def download_with_retry(site, max_retries=3, delay=10):
    """带重试的下载（解决SSL错误）"""
    for attempt in range(max_retries):
        try:
            df, _ = nwis.get_dv(
                sites=site,
                parameterCd=PARAM_CODES,
                start=START_DATE,
                end=END_DATE
            )
            return df
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"    ⏳ 重试 {attempt + 2}/{max_retries}，等待{delay}秒...")
                time.sleep(delay)
                delay *= 2  # 指数退避
            else:
                print(f"    ❌ 最终失败: {e}")
                return None


def check_coverage(df, site):
    """检查单个站点的数据覆盖率"""
    coverage = {}
    for code in PARAM_CODES:
        matched = [c for c in df.columns if code in c and '_cd' not in c]
        if matched:
            pct = df[matched[0]].notna().mean() * 100
            if pct > 10:  # 覆盖率>10%才算有效
                coverage[PARAM_NAMES[code]] = round(pct, 1)
    return coverage


def find_and_download():
    """搜索最佳站点并下载"""
    os.makedirs('./data/raw', exist_ok=True)

    print("=" * 60)
    print("🔍 搜索数据覆盖率最高的水质监测站")
    print(f"候选站点: {len(CANDIDATE_SITES)} 个")
    print(f"目标参数: {list(PARAM_NAMES.values())}")
    print("=" * 60)

    results = []

    for i, site in enumerate(CANDIDATE_SITES):
        print(f"\n[{i + 1}/{len(CANDIDATE_SITES)}] 检查站点 {site}...")

        df = download_with_retry(site, max_retries=3, delay=5)

        if df is None or df.empty:
            print(f"  ❌ 无数据")
            continue

        coverage = check_coverage(df, site)
        num_params = len(coverage)
        avg = sum(coverage.values()) / max(num_params, 1)

        results.append({
            'site': site,
            'df': df,
            'coverage': coverage,
            'num_params': num_params,
            'avg': avg,
            'rows': len(df)
        })

        print(f"  ✅ {len(df)}行 | {num_params}个参数 | "
              f"平均覆盖率 {avg:.1f}% | {coverage}")

        # 每5个站点暂停一下，避免被限流
        if (i + 1) % 5 == 0:
            print("  💤 暂停5秒避免限流...")
            time.sleep(5)

    # ==========================================
    # 排序：优先选参数多的，其次选覆盖率高的
    # ==========================================
    results.sort(key=lambda x: (x['num_params'], x['avg']), reverse=True)

    print("\n" + "=" * 60)
    print("🏆 站点排名（按参数数量和覆盖率）:")
    print(f"{'排名':<4} {'站点':<12} {'参数数':<6} {'覆盖率':<8} {'详情'}")
    print("-" * 60)

    for i, r in enumerate(results):
        print(f"{i + 1:<4} {r['site']:<12} {r['num_params']:<6} "
              f"{r['avg']:<8.1f} {r['coverage']}")

    # ==========================================
    # 选择最佳的8个站点
    # ==========================================
    # 策略：至少要有2个水质参数（流量+1个水质）
    qualified = [r for r in results if r['num_params'] >= 2]

    if len(qualified) < 4:
        print(f"\n⚠️ 只有 {len(qualified)} 个站点有多参数数据")
        print("放宽条件：包含只有流量的站点")
        selected = results[:8]
    else:
        selected = qualified[:8]

    print(f"\n✅ 选中 {len(selected)} 个站点:")
    for r in selected:
        print(f"  {r['site']}: {r['coverage']}")

    # ==========================================
    # 合并并保存
    # ==========================================
    all_dfs = []
    selected_sites = []

    for r in selected:
        df = r['df'].add_prefix(f"S{r['site']}_")
        all_dfs.append(df)
        selected_sites.append(r['site'])

    full_df = pd.concat(all_dfs, axis=1)
    save_path = './data/raw/water_quality.csv'
    full_df.to_csv(save_path)

    # 保存选中的站点列表
    import json
    with open('./data/raw/selected_sites.json', 'w') as f:
        json.dump({
            'sites': selected_sites,
            'coverage': {r['site']: r['coverage'] for r in selected}
        }, f, indent=2)

    print(f"\n💾 数据保存至 {save_path}")
    print(f"   形状: {full_df.shape}")
    print(f"   站点列表保存至 selected_sites.json")

    return selected_sites


if __name__ == "__main__":
    sites = find_and_download()