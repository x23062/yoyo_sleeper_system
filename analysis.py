import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

plt.rcParams['font.family'] = 'Hiragino Sans'


# ===== 移動平均 =====
def moving_average(x, w=21):
    return np.convolve(x, np.ones(w)/w, mode='same')


# ===== 連続True区間抽出 =====
def extract_regions(mask):
    regions = []
    in_region = False
    start = 0
    for i, val in enumerate(mask):
        if val and not in_region:
            start = i
            in_region = True
        elif not val and in_region:
            regions.append((start, i))
            in_region = False
    if in_region:
        regions.append((start, len(mask)-1))
    return regions


# ===== メイン解析関数 =====
def analyze_files(acc_path, gyro_path):
    os.makedirs("static", exist_ok=True)

    # =======================
    # CSV読み込み
    # =======================
    acc = pd.read_csv(acc_path)
    gyro = pd.read_csv(gyro_path)

    time = (acc["time"] - acc["time"].iloc[0]) / 1000
    ax, ay, az = acc["x"], acc["y"], acc["z"]
    gx, gy, gz = gyro["x"], gyro["y"], gyro["z"]

    acc_norm = np.sqrt(ax**2 + ay**2 + az**2)
    smooth = moving_average(acc_norm)

    # =======================
    # 安定区間検出
    # =======================
    diff = np.abs(np.diff(smooth, prepend=smooth[0]))
    stable_mask = diff < 1.6
    regions = extract_regions(stable_mask)

    if len(regions) < 3:
        return {"error": "安定区間が十分検出できません"}

    stop1_idx, sleep_idx, stop2_idx = regions[0], regions[1], regions[2]
    throw_idx = (stop1_idx[1], sleep_idx[0])
    catch_idx = (sleep_idx[1], stop2_idx[0])

    # 時刻変換
    stop1 = (time.iloc[stop1_idx[0]], time.iloc[stop1_idx[1]])
    sleep = (time.iloc[sleep_idx[0]], time.iloc[sleep_idx[1]])
    stop2 = (time.iloc[stop2_idx[0]], time.iloc[stop2_idx[1]])
    throw = (time.iloc[throw_idx[0]], time.iloc[throw_idx[1]])
    catch = (time.iloc[catch_idx[0]], time.iloc[catch_idx[1]])

    throw_section = acc_norm.iloc[throw_idx[0]:throw_idx[1]]
    catch_section = acc_norm.iloc[catch_idx[0]:catch_idx[1]]

    throw_max = float(throw_section.max())
    throw_time = float(time.iloc[throw_section.idxmax()])
    catch_max = float(catch_section.max())

    sleep_duration = sleep[1] - sleep[0]

    # =======================
    # グラフ描画
    # =======================
    plt.figure(figsize=(10, 5))
    plt.plot(time, acc_norm, color="dimgray", alpha=0.7, label="加速度ノルム")
    plt.plot(time, smooth, color="black", linewidth=2, label="平滑化")

    plt.axvspan(*stop1, color='gray', alpha=0.2, label="停止①")
    plt.axvspan(*throw, color='orange', alpha=0.4, label="投げ下ろし")
    plt.axvspan(*sleep, color='royalblue', alpha=0.3, label="スリープ")
    plt.axvspan(*catch, color='green', alpha=0.4, label="キャッチ")
    plt.axvspan(*stop2, color='gray', alpha=0.2, label="停止②")

    plt.axvline(throw_time, color="red", linestyle=":", label="最大加速度時刻")

    plt.title("自動セグメンテーション結果")
    plt.xlabel("Time [s]")
    plt.ylabel("加速度ノルム [m/s²]")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("static/result.png")
    plt.close()

    # =======================
    # 結果出力（元コード形式）
    # =======================
    result = {
        "stop1": stop1,
        "throw": throw,
        "sleep": sleep,
        "catch": catch,
        "stop2": stop2,
        "sleep_duration": float(sleep_duration),
        "throw_max": throw_max,
        "throw_time": throw_time,
        "catch_max": catch_max
    }

    print("---- 自動検出結果 ----")
    print(f"停止①: {stop1[0]:.2f}〜{stop1[1]:.2f} s")
    print(f"投げ下ろし: {throw[0]:.2f}〜{throw[1]:.2f} s")
    print(f"スリープ: {sleep[0]:.2f}〜{sleep[1]:.2f} s")
    print(f"キャッチ: {catch[0]:.2f}〜{catch[1]:.2f} s")
    print(f"停止②: {stop2[0]:.2f}〜{stop2[1]:.2f} s")
    print(f"スリープ時間: {sleep_duration:.2f} s")
    print(f"投げ下ろし最大ノルム: {throw_max:.2f} m/s² (時刻: {throw_time:.2f} s)")
    print(f"キャッチ最大ノルム: {catch_max:.2f} m/s²\n")

    return result
