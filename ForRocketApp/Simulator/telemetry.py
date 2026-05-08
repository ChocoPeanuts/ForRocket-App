import os
import numpy as np
import matplotlib.pyplot as plt
import pymap3d as pm

def calc_telemetry(rocket, config, result_dir, output_flags):
    # ユーザー設定（config）から受信点座標を取得
    # もし設定画面になければ、元のUSER INPUTのデフォルト値を使用
    t_cfg = config.get("Telemetry", {})
    rx_lat = t_cfg.get("Rx Lat", 40.248872)
    rx_lon = t_cfg.get("Rx Lon", 140.012000)
    rx_alt = t_cfg.get("Rx Alt", 0.0)

    # df = pd.read_csv(...) は使わず、メモリ上のrocket.resultから直接抽出
    time = np.array(rocket.result.time_log)
    lat = np.array(rocket.result.pos_LLH_log)[:, 0]
    lon = np.array(rocket.result.pos_LLH_log)[:, 1]
    h = np.array(rocket.result.pos_LLH_log)[:, 2]

    # --- 元コードの h.iat[-1] = 0.0 を再現 ---
    h[-1] = 0.0

    # 3D距離・方位角・仰角の計算
    az, el, ran = pm.geodetic2aer(lat, lon, h, rx_lat, rx_lon, rx_alt)

    # 計算結果をrocket.resultクラスに注入（一括CSV出力用）
    rocket.result.ext_dist = ran
    rocket.result.ext_azi = az
    rocket.result.ext_elv = el

    # --- グラフ出力 ---
    if output_flags.get("Graph", True):
        plt.figure('Distance_ReceivePoint')
        plt.plot(time, ran)
        plt.xlabel('Time [sec]')
        plt.ylabel('Distance - 3D [m]')
        plt.grid()
        plt.savefig(os.path.join(result_dir, 'Distance_ReceivePoint.png'))
        plt.close()

        plt.figure('Elevation_ReceivePoint')
        plt.plot(time, el)
        plt.xlabel('Time [sec]')
        plt.ylabel('Elevation [deg]')
        plt.grid()
        plt.savefig(os.path.join(result_dir, 'Elevation_ReceivePoint.png'))
        plt.close()

        plt.figure('Azimuth_ReceivePoint')
        plt.plot(time, az)
        plt.xlabel('Time [sec]')
        plt.ylabel('Azimuth [deg]')
        plt.grid()
        plt.savefig(os.path.join(result_dir, 'Azimuth_ReceivePoint.png'))
        plt.close()