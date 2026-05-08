import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import sys
import os
import datetime
import traceback
import copy
import numpy as np
import pandas as pd
import simplekml
import pymap3d as pm
from scipy import interpolate

LOCAL_DIR = os.path.dirname(os.path.abspath(__file__))
if sys.path[0] != LOCAL_DIR: sys.path.insert(0, LOCAL_DIR)

from Simulator.rocket_param import Rocket
import Simulator.solver as solver
import Simulator.environment as env

# ▼ 風処理と拡張解析のインポート
from make_wind import generate_wind_data
from Simulator.aerodynamics_heating import calc_aero_heating
from Simulator.telemetry import calc_telemetry

def run_single_simulation(config_data, result_dir, output_queue, output_mode="full", quiet=True):
    try:
        output_queue.put((None, "シミュレーション準備中...", 10))
        time_start = datetime.datetime.now()

        # ▼ 風の処理は make_wind.py に完全委譲し、配列として設定に格納！
        output_queue.put((None, "風場データを生成中...", 20))
        config_data['Wind']['Wind Array'] = generate_wind_data(config_data)

        output_queue.put((None, "ロケットインスタンス生成中...", 30))
        rocket = Rocket(config_data, result_dir)

        output_queue.put((None, "計算中...", 50))
        solver.solve_trajectory(rocket)
        rocket.result.process_data(rocket)

        # ▼ 出力フラグの抽出をココに移動！
        out_cfg = config_data.get('Output', {})
        output_flags = {
            "Log": out_cfg.get("CSV", True),
            "Graph": out_cfg.get("PNG", True),
            "KML": out_cfg.get("KML", True)
        }

        # 拡張解析（引数に output_flags を追加して渡す）
        if config_data.get("Heating", {}).get("Enable", False):
            calc_aero_heating(rocket, config_data, result_dir, output_flags)
            
        if config_data.get("Telemetry", {}).get("Enable", False):
            calc_telemetry(rocket, config_data, result_dir, output_flags)

        output_queue.put((None, "結果ファイル出力中...", 80))
        # 引数を output_flags に変更
        rocket.result.output(rocket, config_data, time_start, output_flags)

        output_queue.put((True, f"実行時間: {datetime.datetime.now() - time_start}\nログを作成しました。", result_dir))
    except Exception as e:
        output_queue.put((False, f"エラー: {str(e)}\n{traceback.format_exc()}", result_dir))

def __plot_kml(landing_points, result_dir, name):
    kml = simplekml.Kml()
    for vel_iter in landing_points:
        points = [[p[1], p[0], 0.0] for p in vel_iter]
        points.append(points[0])
        linestring = kml.newlinestring(name=name)
        linestring.coords = points
        linestring.style.linestyle.color = simplekml.Color.orange
    kml.save(os.path.join(result_dir, f'landing_range_{name}.kml'))

def run_multi_simulation(config_data, result_dir, output_queue, quiet=True):
    try:
        start_t = datetime.datetime.now()
        w_cfg = config_data.get('Wind', {})
        w_model = w_cfg.get('Wind Model', 'law')
        
        w_dir_min = w_cfg.get('Dir Min', 0.0)
        w_dir_max = w_cfg.get('Dir Max', 270.0)
        w_dir_step = w_cfg.get('Dir Step', 90.0)
        wind_dir_array = np.arange(w_dir_min, w_dir_max + w_dir_step, w_dir_step)
        
        if w_model == 'law':
            w_vel_min = w_cfg.get('Vel Min', 1.0)
            w_vel_max = w_cfg.get('Vel Max', 5.0)
            w_vel_step = w_cfg.get('Vel Step', 1.0)
            wind_vel_array = np.arange(w_vel_min, w_vel_max + w_vel_step, w_vel_step)
        elif w_model == 'none':
            wind_vel_array, wind_dir_array = np.array([0.0]), np.array([0.0])
        else:
            wind_vel_array = np.array([1])

        total = len(wind_vel_array) * len(wind_dir_array)
        count = 0

        time_apogee_table = np.zeros((len(wind_vel_array), len(wind_dir_array)))
        vel_apogee_table = np.zeros_like(time_apogee_table)
        altitude_apogee_table = np.zeros_like(time_apogee_table)
        downrange_hard_table = np.zeros_like(time_apogee_table)
        downrange_soft_table = np.zeros_like(time_apogee_table)
        vel_max_table = np.zeros_like(time_apogee_table)
        mach_max_table = np.zeros_like(time_apogee_table)
        maxQ_table = np.zeros_like(time_apogee_table)
        time_hard_landing_table = np.zeros_like(time_apogee_table)
        time_sepa2_table = np.zeros_like(time_apogee_table)
        time_soft_landing_table = np.zeros_like(time_apogee_table)
        hard_landing_points = [[0 for _ in range(len(wind_dir_array))] for _ in range(len(wind_vel_array))]
        soft_landing_points = [[0 for _ in range(len(wind_dir_array))] for _ in range(len(wind_vel_array))]

        payload_exist = config_data.get('Payload', {}).get('Payload Exist', False)
        if payload_exist:
            downrange_payload_hard_table = np.zeros_like(time_apogee_table)
            downrange_payload_soft_table = np.zeros_like(time_apogee_table)
            time_payload_hard_landing_table = np.zeros_like(time_apogee_table)
            time_payload_soft_landing_table = np.zeros_like(time_apogee_table)
            payload_hard_landing_points = [[0 for _ in range(len(wind_dir_array))] for _ in range(len(wind_vel_array))]
            payload_soft_landing_points = [[0 for _ in range(len(wind_dir_array))] for _ in range(len(wind_vel_array))]

        for i_vel, v in enumerate(wind_vel_array):
            for j_dir, d in enumerate(wind_dir_array):
                output_queue.put((None, f"計算中... {count+1}/{total}", int((count/total)*100)))
                
                # ▼ ディレクトリ作成と風生成をスマートに連携
                if w_model != 'original':
                    res_dir = os.path.join(result_dir, f'Result_single_vel{v}_dir{d}')
                else:
                    res_dir = os.path.join(result_dir, f'Result_single_dir{d}')
                os.makedirs(res_dir, exist_ok=True)
                
                cfg = copy.deepcopy(config_data)
                
                # ▼ 配列として風データを生成し、直接Rocketに渡す
                cfg['Wind']['Wind Array'] = generate_wind_data(cfg, specific_vel=v, specific_dir=d)
                
                rocket = Rocket(cfg, res_dir)
                solver.solve_trajectory(rocket)
                rocket.result.process_data(rocket)
                
                # ▼ グラフ等を出さない高速設定フラグ
                min_flags = {"Log": False, "Graph": False, "KML": False}
                
                # 追加：Multiモードでも拡張解析を（グラフ無しで）計算させる
                if cfg.get("Heating", {}).get("Enable", False):
                    calc_aero_heating(rocket, cfg, res_dir, min_flags)
                if cfg.get("Telemetry", {}).get("Enable", False):
                    calc_telemetry(rocket, cfg, res_dir, min_flags)
                
                rocket.result.output(rocket, cfg, start_t, min_flags)
                
                # データ抽出
                time_apogee_table[i_vel][j_dir] = rocket.result.time_apogee
                vel_apogee_table[i_vel][j_dir] = rocket.result.vel_apogee
                altitude_apogee_table[i_vel][j_dir] = rocket.result.alt_apogee
                downrange_hard_table[i_vel][j_dir] = rocket.result.downrange_hard_landing
                downrange_soft_table[i_vel][j_dir] = rocket.result.downrange_soft_landing
                vel_max_table[i_vel][j_dir] = rocket.result.vel_max
                mach_max_table[i_vel][j_dir] = rocket.result.Mach_max
                maxQ_table[i_vel][j_dir] = rocket.result.maxQ
                time_hard_landing_table[i_vel][j_dir] = rocket.result.time_hard_landing
                time_sepa2_table[i_vel][j_dir] = rocket.result.time_separation_2nd
                time_soft_landing_table[i_vel][j_dir] = rocket.result.time_soft_landing
                hard_landing_points[i_vel][j_dir] = list(rocket.result.pos_hard_LLH_log[-1, :])
                soft_landing_points[i_vel][j_dir] = list(rocket.result.pos_soft_LLH_log[-1, :])

                if payload_exist:
                    downrange_payload_hard_table[i_vel][j_dir] = rocket.payload.result.downrange_hard_landing
                    downrange_payload_soft_table[i_vel][j_dir] = rocket.payload.result.downrange_soft_landing
                    time_payload_hard_landing_table[i_vel][j_dir] = rocket.payload.result.time_hard_landing
                    time_payload_soft_landing_table[i_vel][j_dir] = rocket.payload.result.time_soft_landing
                    payload_hard_landing_points[i_vel][j_dir] = list(rocket.payload.result.pos_hard_LLH_log[-1, :])
                    payload_soft_landing_points[i_vel][j_dir] = list(rocket.payload.result.pos_soft_LLH_log[-1, :])

                count += 1

        output_queue.put((None, "結果ファイル出力中...", 95))
        
        table_index = wind_vel_array
        table_header = wind_dir_array

        pd.DataFrame(time_apogee_table, index=table_index, columns=table_header).to_csv(result_dir + '/time_apogee.csv')
        pd.DataFrame(vel_apogee_table, index=table_index, columns=table_header).to_csv(result_dir + '/vel_apogee.csv')
        pd.DataFrame(altitude_apogee_table, index=table_index, columns=table_header).to_csv(result_dir + '/altitude_apogee.csv')
        pd.DataFrame(downrange_hard_table, index=table_index, columns=table_header).to_csv(result_dir + '/downrange_hard.csv')
        pd.DataFrame(downrange_soft_table, index=table_index, columns=table_header).to_csv(result_dir + '/downrange_soft.csv')
        pd.DataFrame(vel_max_table, index=table_index, columns=table_header).to_csv(result_dir + '/vel_max.csv')
        pd.DataFrame(mach_max_table, index=table_index, columns=table_header).to_csv(result_dir + '/mach_max.csv')
        pd.DataFrame(maxQ_table, index=table_index, columns=table_header).to_csv(result_dir + '/maxQ.csv')
        pd.DataFrame(time_hard_landing_table, index=table_index, columns=table_header).to_csv(result_dir + '/time_hard_landing.csv')
        pd.DataFrame(time_sepa2_table, index=table_index, columns=table_header).to_csv(result_dir + '/time_sepa_2nd.csv')
        pd.DataFrame(time_soft_landing_table, index=table_index, columns=table_header).to_csv(result_dir + '/time_soft_landing.csv') 
        pd.DataFrame(hard_landing_points, index=table_index, columns=table_header).to_csv(result_dir + '/posLLH_hard.csv')
        pd.DataFrame(soft_landing_points, index=table_index, columns=table_header).to_csv(result_dir + '/posLLH_soft.csv')

        if payload_exist:
            pd.DataFrame(downrange_payload_hard_table, index=table_index, columns=table_header).to_csv(result_dir + '/downrange_payload_hard.csv')
            pd.DataFrame(downrange_payload_soft_table, index=table_index, columns=table_header).to_csv(result_dir + '/downrange_payload_soft.csv')
            pd.DataFrame(time_payload_hard_landing_table, index=table_index, columns=table_header).to_csv(result_dir + '/time_payload_hard_landing.csv')
            pd.DataFrame(time_payload_soft_landing_table, index=table_index, columns=table_header).to_csv(result_dir + '/time_payload_soft_landing.csv')
            pd.DataFrame(payload_hard_landing_points, index=table_index, columns=table_header).to_csv(result_dir + '/posLLH_payload_hard.csv')
            pd.DataFrame(payload_soft_landing_points, index=table_index, columns=table_header).to_csv(result_dir + '/posLLH_payload_soft.csv')

        __plot_kml(hard_landing_points, result_dir, 'hard')
        __plot_kml(soft_landing_points, result_dir, 'soft')
        if payload_exist:
            __plot_kml(payload_hard_landing_points, result_dir, 'payload_hard')
            __plot_kml(payload_soft_landing_points, result_dir, 'payload_soft')
        
        output_queue.put((True, f"Multi完了!\n時間: {datetime.datetime.now() - start_t}", result_dir))
    except Exception as e:
        output_queue.put((False, f"Multiエラー: {str(e)}\n{traceback.format_exc()}", result_dir))

def ensure_unique_directory(base_path):
    p = base_path
    if os.path.exists(p):
        i = 1
        while os.path.exists(f"{base_path}_{i:02d}"): i += 1
        p = f"{base_path}_{i:02d}"
    os.makedirs(p, exist_ok=True)
    return p