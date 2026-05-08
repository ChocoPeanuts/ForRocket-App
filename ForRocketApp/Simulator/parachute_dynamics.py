import datetime
import numpy as np
# import pymap3d as pm

import Simulator.coordinate as coord
import Simulator.environment as env

def parachute_dynamics(x, t, rocket):
    pos_ECI = x[0:3]
    vel_ECI = x[3:6]

    DCM_ECI2ECEF = coord.DCM_ECI2ECEF(t)    
    pos_ECEF = DCM_ECI2ECEF.dot(pos_ECI)
    pos_LLH = coord.ECEF2LLH(pos_ECEF)
    # pos_LLH = pm.ecef2geodetic(pos_ECEF[0], pos_ECEF[1], pos_ECEF[2])
    
    altitude = pos_LLH[2]
    DCM_ECEF2NED = coord.DCM_ECEF2NED(pos_LLH)
    vel_ECEF = coord.vel_ECI2ECEF(vel_ECI, DCM_ECI2ECEF, pos_ECI)
    vel_NED = DCM_ECEF2NED.dot(vel_ECEF)
    vel_mag = np.linalg.norm(vel_NED)
    
    g_NED = np.array([0.0, 0.0, env.gravity(altitude)])
    Ta, Pa, rho, Cs = env.std_atmo(altitude)
    if rocket.timer_mode:
        if t > rocket.t_2nd_max or (altitude <= rocket.alt_sepa2 and t > rocket.t_2nd_min):
            CdS = rocket.CdS1 + rocket.CdS2
        else:
            CdS = rocket.CdS1
    else:
        CdS = rocket.CdS1 + rocket.CdS2 if altitude <= rocket.alt_sepa2 else rocket.CdS1
    
    if vel_mag > 1e-3:  # ゼロ除算防止
        drag_NED = -0.5 * rho * CdS * vel_mag * vel_NED
    else:
        drag_NED = np.zeros(3)

    acc_NED = drag_NED / rocket.m_burnout + g_NED
    acc_ECI = DCM_ECI2ECEF.transpose().dot(DCM_ECEF2NED.transpose().dot(acc_NED))

    wind_NED = env.Wind_NED(rocket.wind_speed(altitude), rocket.wind_direction(altitude))    
    vel_NED = vel_NED + wind_NED
    vel_ecef = DCM_ECEF2NED.transpose().dot(vel_NED)
    vel_ECI = coord.vel_ECEF2ECI(vel_ecef, DCM_ECI2ECEF, pos_ECI)
    
    dx = np.zeros(6)
    dx[0:3] = vel_ECI
    dx[3:6] = acc_ECI

    return dx

def payload_parachute_dynamics(x, t, rocket):
    pos_ECI = x[0:3]
    vel_ECI = x[3:6]

    DCM_ECI2ECEF = coord.DCM_ECI2ECEF(t)    
    pos_ECEF = DCM_ECI2ECEF.dot(pos_ECI)
    pos_LLH = coord.ECEF2LLH(pos_ECEF)
    # pos_LLH = pm.ecef2geodetic(pos_ECEF[0], pos_ECEF[1], pos_ECEF[2])
    
    altitude = pos_LLH[2]
    DCM_ECEF2NED = coord.DCM_ECEF2NED(pos_LLH)
    vel_ECEF = coord.vel_ECI2ECEF(vel_ECI, DCM_ECI2ECEF, pos_ECI)
    vel_NED = DCM_ECEF2NED.dot(vel_ECEF)
    #vel_decent = vel_NED[2]
    
    Ta, Pa, rho, Cs = env.std_atmo(altitude)
    ####################変更部分########################
    # 相対速度（ペイロード速度 − 風速）で抗力を計算
    wind_NED = env.Wind_NED(rocket.wind_speed(altitude), rocket.wind_direction(altitude))
    vel_air_NED = vel_NED - wind_NED  # ← 空気に対する相対速度
    ###################################################
    vel_norm = np.linalg.norm(vel_air_NED)
    if vel_norm != 0:
        drag_NED = -0.5 * rho * rocket.payload.CdS * vel_air_NED * vel_norm
    else:
        drag_NED = np.zeros(3)

    g_NED = np.array([0.0, 0.0, env.gravity(altitude)])
    
    acc_NED = drag_NED / rocket.payload.mass + g_NED

    #drag_NED = np.array([0, 0, -0.5 * rho * vel_decent * np.abs(vel_decent) * rocket.payload.CdS])
    acc_NED = drag_NED / rocket.payload.mass + g_NED
    acc_ECI = DCM_ECI2ECEF.transpose().dot(DCM_ECEF2NED.transpose().dot(acc_NED))

    wind_NED = env.Wind_NED(rocket.wind_speed(altitude), rocket.wind_direction(altitude))    
    vel_NED = vel_NED + wind_NED
    vel_ecef = DCM_ECEF2NED.transpose().dot(vel_NED)
    vel_ECI = coord.vel_ECEF2ECI(vel_ecef, DCM_ECI2ECEF, pos_ECI)
    
    dx = np.zeros(6)
    dx[0:3] = vel_ECI
    dx[3:6] = acc_ECI

    return dx

def payload_dynamics(x, t, rocket):
    pos_ECI = x[0:3]
    vel_ECI = x[3:6]

    DCM_ECI2ECEF = coord.DCM_ECI2ECEF(t)    
    pos_ECEF = DCM_ECI2ECEF.dot(pos_ECI)
    pos_LLH = coord.ECEF2LLH(pos_ECEF)
    
    altitude = pos_LLH[2]
    DCM_ECEF2NED = coord.DCM_ECEF2NED(pos_LLH)
    vel_ECEF = coord.vel_ECI2ECEF(vel_ECI, DCM_ECI2ECEF, pos_ECI)
    vel_NED = DCM_ECEF2NED.dot(vel_ECEF)
    
    Ta, Pa, rho, Cs = env.std_atmo(altitude)

    g_NED = np.array([0.0, 0.0, env.gravity(altitude)])

    ######## --- 変更部分 ---#########
    # 風速（NED座標系）を1回だけ取得
    wind_NED = env.Wind_NED(rocket.wind_speed(altitude), rocket.wind_direction(altitude))

    # 大気相対速度
    v_rel_NED = vel_NED - wind_NED
    v_rel_mag = np.linalg.norm(v_rel_NED)

    # --- 縦方向と横方向に分解 ---
    v_vert = np.array([0.0, 0.0, v_rel_NED[2]])   # 鉛直成分
    v_horiz = np.array([v_rel_NED[0], v_rel_NED[1], 0.0])  # 水平成分

    # ペイロード形状パラメータ
    Cd_front = rocket.payload.body_Cd      # 正面抗力係数（例: 0.8）
    A_front  = rocket.payload.body_area    # 正面投影面積（円断面）

    Cd_side  = rocket.payload.side_Cd      # 側面抗力係数（例: 1.0〜1.2）
    A_side   = rocket.payload.side_area    # 側面投影面積（高さ×直径）

    # 抗力計算
    drag_vert = -0.5 * rho * Cd_front * A_front * np.linalg.norm(v_vert) * v_vert
    drag_horiz = -0.5 * rho * Cd_side * A_side * np.linalg.norm(v_horiz) * v_horiz

    drag_NED = drag_vert + drag_horiz



    # 加速度（抗力＋重力）
    acc_NED = drag_NED / rocket.payload.mass + g_NED

    acc_ECI = DCM_ECI2ECEF.transpose().dot(DCM_ECEF2NED.transpose().dot(acc_NED))
    vel_NED_ground = vel_NED + wind_NED
    vel_ecef = DCM_ECEF2NED.transpose().dot(vel_NED_ground)
    vel_ECI = coord.vel_ECEF2ECI(vel_ecef, DCM_ECI2ECEF, pos_ECI)
    ##################################################################
    dx = np.zeros(6)
    dx[0:3] = vel_ECI
    dx[3:6] = acc_ECI

    return dx