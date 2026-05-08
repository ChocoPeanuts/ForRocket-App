import numpy as np
import os

def make_law_wind(height_ref, vel_ref, dir_ref, exp_a, alt_max):
    """べき乗則に従う風データを生成する"""
    def law_method(alt):
        if height_ref == 0: return vel_ref
        return vel_ref * (alt / height_ref) ** (1 / exp_a)

    base = np.cos(np.arange(0.0, 0.5*np.pi, 0.005))
    alt_array = alt_max * (1 - base)
    
    vel_array = law_method(alt_array)
    dir_array = np.zeros_like(alt_array) + dir_ref

    return alt_array, vel_array, dir_array

def generate_wind_data(config_data, specific_vel=None, specific_dir=None):
    """【修正】ファイル出力せず、メモリ上の配列(NumPy)として返す"""
    w_cfg = config_data.get('Wind', {})
    w_model = w_cfg.get('Wind Model', 'law')
    
    if w_model in ('law', 'none'):
        v = specific_vel if specific_vel is not None else (w_cfg.get('Vel Min', 1.0) if w_model == 'law' else 0.0)
        d = specific_dir if specific_dir is not None else (w_cfg.get('Dir Min', 0.0) if w_model == 'law' else 0.0)
        alt_max = w_cfg.get('Altitude Max', 10000.0)
        ref_h = w_cfg.get('Ref Height', 4.0)
        exp = w_cfg.get('Exponent', 6.0)
        
        alt, vel, d_arr = make_law_wind(ref_h, v, d, exp, alt_max)
        return np.c_[alt, vel, d_arr]
        
    else: # オリジナル風データ読み込みの場合
        wind_original = np.loadtxt(w_cfg.get('Wind File', ''), delimiter=',', skiprows=1, usecols=(0, 1, 2))
        d = specific_dir if specific_dir is not None else w_cfg.get('Dir Min', 0.0)
        return np.c_[wind_original[:,0], wind_original[:,1], np.full_like(wind_original[:,0], d)]

if __name__ == '__main__':
    alt, vel, d = make_law_wind(4.0, 3.0, 180.0, 6.0, 500.0)
    np.savetxt('wind.csv', np.c_[alt, vel, d], delimiter=',', fmt='%0.4f', comments='', header='alt,vel,dir')
    print("wind.csv generated for testing.")