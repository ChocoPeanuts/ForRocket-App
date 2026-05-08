import numpy as np
from scipy import interpolate
from scipy.integrate import odeint
import pymap3d.timeconv as pm_timeconv

import Simulator.coordinate as coord
import Simulator.environment as env
from Simulator.result_plot import Result
from Simulator.result_plot import PayloadResult

class Rocket:
    def __init__(self, all_data, result_dir):
        # 共通の保存先
        self.result = Result(result_dir)
        
        # 各セクションを辞書として取得（存在しない場合は空の辞書）
        launch_pad = all_data.get('Launch Pad', {})
        struct     = all_data.get('Structure', {})
        para       = all_data.get('Parachute', {})
        aero       = all_data.get('Aero', {})
        engine     = all_data.get('Engine', {})
        prop       = all_data.get('Propellant', {})
        solver_cfg = all_data.get('Solver', {})
        wind_cfg   = all_data.get('Wind', {})
        payload_all_data = all_data.get('Payload', {})

        # geometory ################################################
        self.L = struct.get('Length [m]', 0.0)
        self.d = struct.get('Diameter [m]', 0.0)
        self.A = 0.25 * np.pi * self.d ** 2

        self.dth = engine.get('Nozzle Throat Diameter [m]', 0.0)
        self.eps = engine.get('Nozzle Expansion Ratio', 0.0)
        self.Ath = 0.25 * np.pi * self.dth ** 2
        self.Ae = self.Ath * self.eps
        self.de = np.sqrt(self.Ae * 4.0 / np.pi) if self.Ae > 0 else 0.0
        
        self.d_out_f = prop.get('Fuel Outside Diameter [m]', 0.0)
        self.d_port_f = prop.get('Fuel Inside Diameter [m]', 0.0)
        self.L_f = prop.get('Fuel Length [m]', 0.0)
        ############################################################

        # Mass parameter ###########################################
        self.m_dry = struct.get('Dry Mass [kg]', 0.0)
        self.m0_f = prop.get('Fuel Mass Before Burn [kg]', 0.0)
        self.m0_ox = prop.get('Oxidizer Mass [kg]', 0.0)
        self.m0_p = self.m0_ox + self.m0_f
        self.ms = self.m_dry - self.m0_f
        self.m0 = self.ms + self.m0_ox
        self.delta_mf = prop.get('Delta Fuel Mass [kg]', 0.0)
        self.mf_after = self.m0_f - self.delta_mf
        ############################################################

        # Thrust, SL ###############################################
        thrust_file_exist = engine.get('File Exist', False)
        if thrust_file_exist:
            thrust_file = engine.get('Thrust File')
            thrust_array_raw = np.loadtxt(thrust_file, delimiter=',', skiprows=1, usecols=(0, 1))
            time_array = thrust_array_raw[:, 0]
            thrust_values = thrust_array_raw[:, 1]
            
            # 1G Cut 
            index = (thrust_values > (self.ms + self.m0_f + self.m0_ox) * 9.80665).argmax()
            thrust_array = thrust_values[index:]
            time_array = time_array[index:] - time_array[index]
            
            self.ref_thrust = np.max(thrust_array) if thrust_array.size > 0 else 0.0
            self.thrust = interpolate.interp1d(time_array, thrust_array, kind='linear', bounds_error=False, fill_value=(0.0, 0.0))
            self.total_impulse = np.sum(thrust_array[1:] * (time_array[1:] - time_array[:-1]))
        else:
            burn_time = engine.get('Burn Time [sec]', 1.0)
            const_thrust = engine.get('Constant Thrust [N]', 0.0)
            time_array = np.arange(0.0, burn_time + 0.01, 0.01)
            thrust_array = np.array([const_thrust] * time_array.size)
            self.ref_thrust = const_thrust
            self.thrust = interpolate.interp1d(time_array, thrust_array, kind='linear', bounds_error=False, fill_value=(0.0, 0.0))
            self.total_impulse = round(const_thrust * burn_time)

        self.burn_time = engine.get('Burn Time [sec]', 0.0)
        self.Isp = engine.get('Isp [sec]', 1.0)
        ############################################################

        # Mass interpolate #########################################
        self.mdot_f_val = prop.get('Fuel Mass Flow Rate [kg/s]', 0.0)
        mdot_p_log = thrust_array / (self.Isp * 9.80665)
        self.mdot_p = interpolate.interp1d(time_array, mdot_p_log, kind='linear', bounds_error=False, fill_value=(0.0, 0.0))
        
        time_array_mdotf = np.arange(0.0, self.burn_time + 0.01, 0.01)
        mdot_f_log = np.array([self.mdot_f_val] * len(time_array_mdotf))
        self.mdot_f = interpolate.interp1d(time_array_mdotf, mdot_f_log, kind='linear', bounds_error=False, fill_value=(0.0, 0.0))
        
        mdot_ox_log = np.zeros_like(time_array)
        for i in range(len(time_array)):
            mdot_ox_log[i] = mdot_p_log[i] - self.mdot_f(time_array[i])
        self.mdot_ox = interpolate.interp1d(time_array, mdot_ox_log, kind='linear', bounds_error=False, fill_value=(0.0, 0.0))

        # Fuel mass ODE
        mf_log_ode = odeint(lambda x, t: -self.mdot_f(t), self.m0_f, time_array)
        mf_log = mf_log_ode.flatten()
        if len(mf_log) > 0 and self.mf_after > 0:
            if np.abs((mf_log[-1] - self.mf_after) / self.mf_after) > 0.05:
                print('Warning!! fuel mass at burn out is not matching')
        self.mf = interpolate.interp1d(time_array, mf_log, kind='linear', bounds_error=False, fill_value=(mf_log[0], mf_log[-1]))

        # Oxidizer mass ODE
        mox_log_ode = odeint(lambda x, t: -self.mdot_ox(t), self.m0_ox, time_array)
        mox_log = np.where(mox_log_ode.flatten() >= 0.0, mox_log_ode.flatten(), 0.0)
        self.mox = interpolate.interp1d(time_array, mox_log, kind='linear', bounds_error=False, fill_value=(mox_log[0], 0.0))

        mp_log = mf_log + mox_log
        self.mp = interpolate.interp1d(time_array, mp_log, kind='linear', bounds_error=False, fill_value=(mp_log[0], mp_log[-1]))

        m_log = self.ms + mp_log
        self.m = interpolate.interp1d(time_array, m_log, kind='linear', bounds_error=False, fill_value=(m_log[0], m_log[-1]))
        self.m_burnout = m_log[-1]
        ############################################################

        # Center of Gravity parameter ##############################
        self.Lcg_dry = struct.get('Dry Length-C.G. [m]', 0.0)
        self.Lcg0_ox = struct.get('Initial Oxidizer Length-C.G. [m]', 0.0)
        self.Lcg_f = struct.get('Fuel Length-C.G. [m]', 0.0)
        self.Lcg_s = (self.m_dry * self.Lcg_dry - self.m0_f * self.Lcg_f) / self.ms if self.ms != 0 else 0.0
        self.L_motor = struct.get('Length End-to-Tank [m]', 0.0)
        self.Lcg0_p = (self.m0_ox * self.Lcg0_ox + self.m0_f * self.Lcg_f) / self.m0_p if self.m0_p != 0 else 0.0
        self.Lcg0 = (self.ms * self.Lcg_s + self.m0_p * self.Lcg0_p) / self.m0 if self.m0 != 0 else 0.0

        Lcg_ox_log = self.L_motor + (mox_log / self.m0_ox) * (self.Lcg0_ox - self.L_motor) if self.m0_ox != 0 else np.full_like(mox_log, self.L_motor)
        Lcg_p_log = (mf_log * self.Lcg_f + mox_log * Lcg_ox_log) / mp_log
        Lcg_log = (mp_log * Lcg_p_log + self.ms * self.Lcg_s) / m_log
        self.Lcg_ox = interpolate.interp1d(time_array, Lcg_ox_log, kind='linear', bounds_error=False, fill_value=(Lcg_ox_log[0], Lcg_ox_log[-1]))
        self.Lcg_p = interpolate.interp1d(time_array, Lcg_p_log, kind='linear', bounds_error=False, fill_value=(Lcg_p_log[0], Lcg_p_log[-1]))
        self.Lcg = interpolate.interp1d(time_array, Lcg_log, kind='linear', bounds_error=False, fill_value=(Lcg_log[0], Lcg_log[-1]))
        ############################################################

        # Launcher lug parameter ######################################
        self.tipoff_exist = struct.get('Tip-Off Calculation Exist', False)
        if self.tipoff_exist:
            self.upper_lug = struct.get('Upper Launch Lug [m]', 0.0)
            self.lower_lug = struct.get('Lower Launch Lug [m]', 0.0)
        else:
            self.lower_lug = self.Lcg0
            self.upper_lug = self.lower_lug + 0.1
        ############################################################

        # Inertia Moment parameter #################################
        self.Ij0_dry_roll = struct.get('Dry Inertia-Moment Roll-Axis [kg*m^2]', 0.0)
        self.Ij0_dry_pitch = struct.get('Dry Inertia-Moment Pitch-Axis [kg*m^2]', 0.0)
        Ij_f_pitch_log = mf_log * ((self.d_port_f ** 2 + self.d_out_f ** 2) / 4.0 + self.L_f / 3.0) / 4.0
        Ij_f_roll_log = mf_log * (self.d_port_f ** 2 + self.d_out_f ** 2) / 8.0
        
        Ij_dry_pitch_log = self.Ij0_dry_pitch + self.m_dry * np.abs(Lcg_log - self.Lcg_dry) ** 2
        Ij_f_pitch_log += mf_log * np.abs(Lcg_log - self.Lcg_f) ** 2
        Ij_pitch_log = Ij_dry_pitch_log - (Ij_f_pitch_log[0] - Ij_f_pitch_log)
        Ij_roll_log = self.Ij0_dry_roll - (Ij_f_roll_log[0] - Ij_f_roll_log)
        
        self.Ij_pitch = interpolate.interp1d(time_array, Ij_pitch_log, kind='linear', bounds_error=False, fill_value=(Ij_pitch_log[0], Ij_pitch_log[-1]))
        self.Ij_roll = interpolate.interp1d(time_array, Ij_roll_log, kind='linear', bounds_error=False, fill_value=(Ij_roll_log[0], Ij_roll_log[-1]))
        
        # Avoid division by zero in Ijdot
        safe_mf_log = np.where(mf_log != 0, mf_log, 1e-9)
        Ijdot_f_pitch_log = Ij_f_pitch_log * self.mdot_f(time_array) / safe_mf_log
        Ijdot_f_roll_log = Ij_f_roll_log * self.mdot_f(time_array) / safe_mf_log
        self.Ijdot_f_pitch = interpolate.interp1d(time_array, Ijdot_f_pitch_log, kind='linear', bounds_error=False, fill_value=(Ijdot_f_pitch_log[0], Ijdot_f_pitch_log[-1]))
        self.Ijdot_f_roll = interpolate.interp1d(time_array, Ijdot_f_roll_log, kind='linear', bounds_error=False, fill_value=(Ijdot_f_roll_log[0], Ijdot_f_roll_log[-1]))
        ############################################################

        # Aero parameter ###########################################
        Cd_file_exist = aero.get('Cd File Exist', False)
        if Cd_file_exist:
            Cd_file = aero.get('Cd File')
            Cd_array = np.loadtxt(Cd_file, delimiter=',', skiprows=1)
            self.Cd = interpolate.interp1d(Cd_array[:,0], Cd_array[:,1], kind='linear', bounds_error=False, fill_value=(Cd_array[0,1], Cd_array[-1,1]))
        else:
            Mach_array = np.arange(0.0, 21.0, 1.0)
            Cd_array = np.array([aero.get('Constant Cd', 0.0)] * Mach_array.size)
            self.Cd = interpolate.interp1d(Mach_array, Cd_array, kind='linear', bounds_error=False, fill_value=(Cd_array[0], Cd_array[-1]))

        Lcp_file_exist = aero.get('Lcp File Exist', False)
        if Lcp_file_exist:
            Lcp_file = aero.get('Lcp File')
            Lcp_array = np.loadtxt(Lcp_file, delimiter=',', skiprows=1)
            Lcp_array[:,1] = self.L - Lcp_array[:,1]
            self.Lcp = interpolate.interp1d(Lcp_array[:,0], Lcp_array[:,1], kind='linear', bounds_error=False, fill_value=(Lcp_array[0,1], Lcp_array[-1,1]))
        else:
            Mach_array = np.arange(0.0, 21.0, 1.0)
            const_lcp = aero.get('Constant Length-C.P. from Nosetip [m]', 0.0)
            Lcp_array = np.array([self.L - const_lcp] * Mach_array.size)
            self.Lcp = interpolate.interp1d(Mach_array, Lcp_array, kind='linear', bounds_error=False, fill_value=(Lcp_array[0], Lcp_array[-1]))

        CNa_file_exist = aero.get('CNa File Exist', False)
        if CNa_file_exist:
            CNa_file = aero.get('CNa File')
            CNa_array = np.loadtxt(CNa_file, delimiter=',', skiprows=1)
            self.CNa = interpolate.interp1d(CNa_array[:,0], CNa_array[:,1], kind='linear', bounds_error=False, fill_value=(CNa_array[0,1], CNa_array[-1,1]))
        else:
            Mach_array = np.arange(0.0, 21.0, 1.0)
            const_cna = aero.get('Constant Normal Coefficient CNa', 0.0)
            CNa_array = np.array([const_cna] * Mach_array.size)
            self.CNa = interpolate.interp1d(Mach_array, CNa_array, kind='linear', bounds_error=False, fill_value=(CNa_array[0], CNa_array[-1]))

        self.Clp = aero.get('Roll Dumping Moment Coefficient Clp', 0.0)
        if self.Clp > 0.0: self.Clp *= -1.0
        self.Cmq = aero.get('Pitch Dumping Moment Coefficient Cmq', 0.0)
        if self.Cmq > 0.0: self.Cmq *= -1.0
        self.Cnr = self.Cmq
        ############################################################

        # Parachute parameter ######################################
        self.timer_mode = para.get('Timer Mode', False)
        self.CdS1 = para.get('1st Parachute CdS [m2]', 0.0)
        self.para2_exist = para.get('2nd Parachute Exist', False)
        if self.para2_exist:
            self.CdS2 = para.get('2nd Parachute CdS [m2]', 0.0)
            self.alt_sepa2 = para.get('2nd Parachute Opening Altitude [m]', 0.0)
        else:
            self.CdS2 = 0.0
            self.alt_sepa2 = 0.0

        if self.timer_mode:
            self.t_1st = para.get('1st Timer [s]', 0.0)
            self.t_2nd_min = para.get('2nd Timer Min [s]', 0.0)
            self.t_2nd_max = para.get('2nd Timer Max [s]', 0.0)
        else:
            self.t_1st = 0.0
            self.t_2nd_min = 0.0
            self.t_2nd_max = 9999.0
        ############################################################

        # for Solver #########################################
        self.auto_end = solver_cfg.get('Auto End Time', True)
        self.end_time = solver_cfg.get('End Time [sec]', 0.0)
        self.time_step = solver_cfg.get('Time Step [sec]', 0.01)
        ################################################

        # Initial Condition #############################
        self.azimuth0 = launch_pad.get('Launch Azimuth [deg]', 0.0)
        self.elevation0 = launch_pad.get('Launch Elevation [deg]', 0.0)
        
        launch_date_str = launch_pad.get('Date')
        self.launch_date = pm_timeconv.str2dt(launch_date_str) if launch_date_str else None
        
        self.pos0_LLH = launch_pad.get('Site', [0.0, 0.0, 0.0])
        self.launcher_rail = launch_pad.get('Launcher Rail Length [m]', 0.0)

        self.input_mag_dec = launch_pad.get('Input Magnetic Azimuth', False)
        if self.input_mag_dec:
            self.mag_dec = env.magnetic_declination(self.pos0_LLH[0], self.pos0_LLH[1])
            self.azimuth0 -= self.mag_dec
            if self.azimuth0 < 0.0: self.azimuth0 += 360.0
        ################################################

        # Wind #########################################
        if 'Wind Array' in wind_cfg:
            wind_array = wind_cfg['Wind Array']
            alt_array = wind_array[:, 0]
            wind_speed_array = wind_array[:, 1]
            wind_direction_array = wind_array[:, 2].copy()
        elif wind_cfg.get('Wind File Exist', False):
            wind_file = wind_cfg.get('Wind File')
            wind_array = np.loadtxt(wind_file, delimiter=',', skiprows=1, usecols=(0, 1, 2))
            alt_array = wind_array[:, 0]
            wind_speed_array = wind_array[:, 1]
            wind_direction_array = wind_array[:, 2].copy()
        else:
            alt_array = [0.0, 10000.0, 20000.0]
            wind_speed_array = [0.0, 0.0, 0.0]
            wind_direction_array = [0.0, 0.0, 0.0]

        # ▼ 出力時に result.py に引き渡すための保管用変数
        self.wind_array_log = np.c_[alt_array, wind_speed_array, wind_direction_array]

        if self.input_mag_dec:
            for i in range(len(wind_direction_array)):
                wind_direction_array[i] -= self.mag_dec
                if wind_direction_array[i] < 0.0: wind_direction_array[i] += 360.0

        self.wind_speed = interpolate.interp1d(alt_array, wind_speed_array, kind='linear', bounds_error=False, fill_value=(wind_speed_array[0], wind_speed_array[-1]))
        self.wind_direction = interpolate.interp1d(alt_array, wind_direction_array, kind='linear', bounds_error=False, fill_value=(wind_direction_array[0], wind_direction_array[-1]))
        ################################################

        # Payload #########################################
        self.payload_exist = payload_all_data.get('Payload Exist', False)
        if self.payload_exist:
            self.payload = Payload(
                payload_all_data.get('Mass [kg]', 0.0),
                payload_all_data.get('Parachute CdS [m2]', 0.0),
                result_dir,
                payload_all_data.get('body_Cd', 0.0),
                payload_all_data.get('body_area[m^2]', 0.0),
                payload_all_data.get('side_Cd', 0.0),
                payload_all_data.get('side_area[m^2]', 0.0)
            )

class Payload:
    def __init__(self, mass, CdS, result_dir, body_Cd, body_area, side_Cd, side_area):
        self.result = PayloadResult(result_dir)
        self.mass = mass
        self.CdS = CdS
        self.body_Cd = body_Cd
        self.body_area = body_area
        self.side_Cd = side_Cd
        self.side_area = side_area