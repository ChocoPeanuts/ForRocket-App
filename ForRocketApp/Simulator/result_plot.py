import numpy as np
import pandas as pd
import datetime
import matplotlib.pyplot as plt
import simplekml
import pymap3d.vincenty as vincenty

import Simulator.coordinate as coord

plt.rcParams['savefig.bbox'] = 'tight'

class Result:
    def __init__(self, result_dir):
        self.result_dir = result_dir

    def __make_log(self, rocket):
        pos_onlauncher_ECEF_log = np.array([coord.DCM_ECEF2NED(rocket.pos0_LLH).transpose().dot(pos) for pos in self.pos_onlauncher_NED_log])
        self.pos_onlauncer_LLH_log = np.array([coord.ECEF2LLH(pos) for pos in pos_onlauncher_ECEF_log])
        self.downrange_log = np.array([vincenty.vdist(rocket.pos0_LLH[0], rocket.pos0_LLH[1], pos[0], pos[1]) for pos in self.pos_LLH_log])[:, 0]
        self.vel_AIR_BODYframe_abs_log = np.array([np.linalg.norm(vel) for vel in self.vel_AIR_BODYframe_log])
        DCM_NED2BODY_log = np.array([coord.DCM_NED2BODY_quat(quat) for quat in self.quat_log])
        self.attitude_log = np.array([coord.quat2euler(DCM) for DCM in DCM_NED2BODY_log])
        DCM_ECEF2NED_log = np.array([coord.DCM_ECEF2NED(pos) for pos in self.pos_LLH_log])
        self.pos_NED_log = np.array([DCM.dot(pos_ECEF - self.pos_ECEF_log[0]) for pos_ECEF, DCM in zip(self.pos_ECEF_log, DCM_ECEF2NED_log)])

        self.pos_decent_ECEF_log = np.array([coord.DCM_ECI2ECEF(t).dot(pos_ECI) for pos_ECI, t in zip(self.pos_decent_ECI_log, self.time_decent_log)])
        self.pos_decent_LLH_log = np.array([coord.ECEF2LLH(pos) for pos in self.pos_decent_ECEF_log])
        self.vel_decent_NED_log = np.array([coord.DCM_ECEF2NED(rocket.pos0_LLH).dot(coord.vel_ECI2ECEF(vel_eci, coord.DCM_ECI2ECEF(t), pos_eci)) for vel_eci, t, pos_eci in zip(self.vel_decent_ECI_log, self.time_decent_log, self.pos_decent_ECI_log)])
        self.downrange_decent_log = np.array([vincenty.vdist(rocket.pos0_LLH[0], rocket.pos0_LLH[1], pos[0], pos[1]) for pos in self.pos_decent_LLH_log])[:, 0]

        self.pos_hard_LLH_log = self.pos_LLH_log

        index = np.argmax(self.time_log > self.time_decent_log[0])

        self.pos_soft_LLH_log = np.r_[self.pos_LLH_log[:index, :], self.pos_decent_LLH_log]

        self.downrange_half_log = np.array([vincenty.vdist(rocket.pos0_LLH[0], rocket.pos0_LLH[1], pos[0], pos[1]) for pos in self.pos_LLH_half_log])[:, 0]

    def __post_event(self, rocket):
        # Launch Clear
        self.time_launch_clear = self.time_onlauncher_log[-1]
        self.acc_gauge_launch_clear = rocket.thrust(self.time_launch_clear) / rocket.m(self.time_launch_clear)
        self.vel_launch_clear = coord.DCM_NED2BODY_quat(self.quat_onlauncher_log[-1, :]).dot(self.vel_onlauncher_NED_log[-1, :])[0]
        
        # Apogee
        index_apogee = np.argmax(self.pos_LLH_log[:, 2])
        self.time_apogee = self.time_log[index_apogee]
        self.alt_apogee = self.pos_LLH_log[index_apogee, 2]
        self.downrange_apogee = self.downrange_log[index_apogee]
        self.vel_apogee = self.vel_AIR_BODYframe_abs_log[index_apogee]

        # Max Q/Drag/Vel
        index = np.argmax(self.dynamic_pressure_log[:index_apogee])
        self.time_maxQ = self.time_log[index]
        self.alt_maxQ = self.pos_LLH_log[index, 2]
        self.maxQ = self.dynamic_pressure_log[index]
        index = np.argmax(self.vel_AIR_BODYframe_log[:index_apogee, 0])
        self.time_vel_max = self.time_log[index]
        self.alt_vel_max = self.pos_LLH_log[index, 2]
        self.vel_max = self.vel_AIR_BODYframe_log[index, 0]
        index = np.argmax(self.Mach_log[:index_apogee])
        self.time_Mach_max = self.time_log[index]
        self.alt_Mach_max = self.pos_LLH_log[index, 2]
        self.Mach_max = self.Mach_log[index]

        # Ballistic Landing
        self.time_hard_landing = self.time_log[-1]
        self.downrange_hard_landing = self.downrange_log[-1]
        self.vel_hard_landing = np.linalg.norm(coord.DCM_ECEF2NED(self.pos_hard_LLH_log[-1, :]).dot(coord.vel_ECI2ECEF(self.vel_ECI_log[-1, :], coord.DCM_ECI2ECEF(self.time_log[-1]), self.pos_ECI_log[-1, :])))

        # Decent Landing
        self.time_soft_landing = self.time_decent_log[-1]
        self.downrange_soft_landing = self.downrange_decent_log[-1]
        self.vel_soft_landing = coord.DCM_ECEF2NED(self.pos_soft_LLH_log[-1, :]).dot(coord.vel_ECI2ECEF(self.vel_decent_ECI_log[-1, :], coord.DCM_ECI2ECEF(self.time_decent_log[-1]), self.pos_decent_ECI_log[-1, :]))[2]

        # 2nd Separation
        if rocket.timer_mode:
            index_sepa2 = np.min([np.argmax(self.time_decent_log > rocket.t_2nd_max), np.max([np.argmax(self.pos_decent_LLH_log[:, 2] <= rocket.alt_sepa2), np.argmax(self.time_decent_log > rocket.t_2nd_min)])])
        else:
            index_sepa2 = np.argmax(self.pos_decent_LLH_log[:, 2] <= rocket.alt_sepa2)
        self.time_separation_2nd = self.time_decent_log[index_sepa2]
        self.vel_decent_1st = coord.DCM_ECEF2NED(self.pos_soft_LLH_log[index_sepa2, :]).dot(coord.vel_ECI2ECEF(self.vel_decent_ECI_log[index_sepa2, :], coord.DCM_ECI2ECEF(self.time_decent_log[index_sepa2]), self.pos_decent_ECI_log[index_sepa2, :]))[2]

        # 1st Separation
        self.time_separation_1st = self.time_decent_log[0]
        self.vel_separation_1st = coord.DCM_ECEF2NED(self.pos_decent_LLH_log[0, :]).dot(coord.vel_ECI2ECEF(self.vel_decent_ECI_log[0, :], coord.DCM_ECI2ECEF(self.time_decent_log[0]), self.pos_decent_ECI_log[0, :]))[2]

    def __post_kml(self,rocket):
        kml = simplekml.Kml(open=1)
        log_LLH = []
        log_LLH.append([rocket.pos0_LLH[1],rocket.pos0_LLH[0], rocket.pos0_LLH[2]])
        for i in range(len(self.pos_hard_LLH_log[:,2])):
            if 0 == i % 10:
                log_LLH.append([self.pos_hard_LLH_log[i,1], self.pos_hard_LLH_log[i,0], self.pos_hard_LLH_log[i,2]])
        line = kml.newlinestring()
        line.style.linestyle.width = 5
        line.style.linestyle.color = simplekml.Color.red
        line.extrude = 1
        line.altitudemode = simplekml.AltitudeMode.absolute
        line.coords = log_LLH
        line.style.linestyle.colormode = simplekml.ColorMode.random
        kml.save(self.result_dir + '/hard_trajectory.kml')

        kml = simplekml.Kml(open=1)
        log_LLH = []
        log_LLH.append([rocket.pos0_LLH[0],rocket.pos0_LLH[1], rocket.pos0_LLH[2]])
        for i in range(len(self.pos_soft_LLH_log[:,2])):
            if 0 == i % 10:
                log_LLH.append([self.pos_soft_LLH_log[i,1], self.pos_soft_LLH_log[i,0], self.pos_soft_LLH_log[i,2]])
        line = kml.newlinestring()
        line.style.linestyle.width = 5
        line.style.linestyle.color = simplekml.Color.red
        line.extrude = 1
        line.altitudemode = simplekml.AltitudeMode.absolute
        line.coords = log_LLH
        line.style.linestyle.colormode = simplekml.ColorMode.random
        kml.save(self.result_dir + '/soft_trajectory.kml')
    
    def __post_log(self):
        df = pd.DataFrame({'lat': [self.pos_hard_LLH_log[-1,0], self.pos_soft_LLH_log[-1,0]],
                           'lon': [self.pos_hard_LLH_log[-1,1], self.pos_soft_LLH_log[-1,1]]},
                             index=['hard', 'soft'])
        df.to_csv(self.result_dir+'/landing_point.csv')

        n = len(self.time_log)
        ext_q_conv = getattr(self, 'ext_q_conv', np.zeros(n))
        ext_q_rad = getattr(self, 'ext_q_rad', np.zeros(n))
        ext_T_surf = getattr(self, 'ext_T_surface', np.zeros(n))
        ext_thick = getattr(self, 'ext_thickness', np.zeros(n))
        ext_dist = getattr(self, 'ext_dist', np.zeros(n))
        ext_azi = getattr(self, 'ext_azi', np.zeros(n))
        ext_elv = getattr(self, 'ext_elv', np.zeros(n))

        output_array = np.c_[
            self.time_log,
            self.Ta_log,
            self.Pa_log,
            self.rho_log,
            self.mdot_p_log,
            self.mdot_f_log,
            self.mdot_ox_log,
            self.mf_log,
            self.mox_log,
            self.mp_log,
            self.m_log,
            self.Lcg_p_log,
            self.Lcg_log,
            self.Lcp_log,
            self.Ij_log,
            self.moment_aero_log,
            self.moment_aero_dumping_log,
            self.moment_jet_dumping_log,
            self.moment_log,
            self.omega_log,
            self.quat_log,
            np.rad2deg(self.alpha_log),
            np.rad2deg(self.beta_log),
            self.attitude_log,
            self.thrust_log,
            self.Isp_log,
            self.drag_log,
            self.normal_log,
            self.F_aero_WIND_log,
            self.F_aero_BODY_log,
            self.g_NED_log,
            self.force_BODY_log,
            self.acc_BODY_log,
            self.acc_ECI_log,
            self.vel_AIR_BODYframe_log,
            self.vel_AIR_BODYframe_abs_log,
            self.Cs_log,
            self.Mach_log,
            self.dynamic_pressure_log,
            self.vel_ECI_log,
            self.vel_ECEF_log,
            self.vel_NED_log,
            self.pos_ECI_log,
            self.pos_ECEF_log,
            self.pos_LLH_log,
            self.downrange_log,
            self.pos_NED_log,
            # ▼ ここから拡張解析のデータを追加
            ext_q_conv,
            ext_q_rad,
            ext_T_surf,
            ext_thick,
            ext_dist,
            ext_azi,
            ext_elv
        ]
        header = 'time,temp_air,press_air,rho_air,'\
                 'mdot_propellant,mdot_fuel,mdot_oxidizer,mass_fuel,mass_oxidizer,mass_propellant,mass,C.G._propellant,C.G.,C.P.,inertia_moment_x,inertia_moment_y,inertia_moment_z,'\
                 'moment_aero_x,moment_aero_y,moment_aero_z,moment_aero_dumping_x,moment_aero_dumping_y,moment_aero_dumping_z,moment_jet-dumping_x,moment_jet-dumping_y,moment_jet-dumping_z,'\
                 'moment_x,moment_y,moment_z,omega_x,omega_y,omega_z,quat0,quat1,quat2,quat3,alpha,beta,azimuth,elevation,roll,'\
                 'thrust,Isp,drag,normal,force_aero_wind_x,force_aero_wind_y,force_aero_wind_z,force_aero_body_x,force_aero_body_y,force_aero_body_z,'\
                 'gravity_NED_x,gravity_NED_y,gravity_NED_z,force_body_x,force_body_y,force_body_z,'\
                 'acc_body_x,acc_body_y,acc_body_z,acc_ECI_x,acc_ECI_y,acc_ECI_z,'\
                 'vel_air_body_x,vel_air_body_y,vel_air_body_z,vel_air_abs,SoundSpeed,Mach,dynamic_pressure,'\
                 'vel_ECI_x,vel_ECI_y,vel_ECI_z,vel_ECEF_x,vel_ECEF_y,vel_ECEF_z,vel_NED_x,vel_NED_y,vel_NED_z,'\
                 'pos_ECI_x,pos_ECI_y,pos_ECI_z,pos_ECEF_x,pos_ECEF_y,pos_ECEF_z,pos_LLH_x,pos_LLH_y,pos_LLH_z,downrange,pos_NED_x,pos_NED_y,pos_NED_z,'\
                 'q_conv,q_rad,T_surface,thickness,dist_Receive,azi_Receive,elv_Receive'
        np.savetxt(self.result_dir + '/log.csv', output_array, delimiter=',', header= header, comments='', fmt='%0.6f')

    def __post_graph(self, rocket):
        plt.close('all')

        plt.figure('Mass')
        plt.plot(self.time_log, self.mf_log, label='mass fuel')
        plt.plot(self.time_log, self.mox_log, label='mass oxidizer')
        plt.plot(self.time_log, self.m_log, label='mass all')
        plt.xlabel('Time [sec]')
        plt.ylabel('Mass [kg]')
        plt.xlim(left=0.0)
        plt.grid()
        plt.legend()
        plt.savefig(self.result_dir + '/Mass.png')

        plt.figure('C.G./C.P.')
        plt.plot(self.time_log, (self.Lcg_log / rocket.L) * 100.0, label='C.G.')
        plt.plot(self.time_log, (self.Lcp_log / rocket.L) * 100.0, label='C.P.')
        plt.xlabel('Time [sec]')
        plt.ylabel('From End [%]')
        plt.xlim(left=0.0)
        plt.grid()
        plt.legend()
        plt.savefig(self.result_dir + '/CG_CP.png')

        plt.figure('Anglar Velocity')
        plt.plot(self.time_log, self.omega_log[:, 0], label='BODY-X')
        plt.plot(self.time_log, self.omega_log[:, 1], label='BODY-Y')
        plt.plot(self.time_log, self.omega_log[:, 2], label='BODY-Z')
        plt.xlabel('Time [sec]')
        plt.ylabel('Anglar Velocity [rad/s]')
        plt.xlim(left=0.0)
        plt.grid()
        plt.legend()
        plt.savefig(self.result_dir + '/AnglarVelocity.png')

        plt.figure('Attitude')
        plt.plot(self.time_log, self.attitude_log[:, 0], label='azimuth')
        plt.plot(self.time_log, self.attitude_log[:, 1], label='elevation')
        plt.plot(self.time_log, self.attitude_log[:, 2], label='roll')
        plt.plot(self.time_log, np.rad2deg(self.alpha_log), label='alpha')
        plt.plot(self.time_log, np.rad2deg(self.beta_log), label='beta')
        plt.xlabel('Time [sec]')
        plt.ylabel('Attitude [deg]')
        plt.ylim(bottom=-180, top=180)
        plt.xlim(left=0.0)
        plt.grid()
        plt.legend()
        plt.savefig(self.result_dir + '/Attitude.png')

        plt.figure('Force')
        plt.plot(self.time_log, self.thrust_log, label='thrust')
        plt.plot(self.time_log, self.drag_log, label='drag')
        plt.xlabel('Time [sec]')
        plt.ylabel('Force [N]')
        plt.xlim(left=0.0)
        plt.grid()
        plt.legend()
        plt.savefig(self.result_dir + '/Force.png')

        plt.figure('Air Velocity')
        plt.plot(self.time_log, self.vel_AIR_BODYframe_log[:, 0], label='BODY-X')
        plt.plot(self.time_log, self.vel_AIR_BODYframe_log[:, 1], label='BODY-Y')
        plt.plot(self.time_log, self.vel_AIR_BODYframe_log[:, 2], label='BODY-Z')
        plt.xlabel('Time [sec]')
        plt.ylabel('Air Velocity [m/s]')
        plt.xlim(left=0.0)
        plt.grid()
        plt.legend()
        plt.savefig(self.result_dir + '/AirVelocity.png')

        plt.figure('Mach Number')
        plt.plot(self.time_log, self.Mach_log, label='Mach number')
        plt.xlabel('Time [sec]')
        plt.ylabel('Mach Number [-]')
        plt.xlim(left=0.0)
        plt.grid()
        plt.legend()
        plt.savefig(self.result_dir + '/Mach.png')

        plt.figure('Dynamic Pressure')
        plt.plot(self.time_log, self.dynamic_pressure_log / 1000.0, label='dynamic pressure')
        plt.xlabel('Time [sec]')
        plt.ylabel('Dynamic Pressure [kPa]')
        plt.xlim(left=0.0)
        plt.grid()
        plt.legend()
        plt.savefig(self.result_dir + '/Dynamicpressure.png')

        plt.figure('Body Acceleration')
        plt.plot(self.time_log, self.acc_BODY_log[:, 0], label='BODY-X')
        plt.plot(self.time_log, self.acc_BODY_log[:, 1], label='BODY-Y')
        plt.plot(self.time_log, self.acc_BODY_log[:, 2], label='BODY-Z')
        plt.xlabel('Time [sec]')
        plt.ylabel('Acceleration [m/s^2]')
        plt.xlim(left=0.0)
        plt.grid()
        plt.legend()
        plt.savefig(self.result_dir + '/Acceleration_BODY.png')

        plt.figure('ECI Acceleration')
        plt.plot(self.time_log, self.acc_ECI_log[:, 0], label='ECI-X')
        plt.plot(self.time_log, self.acc_ECI_log[:, 1], label='ECI-Y')
        plt.plot(self.time_log, self.acc_ECI_log[:, 2], label='ECI-Z')
        plt.xlabel('Time [sec]')
        plt.ylabel('Acceleration [m/s^2]')
        plt.xlim(left=0.0)
        plt.grid()
        plt.legend()
        plt.savefig(self.result_dir + '/Acceleration_ECI.png')

        plt.figure('ECI Velocity')
        plt.plot(self.time_log, self.vel_ECI_log[:, 0], label='ECI-X')
        plt.plot(self.time_log, self.vel_ECI_log[:, 1], label='ECI-Y')
        plt.plot(self.time_log, self.vel_ECI_log[:, 2], label='ECI-Z')
        plt.xlabel('Time [sec]')
        plt.ylabel('Velocity [m/s]')
        plt.xlim(left=0.0)
        plt.grid()
        plt.legend()
        plt.savefig(self.result_dir + '/Velocity_ECI.png')

        plt.figure('NED Velocity')
        plt.plot(self.time_log, self.vel_NED_log[:, 0], label='NED-X')
        plt.plot(self.time_log, self.vel_NED_log[:, 1], label='NED-Y')
        plt.plot(self.time_log, self.vel_NED_log[:, 2], label='NED-Z')
        plt.xlabel('Time [sec]')
        plt.ylabel('Velocity [m/s]')
        plt.xlim(left=0.0)
        plt.grid()
        plt.legend()
        plt.savefig(self.result_dir + '/Velocity_NED.png')

        plt.figure('ECEF Velocity')
        plt.plot(self.time_log, self.vel_ECEF_log[:, 0], label='ECEF-X')
        plt.plot(self.time_log, self.vel_ECEF_log[:, 1], label='ECEF-Y')
        plt.plot(self.time_log, self.vel_ECEF_log[:, 2], label='ECEF-Z')
        plt.xlabel('Time [sec]')
        plt.ylabel('Velocity [m/s]')
        plt.xlim(left=0.0)
        plt.grid()
        plt.legend()
        plt.savefig(self.result_dir + '/Velocity_ECEF.png')

        plt.figure('NED Position')
        plt.plot(self.time_log, self.pos_NED_log[:, 0], label='NED-X')
        plt.plot(self.time_log, self.pos_NED_log[:, 1], label='NED-Y')
        plt.plot(self.time_log, self.pos_NED_log[:, 2], label='NED-Z')
        plt.xlabel('Time [sec]')
        plt.ylabel('Position [m]')
        plt.xlim(left=0.0)
        plt.grid()
        plt.legend()
        plt.savefig(self.result_dir + '/Position_NED.png')

        plt.figure('ECI Position')
        plt.plot(self.time_log, self.pos_ECI_log[:, 0] / 1e3, label='ECI-X')
        plt.plot(self.time_log, self.pos_ECI_log[:, 1] / 1e3, label='ECI-Y')
        plt.plot(self.time_log, self.pos_ECI_log[:, 2] / 1e3, label='ECI-Z')
        plt.xlabel('Time [sec]')
        plt.ylabel('Position [km]')
        plt.xlim(left=0.0)
        plt.grid()
        plt.legend()
        plt.savefig(self.result_dir + '/Position_ECI.png')

        plt.figure('ECEF Position')
        plt.plot(self.time_log, self.pos_ECEF_log[:, 0] / 1e3, label='ECEF-X')
        plt.plot(self.time_log, self.pos_ECEF_log[:, 1] / 1e3, label='ECEF-Y')
        plt.plot(self.time_log, self.pos_ECEF_log[:, 2] / 1e3, label='ECEF-Z')
        plt.xlabel('Time [sec]')
        plt.ylabel('Position [km]')
        plt.xlim(left=0.0)
        plt.grid()
        plt.legend()
        plt.savefig(self.result_dir + '/Position_ECEF.png')

        plt.figure('Trajectory')
        plt.plot(self.downrange_log, self.pos_LLH_log[:,2])
        plt.xlabel('Downrange [m]')
        plt.ylabel('Altitude [m]')
        plt.xlim(left=0.0)
        plt.grid()
        plt.savefig(self.result_dir + '/Trajectory.png')

        plt.figure('Decent Trajectory')
        plt.plot(self.downrange_decent_log, self.pos_decent_LLH_log[:,2])
        plt.plot(self.downrange_half_log, self.pos_LLH_half_log[:,2])
        plt.xlabel('Downrange [m]')
        plt.ylabel('Altitude [m]')
        plt.grid()
        plt.savefig(self.result_dir + '/DecentTrajectory.png')

        plt.figure('NED Decent Velocity')
        plt.plot(self.time_decent_log, self.vel_decent_NED_log[:, 0], label='NED-X')
        plt.plot(self.time_decent_log, self.vel_decent_NED_log[:, 1], label='NED-Y')
        plt.plot(self.time_decent_log, self.vel_decent_NED_log[:, 2], label='NED-Z')
        plt.xlabel('Time [sec]')
        plt.ylabel('Velocity [m/s]')
        plt.xlim(left=0.0)
        plt.grid()
        plt.legend()
        plt.savefig(self.result_dir + '/DecentVelocity_NED.png')

    def __post_summary(self, rocket, config_data, time_start):
        """【新設】サマリーテキストの出力処理"""
        with open(self.result_dir + "/input_and_summary.txt", "w", encoding="utf-8") as f:
            f.write(f"実行日時: {time_start.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("="*50 + "\n【計算結果サマリー】\n")
            
            try:
                if rocket.input_mag_dec:
                    f.write(f"Initial True Azimuth, {round(rocket.azimuth0, 2)}, [deg]\n")
                    f.write(f"Initial Magnetic Azimuth, {round(rocket.azimuth0 + rocket.mag_dec, 2)}, [deg]\n")
                else:
                    f.write(f"Initial True Azimuth, {round(rocket.azimuth0, 2)}, [deg]\n")
                
                f.write(f"Launcher Clear X+, {round(self.time_launch_clear, 3)}, [s]\n")
                f.write(f"Launcher Clear Acceleration, {round(self.acc_gauge_launch_clear / 9.80665, 3)}, [G]\n")
                f.write(f"Launcher Clear Velocity, {round(self.vel_launch_clear, 3)}, [m/s]\n")
                f.write(f"Max Q X+, {round(self.time_maxQ, 3)}, [s]\n")
                f.write(f"Max Q Altitude, {round(self.alt_maxQ, 3)}, [m]\n")
                f.write(f"Max Q, {round(self.maxQ / 1000.0, 3)}, [kPa]\n")
                f.write(f"Max Speed X+, {round(self.time_vel_max, 3)}, [s]\n")
                f.write(f"Max Speed Altitude, {round(self.alt_vel_max, 3)}, [m]\n")
                f.write(f"Max Speed, {round(self.vel_max, 3)}, [m/s]\n")
                f.write(f"Max Mach Number X+, {round(self.time_Mach_max, 3)}, [s]\n")
                f.write(f"Max Mach Number Altitude, {round(self.alt_Mach_max, 3)}, [m]\n")
                f.write(f"Max Mach Number, {round(self.Mach_max, 3)}, [-]\n")
                f.write(f"Apogee X+, {round(self.time_apogee, 3)}, [s]\n")
                f.write(f"Apogee Altitude, {round(self.alt_apogee, 3)}, [m]\n")
                f.write(f"Apogee Downrange, {round(self.downrange_apogee, 3)}, [m]\n")
                f.write(f"Apogee Air Velocity, {round(self.vel_apogee, 3)}, [m/s]\n")
                f.write(f"Hard Landing X+, {round(self.time_hard_landing, 3)}, [s]\n")
                f.write(f"Hard Landing Downrange, {round(self.downrange_hard_landing, 3)}, [m]\n")
                f.write(f"Hard Landing Velocity, {round(self.vel_hard_landing, 3)}, [m/s]\n")
                f.write(f"Hard Landing Point, {self.pos_hard_LLH_log[-1, 0:2]}\n")
                f.write(f"1st Parachute Opening X+, {round(self.time_separation_1st, 3)}, [s]\n")
                
                if rocket.para2_exist:
                    f.write(f"2nd Parachute Opening X+, {round(self.time_separation_2nd, 3)}, [s]\n")
                    f.write(f"2nd Parachute Opening Velocity, {round(self.vel_decent_1st, 3)}, [m/s]\n")
                
                f.write(f"Soft Landing X+, {round(self.time_soft_landing, 3)}, [s]\n")
                f.write(f"Soft Landing Downrange, {round(self.downrange_soft_landing, 3)}, [m]\n")
                f.write(f"Soft Landing Velocity, {round(self.vel_soft_landing, 3)}, [m/s]\n")
                f.write(f"Soft Landing Point, {self.pos_soft_LLH_log[-1, 0:2]}\n")

                if rocket.payload_exist:
                    pr = rocket.payload.result
                    f.write("-" * 30 + "\n【Payload結果】\n")
                    f.write(f"Payload Hard Landing X+, {round(pr.time_hard_landing, 3)}, [s]\n")
                    f.write(f"Payload Hard Landing Downrange, {round(pr.downrange_hard_landing, 3)}, [m]\n")
                    f.write(f"Payload Hard Landing Velocity, {round(pr.vel_hard_landing, 3)}, [m/s]\n")
                    f.write(f"Payload Hard Landing Point, {pr.pos_hard_LLH_log[-1, 0:2]}\n")
                    f.write(f"Payload Soft Landing X+, {round(pr.time_soft_landing, 3)}, [s]\n")
                    f.write(f"Payload Soft Landing Downrange, {round(pr.downrange_soft_landing, 3)}, [m]\n")
                    f.write(f"Payload Soft Landing Velocity, {round(pr.vel_soft_landing, 3)}, [m/s]\n")
                    f.write(f"Payload Soft Landing Point, {pr.pos_soft_LLH_log[-1, 0:2]}\n")
                    if hasattr(self, 'ext_T_surface'):
                        f.write("-" * 30 + "\n【拡張解析: 空力加熱】\n")
                        f.write(f"Max Surface Temperature, {round(np.max(self.ext_T_surface), 2)}, [K]\n")
                        max_q = np.max(self.ext_q_conv + self.ext_q_rad)
                        f.write(f"Max Total Heat Flux, {round(max_q / 1e6, 3)}, [MW/m^2]\n")
                        f.write(f"Final Nose Thickness, {round(self.ext_thickness[-1]*1000, 3)}, [mm]\n")

                    if hasattr(self, 'ext_dist'):
                        f.write("-" * 30 + "\n【拡張解析: テレメトリ】\n")
                        f.write(f"Max LOS Distance, {round(np.max(self.ext_dist), 2)}, [m]\n")
                        f.write(f"Max Elevation, {round(np.max(self.ext_elv), 2)}, [deg]\n")
            except Exception as e:
                f.write(f"サマリー取得中にエラーが発生しました: {e}\n")

            f.write("\n" + "="*50 + "\n【GUI入力データ】\n" + "-"*50 + "\n")
            for k, v in config_data.items():
                f.write(f"[{k}]\n")
                if isinstance(v, dict):
                    for sub_k, sub_v in v.items():
                        if sub_k == 'Wind Array':
                            f.write(f"  {sub_k}: <Data Hidden>\n")
                        else:
                            f.write(f"  {sub_k}: {sub_v}\n")
                f.write("\n")

    def process_data(self, rocket):
        self.__make_log(rocket)
        self.__post_event(rocket)
        if rocket.payload_exist:
            rocket.payload.result.process_data(rocket)

    def output(self, rocket, config_data, time_start, output_flags):
        # サマリー(txt)は常に重要なので、フラグに関わらず必ず出力
        self.__post_summary(rocket, config_data, time_start)

        # 各フラグの状態をチェックして出力（.getの第2引数は、設定がない場合のデフォルト値）
        if output_flags.get("Log", True):
            np.savetxt(self.result_dir + '/wind.csv', rocket.wind_array_log, delimiter=',', header='alt[m],vel[m/s],dir[deg]', fmt='%0.4f', comments='')
            self.__post_log()

        if output_flags.get("Graph", True):
            self.__post_graph(rocket)

        if output_flags.get("KML", True):
            self.__post_kml(rocket)

        # ペイロード側にもフラグをそのまま渡す
        if rocket.payload_exist:
            rocket.payload.result.output(rocket, output_flags)

class PayloadResult:
    def __init__(self, result_dir):
        self.result_dir = result_dir

    def __make_log(self,rocket):
        pos_onlauncher_ECEF_log = np.array([coord.DCM_ECEF2NED(rocket.pos0_LLH).transpose().dot(pos) for pos in self.pos_onlauncher_NED_log])
        self.pos_onlauncer_LLH_log = np.array([coord.ECEF2LLH(pos) for pos in pos_onlauncher_ECEF_log])
        self.downrange_log = np.array([vincenty.vdist(rocket.pos0_LLH[0], rocket.pos0_LLH[1], pos[0], pos[1]) for pos in self.pos_LLH_log])[:, 0]

        self.pos_decent_ECEF_log = np.array([coord.DCM_ECI2ECEF(t).dot(pos_ECI) for pos_ECI, t in zip(self.pos_decent_ECI_log, self.time_decent_log)])
        self.pos_decent_LLH_log = np.array([coord.ECEF2LLH(pos) for pos in self.pos_decent_ECEF_log])
        self.downrange_decent_log = np.array([vincenty.vdist(rocket.pos0_LLH[0], rocket.pos0_LLH[1], pos[0], pos[1]) for pos in self.pos_decent_LLH_log])[:, 0]
        
        index = np.argmax(self.time_log > self.time_decent_log[0])
        self.pos_hard_LLH_log = np.r_[self.pos_LLH_half_log, self.pos_LLH_log]
        self.pos_soft_LLH_log = np.r_[self.pos_LLH_half_log, self.pos_decent_LLH_log]

        self.downrange_half_log = np.array([vincenty.vdist(rocket.pos0_LLH[0], rocket.pos0_LLH[1], pos[0], pos[1]) for pos in self.pos_LLH_half_log])[:, 0]

    def __post_event(self):
        self.time_hard_landing = self.time_log[-1]
        self.downrange_hard_landing = self.downrange_log[-1]
        self.vel_hard_landing = np.linalg.norm(coord.DCM_ECEF2NED(self.pos_hard_LLH_log[-1, :]).dot(coord.vel_ECI2ECEF(self.vel_ECI_log[-1, :], coord.DCM_ECI2ECEF(self.time_log[-1]), self.pos_ECI_log[-1, :])))
        self.time_soft_landing = self.time_decent_log[-1]
        self.downrange_soft_landing = self.downrange_decent_log[-1]
        self.vel_soft_landing = coord.DCM_ECEF2NED(self.pos_soft_LLH_log[-1, :]).dot(coord.vel_ECI2ECEF(self.vel_decent_ECI_log[-1, :], coord.DCM_ECI2ECEF(self.time_decent_log[-1]), self.pos_decent_ECI_log[-1, :]))[2]

    def __post_log(self):
        df = pd.DataFrame({'lat': [self.pos_hard_LLH_log[-1,0], self.pos_soft_LLH_log[-1,0]],
                           'lon': [self.pos_hard_LLH_log[-1,1], self.pos_soft_LLH_log[-1,1]]},
                             index=['hard', 'soft'])
        df.to_csv(self.result_dir+'/Payload_landing_point.csv')

        txt = open(self.result_dir + '/Payload_result.txt', mode='w')
        txt.writelines(['Payload Hard Landing X+,', str(round(self.time_hard_landing, 3)), '[s]\n'])
        txt.writelines(['Payload Hard Landing Downrange,', str(round(self.downrange_hard_landing, 3)), '[m]\n'])
        txt.writelines(['Payload Hard Landing Velocity,', str(round(self.vel_hard_landing, 3)), '[m/s]\n'])
        txt.writelines(['Payload Hard Landing Point,', str(self.pos_hard_LLH_log[-1, 0:2]), '\n'])

        txt.writelines(['Payload Soft Landing X+,', str(round(self.time_soft_landing, 3)), '[s]\n'])
        txt.writelines(['Payload Soft Landing Downrange,', str(round(self.downrange_soft_landing, 3)), '[m]\n'])
        txt.writelines(['Payload Soft Landing Velocity,', str(round(self.vel_soft_landing, 3)), '[m/s]\n'])
        txt.writelines(['Payload Soft Landing Point,', str(self.pos_soft_LLH_log[-1, 0:2]), '\n'])
        txt.close()

    def __post_kml(self):
        kml = simplekml.Kml(open=1)
        log_LLH = []
        for i in range(len(self.pos_hard_LLH_log[:,2])):
            if 0 == i % 10:
                log_LLH.append([self.pos_hard_LLH_log[i,1], self.pos_hard_LLH_log[i,0], self.pos_hard_LLH_log[i,2]])
        line = kml.newlinestring()
        line.style.linestyle.width = 5
        line.style.linestyle.color = simplekml.Color.red
        line.extrude = 1
        line.altitudemode = simplekml.AltitudeMode.absolute
        line.coords = log_LLH
        line.style.linestyle.colormode = simplekml.ColorMode.random
        kml.save(self.result_dir + '/payload_hard_trajectory.kml')

        kml = simplekml.Kml(open=1)
        log_LLH = []
        for i in range(len(self.pos_soft_LLH_log[:,2])):
            if 0 == i % 10:
                log_LLH.append([self.pos_soft_LLH_log[i,1], self.pos_soft_LLH_log[i,0], self.pos_soft_LLH_log[i,2]])
        line = kml.newlinestring()
        line.style.linestyle.width = 5
        line.style.linestyle.color = simplekml.Color.red
        line.extrude = 1
        line.altitudemode = simplekml.AltitudeMode.absolute
        line.coords = log_LLH
        line.style.linestyle.colormode = simplekml.ColorMode.random
        kml.save(self.result_dir + '/payload_soft_trajectory.kml')

    def __post_graph(self):
        plt.close('all')

        plt.figure('Payload_Trajectory')
        plt.plot(self.downrange_log, self.pos_LLH_log[:,2])
        plt.plot(self.downrange_half_log, self.pos_LLH_half_log[:,2])
        plt.xlabel('Downrange [m]')
        plt.ylabel('Altitude [m]')
        plt.xlim(left=0.0)
        plt.grid()
        plt.savefig(self.result_dir + '/Payload_Trajectory.png')

        plt.figure('Payload_Decent_Trajectory')
        plt.plot(self.downrange_decent_log, self.pos_decent_LLH_log[:,2])
        plt.plot(self.downrange_half_log, self.pos_LLH_half_log[:,2])
        plt.xlabel('Downrange [m]')
        plt.ylabel('Altitude [m]')
        plt.xlim(left=0.0)
        plt.grid()
        plt.savefig(self.result_dir + '/Payload_Decent_Trajectory.png')

    def process_data(self, rocket):
        self.__make_log(rocket)
        self.__post_event()

    def output(self, rocket, output_flags):
        # ▼ 追加
        if output_flags.get("Log", True):
            self.__post_log()
            
        if output_flags.get("Graph", True):
            self.__post_graph()
            
        if output_flags.get("KML", True):
            self.__post_kml()