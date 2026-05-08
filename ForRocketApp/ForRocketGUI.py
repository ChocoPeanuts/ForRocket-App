import matplotlib
matplotlib.use('Agg')

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
import json
import datetime
import re
import sys
import os
import threading
import multiprocessing
import time
import tkintermapview
import subprocess

# --- 外部モジュールのインポート ---
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from RunForRocket import run_single_simulation, run_multi_simulation, ensure_unique_directory

# ==========================================
# 定数・デフォルト設定・データ管理
# ==========================================
APP_DATA_DIR = os.path.join(os.environ.get('APPDATA', os.path.expanduser('~')), 'ForRocketApp')
os.makedirs(APP_DATA_DIR, exist_ok=True)
CACHE_FILE = os.path.join(APP_DATA_DIR, "ForRocket_cache.json")

DEFAULT_CONFIG = {
    "Solver": {
        "Auto End Time": True,
        "End Time [sec]": 0,
        "Time Step [sec]": 0
    },
    "Wind": {
        "Wind File Exist": False,
        "Wind File": "",
        "Wind Model": "law",
        "Dir Min": 0,
        "Dir Max": 0,
        "Dir Step": 0,
        "Vel Min": 0,
        "Vel Max": 0,
        "Vel Step": 0,
        "Ref Height": 0,
        "Exponent": 0,
        "Altitude Max": 0
    },
    "Launch Pad": {
        "Date": "1900/01/01 00:00",
        "Site": [0, 0, 0],
        "Launch Azimuth [deg]": 0,
        "Launch Elevation [deg]": 0,
        "Launch Roll Angle [deg]": 0,
        "Launcher Rail Length [m]": 0,
        "Input Magnetic Azimuth": True
    },
    "Structure": {
        "Length [m]": 0,
        "Diameter [m]": 0,
        "Dry Mass [kg]": 0,
        "Dry Length-C.G. [m]": 0,
        "Initial Oxidizer Length-C.G. [m]": 0,
        "Fuel Length-C.G. [m]": 0,
        "Length End-to-Tank [m]": 0,
        "Dry Inertia-Moment Roll-Axis [kg*m^2]": 0,
        "Dry Inertia-Moment Pitch-Axis [kg*m^2]": 0,
        "Tip-Off Calculation Exist": True,
        "Upper Launch Lug [m]": 0,
        "Lower Launch Lug [m]": 0
    },
    "Parachute": {
        "Timer Mode": True,
        "1st Parachute CdS [m2]": 0,
        "1st Timer [s]": 0,
        "2nd Parachute Exist": False,
        "2nd Parachute CdS [m2]": 0,
        "2nd Parachute Opening Altitude [m]": 0,
        "2nd Timer Min [s]": 0,
        "2nd Timer Max [s]": 0
    },
    "Aero": {
        "Cd File": "",
        "Cd File Exist": False,
        "Constant Cd": 0,
        "Length-C.P. File": "",
        "Length-C.P. File Exist": False,
        "Constant Length-C.P. from Nosetip [m]": 0,
        "CNa File": "",
        "CNa File Exist": False,
        "Constant Normal Coefficient CNa": 0,
        "Roll Dumping Moment Coefficient Clp": 0,
        "Pitch Dumping Moment Coefficient Cmq": 0
    },
    "Payload": {
        "Payload Exist": False,
        "Mass [kg]": 0,
        "Parachute CdS [m2]": 0,
        "body_Cd": 0,
        "body_area[m^2]": 0
    },
    "Engine": {
        "Thrust File": "",
        "File Exist": False,
        "Engine Model": "constant",
        "Constant Thrust [N]": 0,
        "Burn Time [sec]": 0,
        "Isp [sec]": 0,
        "Nozzle Throat Diameter [m]": 0,
        "Nozzle Expansion Ratio": 0
    },
    "Propellant": {
        "Oxidizer Mass [kg]": 0,
        "Oxidizer Mass Flow Rate [kg/s]": 0,
        "Fuel Mass Before Burn [kg]": 0,
        "Delta Fuel Mass [kg]": 0,
        "Fuel Mass Flow Rate [kg/s]": 0,
        "Fuel Outside Diameter [m]": 0,
        "Fuel Inside Diameter [m]": 0,
        "Fuel Length [m]": 0
    },
    "Heating": {
        "Enable": False,
        "T_init": 0,
        "R_nosetip": 0,
        "Thickness": 0,
        "Density": 0,
        "Specific Heat": 0,
        "Emissivity": 0,
        "T_ablation": 0,
        "H_vaporization": 0
    },
    "Telemetry": {
        "Enable": False,
        "Rx Lat": 0,
        "Rx Lon": 0,
        "Rx Alt": 0
    },
    "Output": {
        "CSV": True,
        "PNG": True,
        "KML": True
    },
    "System": {
        "Save Directory": "",
        "Result Name": "",
        "Simulation Mode": "single"
    }
}

THEMES = {
    "light": {
        "bg": "#f0f0f0",
        "fg": "#000000",
        "entry_bg": "#ffffff",
        "entry_fg": "#000000",
        "btn_bg": "#f0f0f0",
        "btn_active": "#e5e5e5",
        "tab_bg": "#f0f0f0",
        "tab_sel": "#cccccc",
        "list_bg": "#ffffff",
        "list_fg": "#000000",
        "plt_bg": "#fafafa",
        "highlight": "blue",
        "plt_style": "default"
    },
    "dark": {
        "bg": "#2b2b2b",
        "fg": "#ffffff",
        "entry_bg": "#3d3d3d",
        "entry_fg": "#ffffff",
        "btn_bg": "#4a4a4a",
        "btn_active": "#5a5a5a",
        "tab_bg": "#2b2b2b",
        "tab_sel": "#555555",
        "list_bg": "#1e1e1e",
        "list_fg": "#ffffff",
        "plt_bg": "#1c1c1c",
        "highlight": "#4da6ff",
        "plt_style": "dark_background"
    }
}

cache_data = {"presets": {}, "last_config": None, "app_theme": "light"}
if os.path.exists(CACHE_FILE):
    try:
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            cache_data = json.load(f)
    except Exception:
        pass

all_settings = cache_data.get("presets", {})

def save_to_cache():
    cache_data["presets"] = all_settings
    try:
        with open(CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(cache_data, f, ensure_ascii=False, indent=4)
    except Exception:
        pass

def load_last_config():
    return cache_data.get("last_config")

def save_last_config(config):
    cache_data["last_config"] = config
    save_to_cache()


# ==========================================
# カスタムウィジェット・ユーティリティ関数
# ==========================================
class ThemedEntry(tk.Entry):
    all_entries = [] 
    def __init__(self, master=None, **kwargs):
        super().__init__(master, **kwargs)
        self.config(relief="solid", bd=1)
        ThemedEntry.all_entries.append(self)
        
    @classmethod
    def apply_colors(cls, bg, fg):
        for ent in cls.all_entries:
            try:
                if ent.winfo_exists():
                    ent.config(bg=bg, fg=fg, insertbackground=fg)
            except Exception:
                pass

ttk.Entry = ThemedEntry

class DateMaskEntry(ttk.Entry):
    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self.bind("<KeyPress>", self._on_key_press)
        self.bind("<FocusOut>", self._on_focus_out)

    def _on_key_press(self, event):
        if event.keysym in ("BackSpace", "Left", "Right", "Tab", "Delete", "Return"):
            if event.keysym == "BackSpace":
                pos = self.index(tk.INSERT)
                if pos > 0 and self.get()[pos-1] in "/ :":
                    self.delete(pos-1, pos)
            return
        if not event.char.isdigit() or len(self.get()) >= 16:
            return "break"
        pos = self.index(tk.INSERT)
        if pos in (4, 7): self.insert(pos, "/")
        elif pos == 10: self.insert(pos, " ")
        elif pos == 13: self.insert(pos, ":")

    def _on_focus_out(self, event):
        content = self.get()
        parts = re.findall(r'\d+', content)
        while len(parts) < 5: parts.append("0")
        limits = [(9999, 1900, 4), (12, 1, 2), (31, 1, 2), (23, 0, 2), (59, 0, 2)]
        new_parts = [str(max(min(int(val or 0), lmax), lmin)).zfill(d) for val, (lmax, lmin, d) in zip(parts[:5], limits)]
        self.delete(0, tk.END)
        self.insert(0, f"{new_parts[0]}/{new_parts[1]}/{new_parts[2]} {new_parts[3]}:{new_parts[4]}")

class ToolTip:
    def __init__(self, widget):
        self.widget = widget
        self.tipwindow = None
        self.id = None
        self.widget.bind("<Enter>", self.enter)
        self.widget.bind("<Leave>", self.leave)

    def enter(self, event=None):
        self.schedule()

    def leave(self, event=None):
        self.unschedule()
        self.hidetip()

    def schedule(self):
        self.unschedule()
        self.id = self.widget.after(500, self.showtip)

    def unschedule(self):
        id_ = self.id
        self.id = None
        if id_: self.widget.after_cancel(id_)

    def showtip(self, event=None):
        text = self.widget.get()
        if not text or self.tipwindow: return
        self.tipwindow = tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(True)
        tk.Label(tw, text=text, justify=tk.LEFT, background="#ffffe0", relief=tk.SOLID, borderwidth=1, font=("", "9", "normal")).pack(ipadx=1)
        tw.update_idletasks()
        
        x = self.widget.winfo_pointerx() + 15
        y = self.widget.winfo_pointery() + 15
        if x + tw.winfo_width() > tw.winfo_screenwidth(): x = tw.winfo_screenwidth() - tw.winfo_width() - 10
        if y + tw.winfo_height() > tw.winfo_screenheight(): y = self.widget.winfo_pointery() - tw.winfo_height() - 15
        tw.wm_geometry("+%d+%d" % (x, y))

    def hidetip(self):
        tw = self.tipwindow
        self.tipwindow = None
        if tw: tw.destroy()

def add_tooltip(widget):
    ToolTip(widget)

def select_file(entry_widget, filetypes=[('All files', '*.*')]):
    path = filedialog.askopenfilename(filetypes=filetypes)
    if path:
        entry_widget.delete(0, tk.END)
        entry_widget.insert(0, path)

def open_result_folder(path):
    if os.path.exists(path):
        if os.name == 'nt': os.startfile(path)
        elif sys.platform == 'darwin': subprocess.Popen(['open', path])
        else: subprocess.Popen(['xdg-open', path])
    else:
        messagebox.showerror("エラー", "フォルダが見つかりません。")

def set_ent(entry_widget, value):
    entry_widget.delete(0, tk.END)
    if isinstance(value, float) and value.is_integer(): value = int(value)
    entry_widget.insert(0, str(value))

themed_buttons = []
def create_btn(parent, text, command, **kwargs):
    btn = tk.Button(parent, text=text, command=command, relief="solid", bd=1, padx=8, pady=0, font=("", 10), **kwargs)
    themed_buttons.append(btn)
    
    current_mode = cache_data.get("app_theme", "light")
    colors = THEMES.get(current_mode, THEMES["light"])
    try:
        btn.config(bg=colors["btn_bg"], fg=colors["fg"], activebackground=colors["btn_active"], activeforeground=colors["fg"])
    except: pass
    
    return btn

def open_map_selector(lat_entry, lon_entry):
    map_win = tk.Toplevel(root)
    map_win.title("地図から座標を取得")
    map_win.transient(root)
    map_win.grab_set()
    map_win.focus_set()

    current_mode = cache_data.get("app_theme", "light")
    colors = THEMES.get(current_mode, THEMES["light"])
    map_win.config(bg=colors["bg"])

    top_frame = ttk.Frame(map_win)
    top_frame.pack(fill="x", padx=10, pady=5)
    
    lbl = ttk.Label(top_frame, text="クリックして座標を指定", font=("", 10, "bold"))
    lbl.pack(side="left")
    
    selected_coords = [None, None]
    
    def confirm_selection():
        if selected_coords[0] is not None:
            set_ent(lat_entry, round(selected_coords[0], 6))
            set_ent(lon_entry, round(selected_coords[1], 6))
            map_win.destroy()
        else:
            messagebox.showwarning("確認", "地図上をクリックして座標を選択してください。")

    btn_confirm = create_btn(top_frame, "この座標で確定", confirm_selection)
    btn_confirm.pack(side="right")

    coord_var = tk.StringVar(value="座標: --, --")
    
    lbl_coord = ttk.Label(top_frame, textvariable=coord_var, font=("", 11, "bold"), foreground=colors["highlight"])
    lbl_coord.pack(side="right", padx=20)
    
    map_widget = tkintermapview.TkinterMapView(map_win, corner_radius=0)
    map_widget.pack(fill="both", expand=True)
    map_widget.set_tile_server("https://mt0.google.com/vt/lyrs=m&hl=ja&x={x}&y={y}&z={z}&s=Ga", max_zoom=22)
    map_widget.set_zoom(15)
    
    current_marker = [None]
    
    try:
        val_lat = float(lat_entry.get())
        val_lon = float(lon_entry.get())
        map_widget.set_position(val_lat, val_lon)
        map_widget.set_zoom(15)
        selected_coords[0], selected_coords[1] = val_lat, val_lon
        coord_var.set(f"座標: {val_lat:.6f}, {val_lon:.6f}")
        current_marker[0] = map_widget.set_marker(val_lat, val_lon)
    except ValueError:
        map_widget.set_position(35.6812, 139.7671)
        map_widget.set_zoom(12)

    def on_left_click(coords):
        selected_coords[0], selected_coords[1] = coords[0], coords[1]
        coord_var.set(f"座標: {coords[0]:.6f}, {coords[1]:.6f}")
        if current_marker[0] is not None:
            current_marker[0].delete()
        current_marker[0] = map_widget.set_marker(coords[0], coords[1])

    map_widget.add_left_click_map_command(on_left_click)
    map_win.minsize(800, 600)


# ====================================================================
# GUI の構築およびイベント処理
# ====================================================================
if __name__ == '__main__':
    multiprocessing.freeze_support()

    try:
        from ctypes import windll
        windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

    root = tk.Tk()
    root.title("ForRocket")
    root.resizable(True, True)
    try:
        root.iconbitmap(default=os.path.join(sys._MEIPASS, "ForRocket.ico") if getattr(sys, "frozen", False) else "ForRocket.ico")
    except Exception:
        pass
    root.option_add("*Font", ("Yu Gothic UI", 10))

    current_process = None
    timer_running = False
    start_time_val = 0

    def on_closing():
        global current_process
        try:
            if current_process and current_process.is_alive():
                current_process.terminate()
                current_process.join()
            save_last_config(get_input_dict())

            cache_data["last_sim_type"] = var_sim_type.get()
            cache_data["last_out_csv"] = var_out_csv.get()
            cache_data["last_out_png"] = var_out_png.get()
            cache_data["last_out_kml"] = var_out_kml.get()
            save_to_cache()
        except Exception as e:
            print(f"終了時の設定保存に失敗: {e}")
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_closing)

    # --------------------------------------------------
    # セクション枠構築
    # --------------------------------------------------
    frame_left = ttk.Frame(root)
    frame_left.pack(side="left", fill="y", padx=10, pady=10)
    
    frame_right = ttk.Frame(root)
    frame_right.pack(side="right", fill="y", padx=10, pady=10)
    
    frame_form = ttk.Frame(root)
    frame_form.pack(side="left", fill="both", expand=True, padx=5, pady=10)

    # --------------------------------------------------
    # 変数の定義群
    # --------------------------------------------------
    var_setting_name = tk.StringVar()
    var_tab = tk.IntVar(value=0)
    var_auto_end_time = tk.IntVar(value=1)
    var_wind_model = tk.StringVar(value="law")
    var_input_mag = tk.IntVar(value=1)
    var_tipoff_exist = tk.IntVar(value=1)
    var_timer_mode = tk.IntVar(value=1)
    var_para2_exist = tk.IntVar(value=0)
    var_cd_file_exist = tk.IntVar(value=0)
    var_lcp_file_exist = tk.IntVar(value=0)
    var_cna_file_exist = tk.IntVar(value=0)
    var_payload_exist = tk.IntVar(value=0)
    var_engine_model = tk.StringVar(value="file")
    var_thrust_file = tk.StringVar()
    var_heating_enable = tk.IntVar(value=0)
    var_telemetry_enable = tk.IntVar(value=0)
    var_sim_type = tk.StringVar(value="single")
    var_out_csv = tk.IntVar(value=1)
    var_out_png = tk.IntVar(value=1)
    var_out_kml = tk.IntVar(value=1)
    var_add_timestamp = tk.BooleanVar(value=True)

    # --------------------------------------------------
    # ロジック関数の定義
    # --------------------------------------------------
    def apply_theme(mode):
        colors = THEMES.get(mode, THEMES["light"])
        root.config(bg=colors["bg"])
        
        style = ttk.Style()
        default_font = ("", 10)
        style.configure(".", background=colors["bg"], foreground=colors["fg"], font=default_font)
        
        ttk.Entry.apply_colors(colors["entry_bg"], colors["entry_fg"])

        setting_listbox.config(bg=colors["list_bg"], fg=colors["list_fg"], selectbackground=colors["tab_sel"])
        
        for rb in tab_radio_buttons:
            rb.config(bg=colors["tab_bg"], fg=colors["fg"], selectcolor=colors["tab_sel"])
            
        for btn in themed_buttons:
            try:
                btn.config(bg=colors["btn_bg"], fg=colors["fg"], activebackground=colors["btn_active"], activeforeground=colors["fg"])
            except tk.TclError:
                pass

        try:
            lbl_preview.config(foreground=colors["highlight"])
        except NameError:
            pass

        plt.rcParams.update(plt.rcParamsDefault)
        if mode == "dark":
            plt.style.use('dark_background')
            matplotlib.rcParams['figure.facecolor'] = colors["bg"]
            matplotlib.rcParams['axes.facecolor'] = colors["bg"]
        else:
            plt.style.use('default')
            matplotlib.rcParams['figure.facecolor'] = colors["plt_bg"]
            matplotlib.rcParams['axes.facecolor'] = colors["plt_bg"]

        update_thrust_preview()

    def toggle_theme():
        current = cache_data.get("app_theme", "light")
        new_mode = "dark" if current == "light" else "light"
        
        cache_data["app_theme"] = new_mode
        save_to_cache()
        
        apply_theme(new_mode)
        btn_theme.config(text="☀️ ライトモード" if new_mode == "dark" else "🌙 ダークモード")

    def on_select_list(event):
        idx = setting_listbox.curselection()
        if idx:
            var_setting_name.set(setting_listbox.get(idx[0]))

    def on_setting_name_change(*args):
        current_text = var_setting_name.get().strip()
        items = setting_listbox.get(0, tk.END)
        current_selection = setting_listbox.curselection()
        
        if current_text in items:
            idx = items.index(current_text)
            if not current_selection or current_selection[0] != idx:
                setting_listbox.selection_clear(0, tk.END)
                setting_listbox.selection_set(idx)
                setting_listbox.see(idx)
        else:
            if current_selection: setting_listbox.selection_clear(0, tk.END)

        btn_save_setting.config(text="上書き保存" if current_text in all_settings else "保存")

    def update_setting_list():
        setting_listbox.delete(0, tk.END)
        for name in all_settings.keys():
            setting_listbox.insert(tk.END, name)
        on_setting_name_change()

    def load_setting():
        idx = setting_listbox.curselection()
        if not idx: return messagebox.showerror("エラー", "読み込む設定を選択してください")
            
        setting_name = setting_listbox.get(idx[0])
        if not messagebox.askyesno("確認", f"現在の画面の入力内容は上書きされます。\n設定「{setting_name}」を読み込みますか？"): return
            
        config = all_settings.get(setting_name, {})
        load_config_to_form(config)
        save_last_config(config) 
        var_setting_name.set(setting_name)
        update_preview()
        messagebox.showinfo("読込完了", f"設定「{setting_name}」を読み込みました")

    def delete_selected_setting():
        idx = setting_listbox.curselection()
        if not idx: return messagebox.showerror("エラー", "削除する設定を選択してください")
        setting_name = setting_listbox.get(idx[0])
        if messagebox.askyesno("確認", f"設定「{setting_name}」を本当に削除しますか？"):
            all_settings.pop(setting_name, None)
            save_to_cache()
            update_setting_list()
            var_setting_name.set("")

    def save_setting():
        try:
            current_data = get_input_dict()
        except ValueError as e: return messagebox.showerror("入力エラー", f"数値への変換に失敗しました。\n詳細: {e}")
        
        setting_name = var_setting_name.get().strip()
        if not setting_name: return messagebox.showerror("エラー", "保存する設定名を入力してください")
            
        if setting_name in all_settings and not messagebox.askyesno("確認", f"設定「{setting_name}」を上書きしますか？"): return

        all_settings[setting_name] = current_data
        save_last_config(current_data)
        
        try:
            save_to_cache()
            if setting_name not in setting_listbox.get(0, tk.END):
                setting_listbox.insert(tk.END, setting_name)
            on_setting_name_change()
            messagebox.showinfo("保存完了", f"設定「{setting_name}」を保存しました")
        except Exception as e:
            messagebox.showerror("エラー", f"保存できませんでした: {e}")

    def export_setting():
        try:
            current_data = get_input_dict()
        except ValueError as e: return messagebox.showerror("入力エラー", f"入力値に誤りがあるためエクスポートできません:\n{e}")
    
        file_path = filedialog.asksaveasfilename(title="設定のエクスポート", defaultextension=".json", filetypes=[("JSON files", "*.json")], initialfile="ForRocketConfig.json")
        if file_path:
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    json.dump(current_data, f, indent=4, ensure_ascii=False)
                messagebox.showinfo("成功", "現在の設定を書き出しました。")
            except Exception as e:
                messagebox.showerror("エラー", f"書き出し失敗: {e}")

    def import_setting():
        file_path = filedialog.askopenfilename(title="設定のインポート", filetypes=[("JSON files", "*.json")])
        if file_path:
            filename = os.path.basename(file_path)
            if not messagebox.askyesno("確認", f"現在の画面の入力内容は上書きされます。\nファイル '{filename}' をインポートしますか？"): return
            
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    imported_data = json.load(f)
                load_config_to_form(imported_data)
                update_preview()
                messagebox.showinfo("成功", f"設定ファイル '{filename}' を読み込みました。")
            except Exception as e:
                messagebox.showerror("エラー", f"インポート失敗: {e}")

    def update_timer():
        if timer_running:
            elapsed = time.time() - start_time_val
            mins, secs, cs = int(elapsed // 60), int(elapsed % 60), int((elapsed * 100) % 100)
            lbl_elapsed_time.config(text=f"経過時間: {mins:02d}:{secs:02d}.{cs:02d}")
            root.after(10, update_timer)

    def stop_simulation():
        global current_process, timer_running
        if current_process and current_process.is_alive():
            if messagebox.askyesno("確認", "シミュレーションを強制終了しますか？"):
                timer_running = False
                current_process.terminate()
                current_process.join()
                btn_toggle.config(text="▶ シミュレーション開始", bg="#90ee90", fg="black")
                lbl_progress_text.config(text="ユーザーにより強制終了されました")

    def monitor_process(proc, queue, final_result_dir):
        global timer_running
        while proc.is_alive() or not queue.empty():
            try:
                success, message, extra = queue.get_nowait()
                if success is None:
                    root.after(0, lambda e=extra, m=message: [progress_var.set(e), lbl_progress_text.config(text=m)])
                elif success:
                    timer_running = False
                    root.after(0, lambda: [progress_var.set(100), lbl_progress_text.config(text="完了")])
                    root.after(0, lambda d=final_result_dir: (btn_open_folder.config(command=lambda: open_result_folder(d)), btn_open_folder.pack(side="right", padx=15)))
                    break
                else:
                    timer_running = False
                    root.after(0, lambda: lbl_progress_text.config(text="エラー発生"))
                    root.after(0, lambda m=message: messagebox.showerror("エラー", m))
                    break
            except Exception:
                time.sleep(0.1)
                
        root.after(0, lambda: btn_toggle.config(text="▶ シミュレーション開始", bg="#90ee90", fg="black"))
        timer_running = False

    def start_simulation():
        global current_process, timer_running, start_time_val

        try:
            current_config = get_input_dict()
            errors = []

            if current_config["Wind"]["Wind Model"] == "original":
                w_path = current_config["Wind"]["Wind File"]
                if not w_path: errors.append("・風ファイルが指定されていません。")
                elif not os.path.exists(w_path): errors.append(f"・風ファイルが見つかりません:\n  {w_path}")

            if current_config["Engine"]["Engine Model"] == "file":
                e_path = current_config["Engine"]["Thrust File"]
                if not e_path: errors.append("・推力ファイルが指定されていません。")
                elif not os.path.exists(e_path): errors.append(f"・推力ファイルが見つかりません:\n  {e_path}")

            if errors: return messagebox.showerror("プリフライト・チェック失敗", "以下の設定を確認してください：\n\n" + "\n".join(errors))

        except ValueError as e:
            return messagebox.showerror("入力エラー", f"数値の入力が正しくありません:\n{e}")

        save_path = ent_save_dir.get().strip()
        if not save_path or save_path == ".":
            if not messagebox.askyesno("警告", "保存先フォルダが設定されていません。\nこのまま現在のディレクトリに保存しますか？"): return
        
        btn_toggle.config(text="🛑 中断", bg="#d13438", fg="white")
        progress_var.set(0)
        lbl_progress_text.config(text="開始準備中...")
        lbl_elapsed_time.config(text="経過時間: 00:00.00")

        btn_open_folder.pack_forget()
        
        start_time_val = time.time()
        timer_running = True
        update_timer()
        
        sim_type = var_sim_type.get()
        base_name = ent_result_name.get().strip()
        if var_add_timestamp.get():
            now_str = datetime.datetime.now().strftime("%y%m%d_%H%M")
            prefix = f"{now_str}_{sim_type}"
        else:
            prefix = sim_type

        result_name = f"{prefix}_{base_name}" if base_name else prefix
        full_target_dir = os.path.join(save_path if save_path else ".", result_name)
        
        try:
            result_dir = ensure_unique_directory(full_target_dir)
            output_queue = multiprocessing.Queue()
            if sim_type == "single":
                current_process = multiprocessing.Process(target=run_single_simulation, args=(current_config, result_dir, output_queue))
            else:
                current_process = multiprocessing.Process(target=run_multi_simulation, args=(current_config, result_dir, output_queue))
            
            current_process.start()
            threading.Thread(target=monitor_process, args=(current_process, output_queue, result_dir), daemon=True).start()
        except Exception as e:
            timer_running = False
            messagebox.showerror("起動エラー", f"{e}")
            btn_toggle.config(text="▶ シミュレーション開始", bg="#90ee90", fg="black")
            lbl_progress_text.config(text="起動エラー")

    def toggle_simulation():
        if current_process and current_process.is_alive(): stop_simulation()
        else: start_simulation()

    # --------------------------------------------------
    # UIレイアウト構築（左パネル）
    # --------------------------------------------------
    lbl_list_title = ttk.Label(frame_left, text="【設定ファイルの管理】", font=("", 10, "bold"))
    lbl_list_title.pack(anchor="w", pady=(0, 10))
    
    lbl_list_desc = ttk.Label(frame_left, text="設定リスト:")
    lbl_list_desc.pack(anchor="w")

    frame_listbox = ttk.Frame(frame_left)
    frame_listbox.pack(fill="both", expand=True, padx=5, pady=(0, 5))

    setting_listbox = tk.Listbox(frame_listbox, height=12, width=30, exportselection=False)
    setting_listbox.pack(side="left", fill="both", expand=True)
    setting_listbox.bind("<<ListboxSelect>>", on_select_list)

    lbl_name_tag = ttk.Label(frame_left, text="設定名:")
    lbl_name_tag.pack(anchor="w", pady=(5, 0))
    
    ent_setting_name = ttk.Entry(frame_left, textvariable=var_setting_name)
    ent_setting_name.pack(fill="x", padx=5, pady=(0, 5))

    frame_load_save = ttk.Frame(frame_left)
    frame_load_save.pack(fill="x", padx=5, pady=5)
    frame_load_save.grid_columnconfigure(0, weight=1, uniform="group1")
    frame_load_save.grid_columnconfigure(1, weight=1, uniform="group1")
    
    btn_load_setting = create_btn(frame_load_save, "読み込み", load_setting)
    btn_load_setting.grid(row=0, column=0, sticky="ew", padx=(0, 2))

    btn_save_setting = create_btn(frame_load_save, "保存", save_setting)
    btn_save_setting.grid(row=0, column=1, sticky="ew", padx=(2, 0))

    var_setting_name.trace_add("write", on_setting_name_change)

    sep1 = ttk.Separator(frame_left, orient="horizontal")
    sep1.pack(fill="x", padx=10, pady=15)

    lbl_share_tag = ttk.Label(frame_left, text="設定共有:")
    lbl_share_tag.pack(anchor="w", pady=(0, 5))

    frame_share = ttk.Frame(frame_left)
    frame_share.pack(fill="x", padx=5)
    frame_share.grid_columnconfigure(0, weight=1, uniform="group2")
    frame_share.grid_columnconfigure(1, weight=1, uniform="group2")
    
    btn_import = create_btn(frame_share, "📥 インポート", import_setting)
    btn_import.grid(row=0, column=0, sticky="ew", padx=(0, 2))
    
    btn_export = create_btn(frame_share, "📤 エクスポート", export_setting)
    btn_export.grid(row=0, column=1, sticky="ew", padx=(2, 0))

    sep2 = ttk.Separator(frame_left, orient="horizontal")
    sep2.pack(fill="x", padx=10, pady=15)

    btn_delete_setting = create_btn(frame_left, "削除", delete_selected_setting)
    btn_delete_setting.pack(fill="x", padx=5, pady=(0, 10))


    # --------------------------------------------------
    # UIレイアウト構築（中央パネル: 入力フォーム）
    # --------------------------------------------------
    tab_btn_frame = ttk.Frame(frame_form)
    tab_btn_frame.pack(fill="x", pady=(0, 5))
    
    mainframe = ttk.Frame(frame_form, relief="groove", borderwidth=1)
    mainframe.pack(fill="both", expand=True)

    tab_frames = []
    tab_radio_buttons = []

    def show_tab(idx):
        var_tab.set(idx)
        for i, f in enumerate(tab_frames):
            if i == idx:
                f.pack(fill="both", expand=True, padx=10, pady=10)
            else:
                f.pack_forget()

    def add_custom_tab(frame, text):
        idx = len(tab_frames)
        tab_frames.append(frame)

        rb = tk.Radiobutton(tab_btn_frame, text=text, variable=var_tab, value=idx, 
                            indicatoron=0, width=12, command=lambda: show_tab(var_tab.get()),
                            font=("", 9))
        rb.grid(row=idx // 5, column=idx % 5, padx=1, pady=1, sticky="ew")
        tab_btn_frame.grid_columnconfigure(idx % 5, weight=1)
        tab_radio_buttons.append(rb)

    # --- Solver タブ ---
    f_solver = ttk.Frame(mainframe)
    add_custom_tab(f_solver, "計算設定")
    
    lbl_auto_end = ttk.Label(f_solver, text="自動終了判定")
    lbl_auto_end.grid(row=0, column=0, sticky="w", padx=5, pady=5)
    chk_auto_end = ttk.Checkbutton(f_solver, variable=var_auto_end_time)
    chk_auto_end.grid(row=0, column=1, sticky="w", padx=5, pady=5)
    
    lbl_end_time = ttk.Label(f_solver, text="終了時間 [sec]")
    lbl_end_time.grid(row=1, column=0, sticky="w", padx=5, pady=5)
    ent_end_time = ttk.Entry(f_solver, width=10)
    ent_end_time.grid(row=1, column=1, sticky="w", padx=5, pady=5)
    
    lbl_time_step = ttk.Label(f_solver, text="タイムステップ [sec]")
    lbl_time_step.grid(row=2, column=0, sticky="w", padx=5, pady=5)
    ent_time_step = ttk.Entry(f_solver, width=10)
    ent_time_step.grid(row=2, column=1, sticky="w", padx=5, pady=5)

    # --- Wind タブ ---
    f_wind = ttk.Frame(mainframe)
    add_custom_tab(f_wind, "風")
    
    lbl_wind_model = ttk.Label(f_wind, text="風モデル:")
    lbl_wind_model.grid(row=0, column=0, sticky="w", padx=5, pady=5)
    
    f_wind_radio = ttk.Frame(f_wind)
    f_wind_radio.grid(row=0, column=1, columnspan=2, sticky="w")
    
    ttk.Radiobutton(f_wind_radio, text="無効", variable=var_wind_model, value="none").pack(side="left", padx=(0, 10))
    ttk.Radiobutton(f_wind_radio, text="ファイルから読込", variable=var_wind_model, value="original").pack(side="left", padx=10)
    ttk.Radiobutton(f_wind_radio, text="設定値から生成", variable=var_wind_model, value="law").pack(side="left", padx=10)

    lbl_wind_file = ttk.Label(f_wind, text="風ファイル:")
    lbl_wind_file.grid(row=1, column=0, sticky="w", padx=5, pady=5)
    
    f_w_file = ttk.Frame(f_wind)
    f_w_file.grid(row=1, column=1, columnspan=2, sticky="w", padx=5)
    
    ent_wind_file = ttk.Entry(f_w_file, width=28)
    ent_wind_file.pack(side="left")
    add_tooltip(ent_wind_file)
    
    btn_wind_file = create_btn(f_w_file, "参照...", lambda: select_file(ent_wind_file, [('CSV files', '*.csv'), ('All files', '*.*')]))
    btn_wind_file.pack(side="left", padx=(5, 0))
    
    ttk.Separator(f_wind, orient="horizontal").grid(row=2, column=0, columnspan=3, sticky="ew", pady=10)
    ttk.Label(f_wind, text="[風モデル設定値]", font=("", 9, "bold")).grid(row=3, column=0, columnspan=3, sticky="w", padx=5)

    ttk.Label(f_wind, text="風向 [deg] (最小 / 最大 / 刻み):").grid(row=4, column=0, sticky="w", padx=5, pady=2)
    f_w_dir = ttk.Frame(f_wind)
    f_w_dir.grid(row=4, column=1, columnspan=2, sticky="w", padx=5)
    ent_w_dir_min = ttk.Entry(f_w_dir, width=7); ent_w_dir_min.pack(side="left", padx=(0, 2))
    ent_w_dir_max = ttk.Entry(f_w_dir, width=7); ent_w_dir_max.pack(side="left", padx=2)
    ent_w_dir_step = ttk.Entry(f_w_dir, width=7); ent_w_dir_step.pack(side="left", padx=2)

    ttk.Label(f_wind, text="風速 [m/s] (最小 / 最大 / 刻み):").grid(row=5, column=0, sticky="w", padx=5, pady=2)
    f_w_vel = ttk.Frame(f_wind)
    f_w_vel.grid(row=5, column=1, columnspan=2, sticky="w", padx=5)
    ent_w_vel_min = ttk.Entry(f_w_vel, width=7); ent_w_vel_min.pack(side="left", padx=(0, 2))
    ent_w_vel_max = ttk.Entry(f_w_vel, width=7); ent_w_vel_max.pack(side="left", padx=2)
    ent_w_vel_step = ttk.Entry(f_w_vel, width=7); ent_w_vel_step.pack(side="left", padx=2)

    ttk.Label(f_wind, text="基準高度 [m]:").grid(row=6, column=0, sticky="w", padx=5, pady=2)
    ent_w_ref_h = ttk.Entry(f_wind, width=10); ent_w_ref_h.grid(row=6, column=1, sticky="w", padx=5)
    
    ttk.Label(f_wind, text="冪指数 (1/n):").grid(row=7, column=0, sticky="w", padx=5, pady=2)
    ent_w_exp = ttk.Entry(f_wind, width=10); ent_w_exp.grid(row=7, column=1, sticky="w", padx=5)
    
    ttk.Label(f_wind, text="最大生成高度 [m]:").grid(row=8, column=0, sticky="w", padx=5, pady=2)
    ent_w_alt_max = ttk.Entry(f_wind, width=10); ent_w_alt_max.grid(row=8, column=1, sticky="w", padx=5)

    # --- Launch Pad タブ ---
    f_lp = ttk.Frame(mainframe)
    add_custom_tab(f_lp, "発射台")
    
    ttk.Label(f_lp, text="打上日時 (YYYY/MM/DD HH:MM)").grid(row=0, column=0, sticky="w", padx=5, pady=5)
    ent_launch_date = DateMaskEntry(f_lp, width=20); ent_launch_date.grid(row=0, column=1, sticky="w", padx=5, pady=5)
    
    ttk.Label(f_lp, text="打上地点 (緯度 / 経度):").grid(row=1, column=0, sticky="w", padx=5, pady=5)
    f_site = ttk.Frame(f_lp)
    f_site.grid(row=1, column=1, columnspan=2, sticky="w", padx=5, pady=5) 
    ent_lat = ttk.Entry(f_site, width=10); ent_lat.pack(side="left", padx=(0, 2))
    ent_lon = ttk.Entry(f_site, width=10); ent_lon.pack(side="left", padx=2)
    
    btn_map = create_btn(f_site, "地図から指定", lambda: open_map_selector(ent_lat, ent_lon))
    btn_map.pack(side="left", padx=(5, 0))

    ttk.Label(f_lp, text="高度 [m]:").grid(row=2, column=0, sticky="w", padx=5, pady=5)
    ent_h = ttk.Entry(f_lp, width=10); ent_h.grid(row=2, column=1, columnspan=2, sticky="w", padx=5, pady=5)

    ttk.Label(f_lp, text="方位角 [deg]").grid(row=3, column=0, sticky="w", padx=5, pady=5)
    ent_az = ttk.Entry(f_lp, width=10); ent_az.grid(row=3, column=1, columnspan=2, sticky="w", padx=5, pady=5)
    
    ttk.Label(f_lp, text="射角 [deg]").grid(row=4, column=0, sticky="w", padx=5, pady=5)
    ent_elevation = ttk.Entry(f_lp, width=10); ent_elevation.grid(row=4, column=1, columnspan=2, sticky="w", padx=5, pady=5)
    
    ttk.Label(f_lp, text="打上のロール角 [deg]").grid(row=5, column=0, sticky="w", padx=5, pady=5)
    ent_roll = ttk.Entry(f_lp, width=10); ent_roll.grid(row=5, column=1, columnspan=2, sticky="w", padx=5, pady=5)
    
    ttk.Label(f_lp, text="ランチャレール長 [m]").grid(row=6, column=0, sticky="w", padx=5, pady=5)
    ent_rail_length = ttk.Entry(f_lp, width=10); ent_rail_length.grid(row=6, column=1, columnspan=2, sticky="w", padx=5, pady=5)
    
    ttk.Label(f_lp, text="磁気方位角で入力").grid(row=7, column=0, sticky="w", padx=5, pady=5)
    ttk.Checkbutton(f_lp, variable=var_input_mag).grid(row=7, column=1, columnspan=2, sticky="w", padx=5, pady=5)

    # --- Structure タブ ---
    f_struct = ttk.Frame(mainframe)
    add_custom_tab(f_struct, "機体構造")
    
    struct_fields = [
        ("全長 [m]", "ent_length"),
        ("直径 [m]", "ent_diameter"),
        ("乾燥質量 [kg]", "ent_dry_mass"),
        ("乾燥重心位置 [m]", "ent_dry_cg"),
        ("初期酸化剤重心位置 [m]", "ent_ox_cg"),
        ("燃料重心位置 [m]", "ent_fuel_cg"),
        ("タンク下端位置 [m]", "ent_len_end_tank"),
        ("ロール慣性モーメント [kg*m^2]", "ent_inertia_roll"), 
        ("ピッチ慣性モーメント [kg*m^2]", "ent_inertia_pitch"),
        ("ランチャクリア挙動を計算", "var_tipoff_exist"),
        ("上部ランチラグ位置 [m]", "ent_upper_lug"),
        ("下部ランチラグ位置 [m]", "ent_lower_lug")
    ]
    for i, (label, varname) in enumerate(struct_fields):
        ttk.Label(f_struct, text=label).grid(row=i, column=0, sticky="w", padx=5, pady=5)
        if "var_" in varname:
            ttk.Checkbutton(f_struct, variable=globals()[varname]).grid(row=i, column=1, sticky="w", padx=5, pady=5)
        else:
            globals()[varname] = ttk.Entry(f_struct, width=10)
            globals()[varname].grid(row=i, column=1, sticky="w", padx=5, pady=5)

    # --- Parachute タブ ---
    f_para = ttk.Frame(mainframe)
    add_custom_tab(f_para, "回収系")
    
    para_fields = [
        ("タイマー展開モード", "var_timer_mode"),
        ("1段目 CdS [m2]", "ent_cds1"),
        ("1段目タイマー [s]", "ent_timer1"),
        ("2段目パラシュートを使用", "var_para2_exist"),
        ("2段目 CdS [m2]", "ent_cds2"),
        ("2段目展開高度 [m]", "ent_alt2"),
        ("2段目タイマー(最小) [s]", "ent_timer2min"),
        ("2段目タイマー(最大) [s]", "ent_timer2max")
    ]
    for i, (label, varname) in enumerate(para_fields):
        ttk.Label(f_para, text=label).grid(row=i, column=0, sticky="w", padx=5, pady=5)
        if "var_" in varname:
            ttk.Checkbutton(f_para, variable=globals()[varname]).grid(row=i, column=1, sticky="w", padx=5, pady=5)
        else:
            globals()[varname] = ttk.Entry(f_para, width=10)
            globals()[varname].grid(row=i, column=1, sticky="w", padx=5, pady=5)

    # --- Aero タブ ---
    f_aero = ttk.Frame(mainframe)
    add_custom_tab(f_aero, "空力特性")
    
    ttk.Label(f_aero, text="Cdファイル:").grid(row=0, column=0, sticky="w", padx=5, pady=5)
    ent_cd_file = ttk.Entry(f_aero, width=28); ent_cd_file.grid(row=0, column=1, sticky="w", padx=5, pady=5); add_tooltip(ent_cd_file)
    create_btn(f_aero, "参照...", lambda: select_file(ent_cd_file)).grid(row=0, column=2, padx=5, pady=5)
    
    ttk.Label(f_aero, text="Cdファイルを使用:").grid(row=1, column=0, sticky="w", padx=5, pady=5)
    ttk.Checkbutton(f_aero, variable=var_cd_file_exist).grid(row=1, column=1, sticky="w", padx=5, pady=5)
    
    ttk.Label(f_aero, text="定数 Cd:").grid(row=2, column=0, sticky="w", padx=5, pady=5)
    ent_const_cd = ttk.Entry(f_aero, width=15); ent_const_cd.grid(row=2, column=1, sticky="w", padx=5, pady=5)
    
    ttk.Label(f_aero, text="圧力中心ファイル:").grid(row=3, column=0, sticky="w", padx=5, pady=5)
    ent_lcp_file = ttk.Entry(f_aero, width=28); ent_lcp_file.grid(row=3, column=1, sticky="w", padx=5, pady=5); add_tooltip(ent_lcp_file)
    create_btn(f_aero, "参照...", lambda: select_file(ent_lcp_file)).grid(row=3, column=2, padx=5, pady=5)
    
    ttk.Label(f_aero, text="圧力中心ファイルを使用:").grid(row=4, column=0, sticky="w", padx=5, pady=5)
    ttk.Checkbutton(f_aero, variable=var_lcp_file_exist).grid(row=4, column=1, sticky="w", padx=5, pady=5)
    
    ttk.Label(f_aero, text="定数 圧力中心位置 [m]:").grid(row=5, column=0, sticky="w", padx=5, pady=5)
    ent_const_lcp = ttk.Entry(f_aero, width=15); ent_const_lcp.grid(row=5, column=1, sticky="w", padx=5, pady=5)
    
    ttk.Label(f_aero, text="CNaファイル:").grid(row=6, column=0, sticky="w", padx=5, pady=5)
    ent_cna_file = ttk.Entry(f_aero, width=28); ent_cna_file.grid(row=6, column=1, sticky="w", padx=5, pady=5); add_tooltip(ent_cna_file)
    create_btn(f_aero, "参照...", lambda: select_file(ent_cna_file)).grid(row=6, column=2, padx=5, pady=5)
    
    ttk.Label(f_aero, text="CNaファイルを使用:").grid(row=7, column=0, sticky="w", padx=5, pady=5)
    ttk.Checkbutton(f_aero, variable=var_cna_file_exist).grid(row=7, column=1, sticky="w", padx=5, pady=5)
    
    ttk.Label(f_aero, text="定数 CNa:").grid(row=8, column=0, sticky="w", padx=5, pady=5)
    ent_const_cna = ttk.Entry(f_aero, width=15); ent_const_cna.grid(row=8, column=1, sticky="w", padx=5, pady=5)
    
    ttk.Label(f_aero, text="ロール減衰係数 Clp:").grid(row=9, column=0, sticky="w", padx=5, pady=5)
    ent_clp = ttk.Entry(f_aero, width=15); ent_clp.grid(row=9, column=1, sticky="w", padx=5, pady=5)
    
    ttk.Label(f_aero, text="ピッチ減衰係数 Cmq:").grid(row=10, column=0, sticky="w", padx=5, pady=5)
    ent_cmq = ttk.Entry(f_aero, width=15); ent_cmq.grid(row=10, column=1, sticky="w", padx=5, pady=5)

    # --- Payload タブ ---
    f_payload = ttk.Frame(mainframe)
    add_custom_tab(f_payload, "ペイロード")
    
    payload_fields = [
        ("ペイロード搭載", "var_payload_exist"),
        ("質量 [kg]", "ent_payload_mass"),
        ("パラシュート CdS [m2]", "ent_payload_cds"),
        ("本体 Cd", "ent_payload_body_cd"),
        ("本体 基準面積 [m^2]", "ent_payload_body_area"),
    ]
    for i, (label, varname) in enumerate(payload_fields):
        ttk.Label(f_payload, text=label).grid(row=i, column=0, sticky="w", padx=5, pady=5)
        if "var_" in varname:
            ttk.Checkbutton(f_payload, variable=globals()[varname]).grid(row=i, column=1, sticky="w", padx=5, pady=5)
        else:
            globals()[varname] = ttk.Entry(f_payload, width=15)
            globals()[varname].grid(row=i, column=1, sticky="w", padx=5, pady=5)

    # --- Engine タブ ---
    f_engine = ttk.Frame(mainframe)
    add_custom_tab(f_engine, "エンジン")
    
    ttk.Label(f_engine, text="推力モデル:").grid(row=0, column=0, sticky="w", padx=5, pady=5)
    ttk.Radiobutton(f_engine, text="ファイルから読込 (CSV)", variable=var_engine_model, value="file").grid(row=0, column=1, sticky="w")
    ttk.Radiobutton(f_engine, text="設定値を使用", variable=var_engine_model, value="constant").grid(row=0, column=2, sticky="w")
    
    ttk.Label(f_engine, text="推力ファイル:").grid(row=1, column=0, sticky="w", padx=5, pady=5)
    ent_engine_thrust_file = ttk.Entry(f_engine, textvariable=var_thrust_file, width=28)
    ent_engine_thrust_file.grid(row=1, column=1, sticky="w", padx=5)
    add_tooltip(ent_engine_thrust_file)
    btn_thrust_file = create_btn(f_engine, "参照...", lambda: select_file(ent_engine_thrust_file, [('CSV files', '*.csv'), ('All files', '*.*')]))
    btn_thrust_file.grid(row=1, column=2, sticky="w", padx=5)

    fig_thrust = Figure(figsize=(4.2, 2.0), dpi=100)
    ax_thrust = fig_thrust.add_subplot(111)
    canvas_thrust = FigureCanvasTkAgg(fig_thrust, master=f_engine)
    canvas_thrust.get_tk_widget().grid(row=2, column=0, columnspan=3, pady=5, padx=5, sticky="w")

    def update_thrust_preview(*args):
        ax_thrust.clear()
        
        current_theme = cache_data.get("app_theme", "light")
        colors = THEMES.get(current_theme, THEMES["light"])
        
        fig_thrust.patch.set_facecolor(colors["plt_bg"])
        ax_thrust.set_facecolor(colors["plt_bg"])
        
        fg_color = colors["fg"]
        ax_thrust.tick_params(colors=fg_color, which='both')
        ax_thrust.xaxis.label.set_color(fg_color)
        ax_thrust.yaxis.label.set_color(fg_color)
        ax_thrust.title.set_color(fg_color)
        
        for spine in ax_thrust.spines.values():
            spine.set_edgecolor(fg_color)

        ax_thrust.grid(True, linestyle="--", alpha=0.5, color=fg_color)

        path = var_thrust_file.get().strip()
        jp_font = "MS Gothic"
        
        if path and os.path.exists(path):
            try:
                data = np.loadtxt(path, delimiter=',', skiprows=1, usecols=(0, 1))
                ax_thrust.plot(data[:, 0], data[:, 1], color='red', linewidth=1.5)
                filename = os.path.basename(path)
                ax_thrust.set_title(f"{filename}", fontsize=10, fontname=jp_font)
            except Exception:
                ax_thrust.set_title("ファイル読み込みエラー", fontsize=10, fontname=jp_font)
        else:
            ax_thrust.set_title("推力曲線プレビュー", fontsize=10, fontname=jp_font)

        ax_thrust.set_xlabel("時間 [s]", fontsize=8, fontname=jp_font)
        ax_thrust.set_ylabel("推力 [N]", fontsize=8, fontname=jp_font)
        
        fig_thrust.tight_layout()
        canvas_thrust.draw()

    var_thrust_file.trace_add("write", update_thrust_preview)

    ttk.Separator(f_engine, orient="horizontal").grid(row=3, column=0, columnspan=3, sticky="ew", pady=10)
    
    ttk.Label(f_engine, text="[推力モデル設定値]", font=("", 9, "bold")).grid(row=4, column=0, columnspan=3, sticky="w", padx=5)
    
    ttk.Label(f_engine, text="定数推力 [N]:").grid(row=5, column=0, sticky="w", padx=5, pady=5)
    ent_engine_const_thrust = ttk.Entry(f_engine, width=12); ent_engine_const_thrust.grid(row=5, column=1, sticky="w", padx=5)
    
    ttk.Label(f_engine, text="燃焼時間 [sec]:").grid(row=6, column=0, sticky="w", padx=5, pady=5)
    ent_engine_burn_time = ttk.Entry(f_engine, width=12); ent_engine_burn_time.grid(row=6, column=1, sticky="w", padx=5)
    
    ttk.Label(f_engine, text="比推力 Isp [sec]:").grid(row=7, column=0, sticky="w", padx=5, pady=5)
    ent_engine_isp = ttk.Entry(f_engine, width=12); ent_engine_isp.grid(row=7, column=1, sticky="w", padx=5)
    
    ttk.Label(f_engine, text="スロート直径 [m]:").grid(row=8, column=0, sticky="w", padx=5, pady=5)
    ent_engine_nozzle_throat = ttk.Entry(f_engine, width=12); ent_engine_nozzle_throat.grid(row=8, column=1, sticky="w", padx=5)
    
    ttk.Label(f_engine, text="開口比 (膨張比):").grid(row=9, column=0, sticky="w", padx=5, pady=5)
    ent_engine_nozzle_expand_ratio = ttk.Entry(f_engine, width=12); ent_engine_nozzle_expand_ratio.grid(row=9, column=1, sticky="w", padx=5)

    # --- Propellant タブ ---
    f_prop = ttk.Frame(mainframe)
    add_custom_tab(f_prop, "推進剤")
    
    prop_fields = [
        ("酸化剤質量 [kg]", "ent_prop_ox_mass"),
        ("酸化剤質量流量 [kg/s]", "ent_prop_ox_flowrate"),
        ("燃焼前燃料質量 [kg]", "ent_prop_fuel_mass"),
        ("消費燃料質量 [kg]", "ent_prop_delta_fuel"),
        ("燃料質量流量 [kg/s]", "ent_prop_fuel_flowrate"),
        ("燃料外径 [m]", "ent_prop_fuel_od"),
        ("燃料内径 [m]", "ent_prop_fuel_id"),
        ("燃料長 [m]", "ent_prop_fuel_length")
    ]
    for i, (label, varname) in enumerate(prop_fields):
        ttk.Label(f_prop, text=label).grid(row=i, column=0, sticky="w", padx=5, pady=5)
        globals()[varname] = ttk.Entry(f_prop, width=10)
        globals()[varname].grid(row=i, column=1, sticky="w", padx=5, pady=5)

    # --- 拡張解析 タブ ---
    f_ext = ttk.Frame(mainframe)
    add_custom_tab(f_ext, "拡張解析")
    
    ttk.Label(f_ext, text="【テレメトリ / 地上局追尾】", font=("", 9, "bold")).grid(row=0, column=0, columnspan=2, sticky="w", padx=5, pady=5)
    
    ttk.Label(f_ext, text="テレメトリ解析を有効にする:").grid(row=1, column=0, sticky="w", padx=15, pady=2)
    ttk.Checkbutton(f_ext, variable=var_telemetry_enable).grid(row=1, column=1, sticky="w", pady=2)
    
    ttk.Label(f_ext, text="受信点 (緯度 / 経度):").grid(row=2, column=0, sticky="w", padx=15, pady=2)
    f_rx = ttk.Frame(f_ext)
    f_rx.grid(row=2, column=1, columnspan=2, sticky="w") 
    ent_rx_lat = ttk.Entry(f_rx, width=10); ent_rx_lat.pack(side="left", padx=(0, 2))
    ent_rx_lon = ttk.Entry(f_rx, width=10); ent_rx_lon.pack(side="left", padx=2)
    
    btn_rx_map = create_btn(f_rx, "地図から指定", lambda: open_map_selector(ent_rx_lat, ent_rx_lon))
    btn_rx_map.pack(side="left", padx=(5, 0))

    ttk.Label(f_ext, text="受信点 高度 [m]:").grid(row=3, column=0, sticky="w", padx=15, pady=2)
    ent_rx_alt = ttk.Entry(f_ext, width=10); ent_rx_alt.grid(row=3, column=1, sticky="w")

    ttk.Separator(f_ext, orient="horizontal").grid(row=4, column=0, columnspan=2, sticky="ew", pady=10)

    ttk.Label(f_ext, text="【空力加熱 / アブレーション】", font=("", 9, "bold")).grid(row=5, column=0, columnspan=2, sticky="w", padx=5, pady=5)
    
    ttk.Label(f_ext, text="空力加熱解析を有効にする:").grid(row=6, column=0, sticky="w", padx=15, pady=2)
    ttk.Checkbutton(f_ext, variable=var_heating_enable).grid(row=6, column=1, sticky="w", pady=2)
    
    heat_fields = [
        ("初期表面温度 [K]:", "ent_h_tinit"),
        ("ノーズチップ半径 [m]:", "ent_h_rnose"),
        ("ノーズチップ厚さ [m]:", "ent_h_thick"),
        ("材料密度 [kg/m^3]:", "ent_h_rho"),
        ("比熱 [J/kg-K]:", "ent_h_c"),
        ("表面放射率:", "ent_h_eps"),
        ("アブレーション温度 [K]:", "ent_h_tabl"),
        ("蒸発熱 [kJ/kg]:", "ent_h_hvap")
    ]
    for i, (label, varname) in enumerate(heat_fields):
        ttk.Label(f_ext, text=label).grid(row=7+i, column=0, sticky="w", padx=15, pady=2)
        globals()[varname] = ttk.Entry(f_ext, width=12)
        globals()[varname].grid(row=7+i, column=1, sticky="w")


    # --------------------------------------------------
    # 右側パネル: シミュレーション実行エリア UI構築
    # --------------------------------------------------
    ttk.Label(frame_right, text="【シミュレーション実行】", font=("", 10, "bold")).pack(anchor="w", pady=(0, 10))

    ttk.Label(frame_right, text="シミュレーションの種類:").pack(anchor="w")
    frame_sim_type = ttk.Frame(frame_right)
    frame_sim_type.pack(anchor="w", padx=5, pady=5)
    ttk.Radiobutton(frame_sim_type, text="Single", variable=var_sim_type, value="single").pack(side="left", padx=(0, 10))
    ttk.Radiobutton(frame_sim_type, text="Multi", variable=var_sim_type, value="multi").pack(side="left")

    ttk.Label(frame_right, text="出力ファイル選択:").pack(anchor="w")
    frame_output = ttk.Frame(frame_right)
    frame_output.pack(anchor="w", padx=5, pady=5)
    ttk.Checkbutton(frame_output, text="ログ (CSV)", variable=var_out_csv).pack(side="left", padx=(0, 10))
    ttk.Checkbutton(frame_output, text="グラフ (PNG)", variable=var_out_png).pack(side="left", padx=(0, 10))
    ttk.Checkbutton(frame_output, text="地図データ (KML)", variable=var_out_kml).pack(side="left")

    ttk.Separator(frame_right, orient="horizontal").pack(fill="x", pady=10)

    ttk.Label(frame_right, text="保存先フォルダ:").pack(anchor="w")
    frame_save_dir = ttk.Frame(frame_right)
    frame_save_dir.pack(anchor="w", fill="x", padx=5, pady=5)
    ent_save_dir = ttk.Entry(frame_save_dir, width=22)
    ent_save_dir.pack(side="left", padx=(0, 5))
    add_tooltip(ent_save_dir)
    
    def select_save_dir():
        path = filedialog.askdirectory()
        if path: set_ent(ent_save_dir, path)
            
    btn_save_dir = create_btn(frame_save_dir, "参照...", select_save_dir)
    btn_save_dir.pack(side="left")

    ttk.Label(frame_right, text="出力名:").pack(anchor="w")
    ent_result_name = ttk.Entry(frame_right)
    ent_result_name.pack(fill="x", padx=5, pady=5)

    ttk.Checkbutton(frame_right, text="出力名の頭に 年月日_時間 を追加", variable=var_add_timestamp).pack(anchor="w", padx=5, pady=5)

    ttk.Label(frame_right, text="【出力フォルダ名 プレビュー】").pack(anchor="w", pady=(10, 0))
    lbl_preview = ttk.Label(frame_right, text="", foreground="blue", font=("", 9, "bold"))
    lbl_preview.pack(anchor="w", padx=5, pady=(0, 10))

    def update_preview(*args):
        sim_type = var_sim_type.get()
        base_name = ent_result_name.get().strip()
        if var_add_timestamp.get():
            now_str = datetime.datetime.now().strftime("%y%m%d_%H%M")
            prefix = f"{now_str}_{sim_type}"
        else:
            prefix = sim_type
            
        lbl_preview.config(text=f"{prefix}_{base_name}" if base_name else prefix)

    ent_result_name.bind("<KeyRelease>", update_preview)
    var_add_timestamp.trace_add("write", update_preview)
    var_sim_type.trace_add("write", update_preview)

    ttk.Separator(frame_right, orient="horizontal").pack(fill="x", pady=15)

    progress_var = tk.DoubleVar()
    pb = ttk.Progressbar(frame_right, variable=progress_var, maximum=100)
    pb.pack(fill="x", padx=5, pady=5)

    frame_status = ttk.Frame(frame_right)
    frame_status.pack(fill="x", padx=5)

    lbl_progress_text = ttk.Label(frame_status, text="待機中...")
    lbl_progress_text.pack(side="left")

    btn_open_folder = create_btn(frame_status, "📂 出力フォルダを開く", lambda: None)
    btn_open_folder.pack_forget()

    lbl_elapsed_time = ttk.Label(frame_right, text="経過時間: 00:00.00")
    lbl_elapsed_time.pack(anchor="w", padx=5)

    btn_toggle = tk.Button(frame_right, text="▶ シミュレーション開始", bg="#90ee90", fg="black", font=("", 11, "bold"), command=toggle_simulation)
    btn_toggle.pack(fill="x", ipady=8, pady=(5, 10))

    frame_bottom_corner = ttk.Frame(frame_right)
    frame_bottom_corner.pack(side="bottom", anchor="e", pady=(20, 0))

    btn_theme = create_btn(frame_bottom_corner, "🌙 ダークモード", toggle_theme, width=14)
    btn_theme.config(pady=5)
    btn_theme.pack()


    # --------------------------------------------------
    # データ入出力関数群 (get_input_dict / load_config_to_form)
    # --------------------------------------------------
    def get_input_dict():
        return {
            "Solver": {
                "Auto End Time": bool(var_auto_end_time.get()),
                "End Time [sec]": float(ent_end_time.get() or 0),
                "Time Step [sec]": float(ent_time_step.get() or 0)
            },
            "Wind": {
                "Wind File Exist": (var_wind_model.get() != "none"), 
                "Wind File": ent_wind_file.get().strip(),
                "Wind Model": var_wind_model.get(),
                "Dir Min": float(ent_w_dir_min.get() or 0),
                "Dir Max": float(ent_w_dir_max.get() or 0),
                "Dir Step": float(ent_w_dir_step.get() or 0),
                "Vel Min": float(ent_w_vel_min.get() or 0),
                "Vel Max": float(ent_w_vel_max.get() or 0),
                "Vel Step": float(ent_w_vel_step.get() or 0),
                "Ref Height": float(ent_w_ref_h.get() or 0),
                "Exponent": float(ent_w_exp.get() or 0), "Altitude Max": float(ent_w_alt_max.get() or 0)
            },
            "Launch Pad": {
                "Date": ent_launch_date.get(),
                "Site": [float(ent_lat.get() or 0), float(ent_lon.get() or 0), float(ent_h.get() or 0)],
                "Launch Azimuth [deg]": float(ent_az.get() or 0),
                "Launch Elevation [deg]": float(ent_elevation.get() or 0),
                "Launch Roll Angle [deg]": float(ent_roll.get() or 0),
                "Launcher Rail Length [m]": float(ent_rail_length.get() or 0),
                "Input Magnetic Azimuth": bool(var_input_mag.get())
            },
            "Structure": {
                "Length [m]": float(ent_length.get() or 0),
                "Diameter [m]": float(ent_diameter.get() or 0),
                "Dry Mass [kg]": float(ent_dry_mass.get() or 0),
                "Dry Length-C.G. [m]": float(ent_dry_cg.get() or 0),
                "Initial Oxidizer Length-C.G. [m]": float(ent_ox_cg.get() or 0),
                "Fuel Length-C.G. [m]": float(ent_fuel_cg.get() or 0),
                "Length End-to-Tank [m]": float(ent_len_end_tank.get() or 0),
                "Dry Inertia-Moment Roll-Axis [kg*m^2]": float(ent_inertia_roll.get() or 0),
                "Dry Inertia-Moment Pitch-Axis [kg*m^2]": float(ent_inertia_pitch.get() or 0),
                "Tip-Off Calculation Exist": bool(var_tipoff_exist.get()),
                "Upper Launch Lug [m]": float(ent_upper_lug.get() or 0),
                "Lower Launch Lug [m]": float(ent_lower_lug.get() or 0)
            },
            "Parachute": {
                "Timer Mode": bool(var_timer_mode.get()),
                "1st Parachute CdS [m2]": float(ent_cds1.get() or 0),
                "1st Timer [s]": float(ent_timer1.get() or 0),
                "2nd Parachute Exist": bool(var_para2_exist.get()),
                "2nd Parachute CdS [m2]": float(ent_cds2.get() or 0),
                "2nd Parachute Opening Altitude [m]": float(ent_alt2.get() or 0),
                "2nd Timer Min [s]": float(ent_timer2min.get() or 0),
                "2nd Timer Max [s]": float(ent_timer2max.get() or 0),
            },
            "Aero": {
                "Cd File": ent_cd_file.get().strip(),
                "Cd File Exist": bool(ent_cd_file.get().strip()),
                "Constant Cd": float(ent_const_cd.get() or 0),
                "Length-C.P. File": ent_lcp_file.get().strip(),
                "Length-C.P. File Exist": bool(ent_lcp_file.get().strip()),
                "Constant Length-C.P. from Nosetip [m]": float(ent_const_lcp.get() or 0),
                "CNa File": ent_cna_file.get().strip(),
                "CNa File Exist": bool(ent_cna_file.get().strip()),
                "Constant Normal Coefficient CNa": float(ent_const_cna.get() or 0),
                "Roll Dumping Moment Coefficient Clp": float(ent_clp.get() or 0),
                "Pitch Dumping Moment Coefficient Cmq": float(ent_cmq.get() or 0)
            },
            "Payload": {
                "Payload Exist": bool(var_payload_exist.get()),
                "Mass [kg]": float(ent_payload_mass.get() or 0),
                "Parachute CdS [m2]": float(ent_payload_cds.get() or 0),
                "body_Cd": float(ent_payload_body_cd.get() or 0),
                "body_area[m^2]": float(ent_payload_body_area.get() or 0)
            },
            "Engine": {
                "Thrust File": ent_engine_thrust_file.get().strip(),
                "File Exist": (var_engine_model.get() == "file" and bool(ent_engine_thrust_file.get().strip())),
                "Engine Model": var_engine_model.get(),
                "Constant Thrust [N]": float(ent_engine_const_thrust.get() or 0),
                "Burn Time [sec]": float(ent_engine_burn_time.get() or 0),
                "Isp [sec]": float(ent_engine_isp.get() or 0),
                "Nozzle Throat Diameter [m]": float(ent_engine_nozzle_throat.get() or 0),
                "Nozzle Expansion Ratio": float(ent_engine_nozzle_expand_ratio.get() or 0)
            },
            "Propellant": {
                "Oxidizer Mass [kg]": float(ent_prop_ox_mass.get() or 0),
                "Oxidizer Mass Flow Rate [kg/s]": float(ent_prop_ox_flowrate.get() or 0),
                "Fuel Mass Before Burn [kg]": float(ent_prop_fuel_mass.get() or 0),
                "Delta Fuel Mass [kg]": float(ent_prop_delta_fuel.get() or 0),
                "Fuel Mass Flow Rate [kg/s]": float(ent_prop_fuel_flowrate.get() or 0),
                "Fuel Outside Diameter [m]": float(ent_prop_fuel_od.get() or 0),
                "Fuel Inside Diameter [m]": float(ent_prop_fuel_id.get() or 0),
                "Fuel Length [m]": float(ent_prop_fuel_length.get() or 0)
            },
            "Heating": {
                "Enable": bool(var_heating_enable.get()),
                "T_init": float(ent_h_tinit.get() or 0),
                "R_nosetip": float(ent_h_rnose.get() or 0),
                "Thickness": float(ent_h_thick.get() or 0),
                "Density": float(ent_h_rho.get() or 0),
                "Specific Heat": float(ent_h_c.get() or 0),
                "Emissivity": float(ent_h_eps.get() or 0),
                "T_ablation": float(ent_h_tabl.get() or 0),
                "H_vaporization": float(ent_h_hvap.get() or 0)
            },
            "Telemetry": {
                "Enable": bool(var_telemetry_enable.get()),
                "Rx Lat": float(ent_rx_lat.get() or 0),
                "Rx Lon": float(ent_rx_lon.get() or 0),
                "Rx Alt": float(ent_rx_alt.get() or 0)
            },
            "Output": {
                "CSV": bool(var_out_csv.get()),
                "PNG": bool(var_out_png.get()),
                "KML": bool(var_out_kml.get())
            },
            "System": {
                "Save Directory": ent_save_dir.get().strip(),
                "Result Name": ent_result_name.get().strip(),
                "Simulation Mode": var_sim_type.get()
            }
        }

    def load_config_to_form(config):
        s = config.get("Solver", {})
        w = config.get("Wind", {})
        lp = config.get("Launch Pad", {})
        st = config.get("Structure", {})
        pa = config.get("Parachute", {})
        ae = config.get("Aero", {})
        py = config.get("Payload", {})
        eg = config.get("Engine", {})
        pr = config.get("Propellant", {})
        ht = config.get("Heating", {})
        tl = config.get("Telemetry", {})
        sy = config.get("System", {})

        var_auto_end_time.set(1 if s.get("Auto End Time", 1) else 0)
        set_ent(ent_end_time, s.get("End Time [sec]", 50.0))
        set_ent(ent_time_step, s.get("Time Step [sec]", 0.1))

        var_wind_model.set(w.get("Wind Model", "law"))
        set_ent(ent_wind_file, w.get("Wind File") or "")
        set_ent(ent_w_dir_min, w.get("Dir Min", 0.0))
        set_ent(ent_w_dir_max, w.get("Dir Max", 270.0))
        set_ent(ent_w_dir_step, w.get("Dir Step", 90.0))
        set_ent(ent_w_vel_min, w.get("Vel Min", 1.0))
        set_ent(ent_w_vel_max, w.get("Vel Max", 5.0))
        set_ent(ent_w_vel_step, w.get("Vel Step", 1.0))
        set_ent(ent_w_ref_h, w.get("Ref Height", 4.0))
        set_ent(ent_w_exp, w.get("Exponent", 6.0))
        set_ent(ent_w_alt_max, w.get("Altitude Max", 10000.0))

        set_ent(ent_launch_date, lp.get("Date") or "2026/01/01 00:00")
        site = lp.get("Site", [35.0, 140.0, 0.0])
        set_ent(ent_lat, site[0] if len(site) > 0 else 0)
        set_ent(ent_lon, site[1] if len(site) > 1 else 0)
        set_ent(ent_h, site[2] if len(site) > 2 else 0)
        set_ent(ent_az, lp.get("Launch Azimuth [deg]", 180.0))
        set_ent(ent_elevation, lp.get("Launch Elevation [deg]", 50.0))
        set_ent(ent_roll, lp.get("Launch Roll Angle [deg]", 0.0))
        set_ent(ent_rail_length, lp.get("Launcher Rail Length [m]", 5.0))
        var_input_mag.set(1 if lp.get("Input Magnetic Azimuth", 1) else 0)

        set_ent(ent_length, st.get("Length [m]", 1.7))
        set_ent(ent_diameter, st.get("Diameter [m]", 0.162))
        set_ent(ent_dry_mass, st.get("Dry Mass [kg]", 4.522))
        set_ent(ent_dry_cg, st.get("Dry Length-C.G. [m]", 0.745))
        set_ent(ent_ox_cg, st.get("Initial Oxidizer Length-C.G. [m]", 0.734))
        set_ent(ent_fuel_cg, st.get("Fuel Length-C.G. [m]", 0.141))
        set_ent(ent_len_end_tank, st.get("Length End-to-Tank [m]", 0.303))
        set_ent(ent_inertia_roll, st.get("Dry Inertia-Moment Roll-Axis [kg*m^2]", 0.05))
        set_ent(ent_inertia_pitch, st.get("Dry Inertia-Moment Pitch-Axis [kg*m^2]", 2.2))
        var_tipoff_exist.set(1 if st.get("Tip-Off Calculation Exist", 1) else 0)
        set_ent(ent_upper_lug, st.get("Upper Launch Lug [m]", 0.616))
        set_ent(ent_lower_lug, st.get("Lower Launch Lug [m]", 1.695))

        var_timer_mode.set(1 if pa.get("Timer Mode", 1) else 0)
        set_ent(ent_cds1, pa.get("1st Parachute CdS [m2]", 0.8))
        set_ent(ent_timer1, pa.get("1st Timer [s]", 7.0))
        var_para2_exist.set(1 if pa.get("2nd Parachute Exist", 0) else 0)
        set_ent(ent_cds2, pa.get("2nd Parachute CdS [m2]", 0.5))
        set_ent(ent_alt2, pa.get("2nd Parachute Opening Altitude [m]", 100.0))
        set_ent(ent_timer2min, pa.get("2nd Timer Min [s]", 0.0))
        set_ent(ent_timer2max, pa.get("2nd Timer Max [s]", 0.0))

        set_ent(ent_cd_file, ae.get("Cd File") or "")
        var_cd_file_exist.set(1 if ae.get("Cd File Exist", 0) else 0)
        set_ent(ent_const_cd, ae.get("Constant Cd", 0.37))
        set_ent(ent_lcp_file, ae.get("Length-C.P. File") or "")
        var_lcp_file_exist.set(1 if ae.get("Length-C.P. File Exist", 0) else 0)
        set_ent(ent_const_lcp, ae.get("Constant Length-C.P. from Nosetip [m]", 1.103))
        set_ent(ent_cna_file, ae.get("CNa File") or "")
        var_cna_file_exist.set(1 if ae.get("CNa File Exist", 0) else 0)
        set_ent(ent_const_cna, ae.get("Constant Normal Coefficient CNa", 8.23))
        set_ent(ent_clp, ae.get("Roll Dumping Moment Coefficient Clp", 0.01))
        set_ent(ent_cmq, ae.get("Pitch Dumping Moment Coefficient Cmq", 2.68))

        var_payload_exist.set(1 if py.get("Payload Exist", 0) else 0)
        set_ent(ent_payload_mass, py.get("Mass [kg]", 0.458))
        set_ent(ent_payload_cds, py.get("Parachute CdS [m2]", 0.044))
        set_ent(ent_payload_body_cd, py.get("body_Cd", 0.8))
        set_ent(ent_payload_body_area, py.get("body_area[m^2]", 0.00385))

        var_engine_model.set(eg.get("Engine Model", "file"))
        set_ent(ent_engine_thrust_file, eg.get("Thrust File") or "")
        set_ent(ent_engine_const_thrust, eg.get("Constant Thrust [N]", 349.5855))
        set_ent(ent_engine_burn_time, eg.get("Burn Time [sec]", 1.78))
        set_ent(ent_engine_isp, eg.get("Isp [sec]", 141.2299))
        set_ent(ent_engine_nozzle_throat, eg.get("Nozzle Throat Diameter [m]", 0.0155))
        set_ent(ent_engine_nozzle_expand_ratio, eg.get("Nozzle Expansion Ratio", 2.45))

        set_ent(ent_prop_ox_mass, pr.get("Oxidizer Mass [kg]", 0.450))
        set_ent(ent_prop_ox_flowrate, pr.get("Oxidizer Mass Flow Rate [kg/s]", 0.2528))
        set_ent(ent_prop_fuel_mass, pr.get("Fuel Mass Before Burn [kg]", 0.382))
        set_ent(ent_prop_delta_fuel, pr.get("Delta Fuel Mass [kg]", 0.047))
        set_ent(ent_prop_fuel_flowrate, pr.get("Fuel Mass Flow Rate [kg/s]", 0.025))
        set_ent(ent_prop_fuel_od, pr.get("Fuel Outside Diameter [m]", 0.0442))
        set_ent(ent_prop_fuel_id, pr.get("Fuel Inside Diameter [m]", 0.0251))
        set_ent(ent_prop_fuel_length, pr.get("Fuel Length [m]", 0.243))

        var_heating_enable.set(1 if ht.get("Enable", False) else 0)
        set_ent(ent_h_tinit, ht.get("T_init", 298.15))
        set_ent(ent_h_rnose, ht.get("R_nosetip", 0.0086))
        set_ent(ent_h_thick, ht.get("Thickness", 0.002))
        set_ent(ent_h_rho, ht.get("Density", 1270.0))
        set_ent(ent_h_c, ht.get("Specific Heat", 1592.0))
        set_ent(ent_h_eps, ht.get("Emissivity", 0.8))
        set_ent(ent_h_tabl, ht.get("T_ablation", 600.0))
        set_ent(ent_h_hvap, ht.get("H_vaporization", 9288.48))

        var_telemetry_enable.set(1 if tl.get("Enable", False) else 0)
        set_ent(ent_rx_lat, tl.get("Rx Lat", 40.2488))
        set_ent(ent_rx_lon, tl.get("Rx Lon", 140.012))
        set_ent(ent_rx_alt, tl.get("Rx Alt", 0.0))

        out_cfg = config.get("Output", {})
        #var_out_csv.set(1 if out_cfg.get("CSV", True) else 0)
        #var_out_png.set(1 if out_cfg.get("PNG", True) else 0)
        #var_out_kml.set(1 if out_cfg.get("KML", True) else 0)

        #set_ent(ent_save_dir, sy.get("Save Directory") or "")
        set_ent(ent_result_name, sy.get("Result Name") or "")

    # --------------------------------------------------
    # 初期化・イベントバインド
    # --------------------------------------------------
    def on_entry_focus_out(event):
        w = event.widget
        exclude_entries = {
            ent_setting_name,
            ent_launch_date,
            ent_save_dir,
            ent_result_name, 
            ent_wind_file,
            ent_cd_file,
            ent_lcp_file,
            ent_cna_file,
            ent_engine_thrust_file
        }
        if w in exclude_entries:
            return
            
        original_val = w.get()
        val = re.sub(r'\s+', '', original_val)
        
        if not val:
            val = getattr(w, '_default_value', "0")
        
        match = re.search(r'[-+]?\d*\.?\d+', val)
        
        if match:
            clean_str = match.group()
            try:
                f_val = float(clean_str)
                
                if w in {ent_lat, ent_lon, ent_rx_lat, ent_rx_lon}:
                    f_val = round(f_val, 6)
                
                if f_val.is_integer():
                    new_val = str(int(f_val))
                else:
                    new_val = str(f_val)
            except ValueError:
                new_val = getattr(w, '_default_value', "0")
        else:
            new_val = getattr(w, '_default_value', "0")
            
        if original_val != new_val:
            w.delete(0, tk.END)
            w.insert(0, new_val)

    def setup_entries(widget):
        if isinstance(widget, (tk.Entry, ttk.Entry)):
            widget._default_value = widget.get()
            widget.bind("<FocusOut>", on_entry_focus_out, add="+")
        for child in widget.winfo_children():
            setup_entries(child)
            
    load_config_to_form(DEFAULT_CONFIG)
    setup_entries(root)
    load_config_to_form(load_last_config() or DEFAULT_CONFIG)

    def focus_out_all(event):
        if not isinstance(event.widget, (tk.Entry, ttk.Entry)): 
            root.focus_set()
                
        if event.widget == setting_listbox and setting_listbox.size() > 0:
            index = setting_listbox.nearest(event.y)
            bbox = setting_listbox.bbox(index)
            if bbox:
                item_bottom_y = bbox[1] + bbox[3]
                if event.y > item_bottom_y:
                    return "break"
            
    root.bind("<Button-1>", focus_out_all)
    root.bind_class("Entry", "<Return>", lambda e: root.focus_set())
    root.bind_class("TEntry", "<Return>", lambda e: root.focus_set())
    
    root.withdraw() 

    # --------------------------------------------------
    # 最小ウィンドウサイズ計算
    # --------------------------------------------------
    for f in tab_frames:
        f.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
        
    root.update_idletasks()
    
    fixed_tab_w = mainframe.winfo_reqwidth()
    fixed_tab_h = mainframe.winfo_reqheight()
    
    for f in tab_frames:
        f.grid_forget()
        
    mainframe.config(width=fixed_tab_w, height=fixed_tab_h)
    mainframe.pack_propagate(False)

    min_w = frame_left.winfo_reqwidth() + max(tab_btn_frame.winfo_reqwidth(), fixed_tab_w) + frame_right.winfo_reqwidth() + 60
    min_h = max(frame_left.winfo_reqheight(), frame_right.winfo_reqheight(), (tab_btn_frame.winfo_reqheight() + fixed_tab_h)) + 60

    root.minsize(min_w, min_h)

    # --------------------------------------------------
    # アプリ状態の復元
    # --------------------------------------------------
    load_config_to_form(DEFAULT_CONFIG)
    setup_entries(root)
    load_config_to_form(load_last_config() or DEFAULT_CONFIG)

    var_sim_type.set(cache_data.get("last_sim_type", "single"))
    var_out_csv.set(cache_data.get("last_out_csv", 1))
    var_out_png.set(cache_data.get("last_out_png", 1))
    var_out_kml.set(cache_data.get("last_out_kml", 1))
    
    last_cfg = load_last_config() or {}
    last_sy = last_cfg.get("System", {})
    if last_sy.get("Save Directory"):
        set_ent(ent_save_dir, last_sy["Save Directory"])
    
    update_setting_list()
    saved_theme = cache_data.get("app_theme", "light")
    apply_theme(saved_theme)
    btn_theme.config(text="☀️ ライトモード" if saved_theme == "dark" else "🌙 ダークモード")
    
    # --------------------------------------------------
    # UI表示
    # --------------------------------------------------
    show_tab(0)
    update_preview()
    root.state('zoomed')
    root.deiconify()
    root.mainloop()