import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox, filedialog
import socket
import threading
import time
import json
import math
import logging
from queue import Queue
from collections import deque
from enum import Enum, auto
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

# PID Autotune classes
class PIDAutotuneState(Enum):
    OFF = auto()
    RELAY_STEP_UP = auto()
    RELAY_STEP_DOWN = auto()
    SUCCEEDED = auto()
    FAILED = auto()
    READY = auto()

class PIDAutotune:
    class PIDParams:
        def __init__(self, Kp, Ki, Kd):
            self.Kp = Kp
            self.Ki = Ki
            self.Kd = Kd

    PEAK_AMPLITUDE_TOLERANCE = 0.05

    _tuning_rules = {
        "ziegler-nichols": [0.6, 1.2, 0.075],
        "tyreus-luyben": [0.4545,  0.2066, 0.07214],
        "ciancone-marlin": [0.303, 0.1364, 0.0481],
        "pessen-integral": [0.7, 1.75, 0.105],
        "some-overshoot": [0.333, 0.667,  0.111],
        "no-overshoot": [0.2, 0.4,  0.0667]
    }

    def __init__(self, setpoint, out_step=0.5, lookback=60,
                 noiseband=0.5, sampletime=1.0):
        if setpoint is None:
            raise ValueError('setpoint must be specified')

        self._inputs = deque(maxlen=round(lookback / sampletime))
        self._setpoint = setpoint
        self._outputstep = out_step
        self._noiseband = noiseband
        self._out_min = -out_step
        self._out_max = out_step
        self._state = PIDAutotuneState.OFF
        self._peak_timestamps = deque(maxlen=5)
        self._peaks = deque(maxlen=5)
        self._output = 0
        self._last_run_timestamp = 0
        self._peak_type = 0
        self._peak_count = 0
        self._initial_output = 0  # Initialize this
        self._induced_amplitude = 0
        self._Ku = 0
        self._Pu = 0

    def set_initial_output(self, output):
        """Set the initial output value for autotune"""
        self._initial_output = output
        self._output = output

    def set_param(self, target, step, noiseband, sampletime, lookback):
        self._setpoint = target
        self._outputstep = step
        self._out_max = step
        self._out_min = -step
        self._noiseband = noiseband
        self._inputs = deque(maxlen=round(lookback / sampletime))

    def set_ready(self):
        self._state = PIDAutotuneState.READY
        self._peak_count = 0

    def set_off(self):
        self._state = PIDAutotuneState.OFF

    def state(self):
        """Get the current state."""
        return self._state

    def output(self):
        """Get the last output value."""
        return self._output

    def tuning_rules(self):
        """Get a list of all available tuning rules."""
        return self._tuning_rules.keys()

    def get_pid_parameters(self, tuning_rule='ziegler-nichols'):
        """Get PID parameters.

        Args:
            tuning_rule (str): Sets the rule which should be used to calculate
                the parameters.
        """
        if tuning_rule not in self._tuning_rules:
            raise ValueError(f"Unknown tuning rule: {tuning_rule}")
            
        divisors = self._tuning_rules[tuning_rule]
        kp = self._Ku * divisors[0]
        ki = divisors[1] * self._Ku / self._Pu if self._Pu != 0 else 0
        kd = divisors[2] * self._Ku * self._Pu
        return self.PIDParams(kp, ki, kd)

    def run(self, input_val, time_input):
        """To autotune a system, this method must be called periodically.

        Args:
            input_val (float): The temperature input value.
            time_input (float): Current time in seconds.

        Returns:
            `true` if tuning is finished, otherwise `false`.
        """
        now = time_input * 1000

        if self._state not in {
            PIDAutotuneState.RELAY_STEP_DOWN,
            PIDAutotuneState.RELAY_STEP_UP,
        }:
            self._state = PIDAutotuneState.RELAY_STEP_UP

        self._last_run_timestamp = now

        # check input and change relay state if necessary
        if (self._state == PIDAutotuneState.RELAY_STEP_UP
                and input_val > self._setpoint + self._noiseband):
            self._state = PIDAutotuneState.RELAY_STEP_DOWN
            logging.debug('switched state: {0}'.format(self._state))
            logging.debug('input: {0}'.format(input_val))
        elif (self._state == PIDAutotuneState.RELAY_STEP_DOWN
                and input_val < self._setpoint - self._noiseband):
            self._state = PIDAutotuneState.RELAY_STEP_UP
            logging.debug('switched state: {0}'.format(self._state))
            logging.debug('input: {0}'.format(input_val))

        # set output
        if self._state == PIDAutotuneState.RELAY_STEP_UP:
            self._output = self._initial_output + self._outputstep
        elif self._state == PIDAutotuneState.RELAY_STEP_DOWN:
            self._output = self._initial_output - self._outputstep

        # respect output limits
        self._output = min(self._output, self._out_max)
        self._output = max(self._output, self._out_min)

        # identify peaks
        is_max = True
        is_min = True

        for val in self._inputs:
            is_max = is_max and (input_val >= val)
            is_min = is_min and (input_val <= val)

        self._inputs.append(input_val)

        # we don't trust the maxes or mins until the input array is full
        if len(self._inputs) < self._inputs.maxlen:
            return False

        # increment peak count and record peak time for maxima and minima
        inflection = False

        # peak types:
        # -1: minimum
        # +1: maximum
        if is_max:
            if self._peak_type == -1:
                inflection = True
            self._peak_type = 1
        elif is_min:
            if self._peak_type == 1:
                inflection = True
            self._peak_type = -1

        # update peak times and values
        if inflection:
            self._peak_count += 1
            self._peaks.append(input_val)
            self._peak_timestamps.append(now)
            logging.debug('found peak: {0}'.format(input_val))
            logging.debug('peak count: {0}'.format(self._peak_count))

        # check for convergence of induced oscillation
        # convergence of amplitude assessed on last 4 peaks (1.5 cycles)
        self._induced_amplitude = 0

        if inflection and (self._peak_count > 4):
            abs_max = self._peaks[-2]
            abs_min = self._peaks[-2]
            for i in range(0, len(self._peaks) - 2):
                self._induced_amplitude += abs(self._peaks[i]
                                               - self._peaks[i+1])
                abs_max = max(self._peaks[i], abs_max)
                abs_min = min(self._peaks[i], abs_min)

            self._induced_amplitude /= 6.0

            # check convergence criterion for amplitude of induced oscillation
            amplitude_dev = ((0.5 * (abs_max - abs_min)
                              - self._induced_amplitude)
                             / self._induced_amplitude)

            logging.debug('amplitude: {0}'.format(self._induced_amplitude))
            logging.debug('amplitude deviation: {0}'.format(amplitude_dev))

            if amplitude_dev < self.PEAK_AMPLITUDE_TOLERANCE:
                self._state = PIDAutotuneState.SUCCEEDED

        # if the autotune has not already converged
        # terminate after 10 cycles
        if self._peak_count >= 20:
            self._output = 0
            self._state = PIDAutotuneState.FAILED
            return True

        if self._state == PIDAutotuneState.SUCCEEDED:
            self._output = 0
            logging.debug('peak finding successful')

            # calculate ultimate gain
            self._Ku = 4.0 * self._outputstep / \
                (self._induced_amplitude * math.pi)

            # calculate ultimate period in seconds
            period1 = self._peak_timestamps[3] - self._peak_timestamps[1]
            period2 = self._peak_timestamps[4] - self._peak_timestamps[2]
            self._Pu = 0.5 * (period1 + period2) / 1000.0

            return True
        return False

# Main Device Controller
class DeviceController:
    def __init__(self, root):
        self.root = root
        self.root.title("Dual Channel TEC Controller with PID Autotune")
        self.root.geometry("1400x900")
        
        # TCP connection variables
        self.socket = None
        self.connected = False
        self.listening = False
        self.host = "192.168.1.26"
        self.port = 23
        
        # Data storage for plotting
        self.max_data_points = 100
        self.time_data = {0: deque(maxlen=self.max_data_points),
                         1: deque(maxlen=self.max_data_points)}
        self.temp_data = {0: deque(maxlen=self.max_data_points),
                         1: deque(maxlen=self.max_data_points)}
        self.tec_i_data = {0: deque(maxlen=self.max_data_points),
                          1: deque(maxlen=self.max_data_points)}
        
        # Monitoring window
        self.monitor_window = None
        self.monitor_text = None
        
        # Auto-report control
        self.auto_report_job = None
        self.update_interval = 1000  # Default 1 second
        self.line_counter = 0
        self.max_lines = 100
        
        # PID Autotune
        self.autotune_running = {0: False, 1: False}
        self.autotune_tuners = {0: None, 1: None}
        self.autotune_jobs = {0: None, 1: None}
        
        # PID Status tracking
        self.pid_status = {0: "unknown", 1: "unknown"}  # "enabled", "disabled", "unknown"
        
        # Create GUI
        self.create_widgets()
        
        # Message queue for thread-safe GUI updates
        self.message_queue = Queue()
        self.process_queue()
        
    def create_widgets(self):
        # Main container with connection bar at top
        main_container = ttk.Frame(self.root)
        main_container.pack(fill="both", expand=True)
        
        # Connection bar at top
        conn_frame = ttk.LabelFrame(main_container, text="Connection", padding=10)
        conn_frame.pack(fill="x", padx=10, pady=5)
        
        # Connection controls in a single row
        conn_row = ttk.Frame(conn_frame)
        conn_row.pack(fill="x")
        
        ttk.Label(conn_row, text="Host:").pack(side="left", padx=(0, 5))
        self.host_entry = ttk.Entry(conn_row, width=20)
        self.host_entry.pack(side="left", padx=(0, 20))
        self.host_entry.insert(0, self.host)
        
        ttk.Label(conn_row, text="Port:").pack(side="left", padx=(0, 5))
        self.port_entry = ttk.Entry(conn_row, width=10)
        self.port_entry.pack(side="left", padx=(0, 20))
        self.port_entry.insert(0, str(self.port))
        
        self.connect_btn = ttk.Button(conn_row, text="Connect", command=self.toggle_connection)
        self.connect_btn.pack(side="left", padx=(0, 20))
        
        # Report button in connection bar
        ttk.Button(conn_row, text="Report", 
                  command=self.send_report_command).pack(side="left", padx=(0, 10))
        
        ttk.Button(conn_row, text="Open Monitor", command=self.open_monitor_window).pack(side="left", padx=(0, 20))
        
        # Auto-report controls
        auto_report_frame = ttk.Frame(conn_row)
        auto_report_frame.pack(side="left", padx=(0, 20))
        
        self.auto_report_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(auto_report_frame, text="Auto-report", 
                       variable=self.auto_report_var, command=self.toggle_auto_report).pack(side="left")
        
        ttk.Label(auto_report_frame, text="Interval (s):").pack(side="left", padx=(10, 5))
        self.report_interval_var = tk.StringVar(value="1.0")
        self.report_interval_combo = ttk.Combobox(auto_report_frame, textvariable=self.report_interval_var,
                                                 values=["0.1", "0.2", "0.5", "1.0", "2.0", "5.0", "10.0", "30.0", "60.0", "100.0"],
                                                 width=8, state="readonly")
        self.report_interval_combo.pack(side="left")
        self.report_interval_combo.bind("<<ComboboxSelected>>", self.update_report_interval)
        
        self.status_label = ttk.Label(conn_row, text="Status: Disconnected", foreground="red")
        self.status_label.pack(side="left")
        
        # Create notebook for tabs
        self.notebook = ttk.Notebook(main_container)
        self.notebook.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        
        # Create tabs for each channel
        self.channel_tabs = []
        self.channel_frames = []
        
        for channel in [0, 1]:
            # Create tab for channel
            tab = ttk.Frame(self.notebook)
            self.notebook.add(tab, text=f"Channel {channel}")
            self.channel_tabs.append(tab)
            self.channel_frames.append(tab)
            
            # Build channel tab
            self.build_channel_tab(channel, tab)
        
        # Create Autotune tab
        autotune_tab = ttk.Frame(self.notebook)
        self.notebook.add(autotune_tab, text="PID Autotune")
        self.build_autotune_tab(autotune_tab)
    
    def build_channel_tab(self, channel, parent):
        # Main container for channel tab
        main_frame = ttk.Frame(parent)
        main_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Left panel for controls
        left_panel = ttk.Frame(main_frame, width=450)
        left_panel.pack(side="left", fill="y", padx=(0, 10))
        left_panel.pack_propagate(False)
        
        # Right panel for plots
        right_panel = ttk.Frame(main_frame)
        right_panel.pack(side="right", fill="both", expand=True)
        
        # Channel title
        title_frame = ttk.LabelFrame(left_panel, text=f"Channel {channel} Controls", padding=10)
        title_frame.pack(fill="x", pady=(0, 10))
        
        # PWM Controls section
        pwm_frame = ttk.LabelFrame(left_panel, text="PWM Controls", padding=10)
        pwm_frame.pack(fill="x", pady=(0, 10))
        
        # Refresh PWM button - this button is hidden but can be called programmatically
        if not hasattr(self, 'refresh_pwm_funcs'):
            self.refresh_pwm_funcs = {}
        self.refresh_pwm_funcs[channel] = lambda: self.send_command("pwm")
        
        # PID Mode and Disable buttons row
        pid_mode_row = ttk.Frame(pwm_frame)
        pid_mode_row.pack(fill="x", pady=(0, 10))
        
        ttk.Label(pid_mode_row, text="PID Mode:").pack(side="left", padx=(0, 10))
        
        # Create PID mode buttons with tracking
        enable_pid_btn = ttk.Button(pid_mode_row, text="Enable PID", 
                                        command=lambda c=channel: self.enable_pid_mode(c),
                                        width=12)
        enable_pid_btn.pack(side="left", padx=(0, 10))
        
        disable_pid_btn = ttk.Button(pid_mode_row, text="Disable PID", 
                                         command=lambda c=channel: self.disable_pid_mode(c),
                                         width=12)
        disable_pid_btn.pack(side="left")
        
        # PID Status indicator
        pid_status_frame = ttk.Frame(pwm_frame)
        pid_status_frame.pack(fill="x", pady=(5, 10))
        ttk.Label(pid_status_frame, text="PID Status:").pack(side="left", padx=(0, 10))
        pid_status_label = ttk.Label(pid_status_frame, text="Unknown", foreground="gray")
        pid_status_label.pack(side="left")
        
        # Store PID status label for this channel
        if not hasattr(self, 'pid_status_labels'):
            self.pid_status_labels = {}
        self.pid_status_labels[channel] = pid_status_label
        
        # Store PID buttons for this channel
        if not hasattr(self, 'enable_pid_btns'):
            self.enable_pid_btns = {}
            self.disable_pid_btns = {}
        self.enable_pid_btns[channel] = enable_pid_btn
        self.disable_pid_btns[channel] = disable_pid_btn
        
        # PWM Parameters
        pwm_params = [
            ("max_i_pos", "Max I+ [A]:", "0.5"),
            ("max_i_neg", "Max I- [A]:", "0.5"),
            ("max_v", "Max V [V]:", "4.0"),
            ("i_set", "I set [A]:", "0.5"),
        ]
        
        self.pwm_entries = {}
        if not hasattr(self, 'pwm_value_labels'):
            self.pwm_value_labels = {}
        
        for param, label, default in pwm_params:
            frame = ttk.Frame(pwm_frame)
            frame.pack(fill="x", pady=2)
            
            ttk.Label(frame, text=label, width=15).pack(side="left", padx=(0, 5))
            entry = ttk.Entry(frame, width=10)
            entry.pack(side="left", padx=(0, 5))
            entry.insert(0, default)
            self.pwm_entries[(channel, param)] = entry
            
            btn = ttk.Button(frame, text="Set", width=8,
                           command=lambda c=channel, p=param, e=entry: self.send_pwm_param(c, p, e.get()))
            btn.pack(side="left", padx=(0, 5))
            
            # Add current value label
            val_label = ttk.Label(frame, text="---", foreground="blue", width=12)
            val_label.pack(side="left", padx=(0, 5))
            self.pwm_value_labels[f'pwm_val_{channel}_{param}'] = val_label
        
        # PID Controls section
        pid_frame = ttk.LabelFrame(left_panel, text="PID Controls", padding=10)
        pid_frame.pack(fill="x", pady=(0, 10))
        
        # Store refresh PID function for auto-update
        if not hasattr(self, 'refresh_pid_funcs'):
            self.refresh_pid_funcs = {}
        self.refresh_pid_funcs[channel] = lambda: self.send_command("pid")
        
        # PID Parameters
        pid_params = [
            ("target", "Setpoint:", "25.0"),
            ("kp", "Kp:", "1.0"),
            ("ki", "Ki:", "0.1"),
            ("kd", "Kd:", "0.01"),
            ("output_min", "Out Min:", "-2.0"),
            ("output_max", "Out Max:", "2.0"),
            ("integral_min", "Int Min:", "-10.0"),
            ("integral_max", "Int Max:", "10.0"),
        ]
        
        self.pid_entries = {}
        if not hasattr(self, 'pid_value_labels'):
            self.pid_value_labels = {}
        
        for param, label, default in pid_params:
            frame = ttk.Frame(pid_frame)
            frame.pack(fill="x", pady=2)
            
            ttk.Label(frame, text=label, width=12).pack(side="left", padx=(0, 5))
            entry = ttk.Entry(frame, width=10)
            entry.pack(side="left", padx=(0, 5))
            entry.insert(0, default)
            self.pid_entries[(channel, param)] = entry
            
            btn = ttk.Button(frame, text="Set", width=6,
                           command=lambda c=channel, p=param, e=entry: self.send_pid_param(c, p, e.get()))
            btn.pack(side="left", padx=(0, 5))
            
            # Add current value label
            val_label = ttk.Label(frame, text="---", foreground="blue", width=14)
            val_label.pack(side="left")
            self.pid_value_labels[f'pid_val_{channel}_{param}'] = val_label
        
        # Steinhart-Hart Controls section
        sh_frame = ttk.LabelFrame(left_panel, text="Steinhart-Hart Parameters", padding=10)
        sh_frame.pack(fill="x", pady=(0, 10))
        
        # Store refresh S-H function for auto-update
        if not hasattr(self, 'refresh_sh_funcs'):
            self.refresh_sh_funcs = {}
        self.refresh_sh_funcs[channel] = lambda: self.send_command("s-h")
        
        # SH Parameters (corrected: t0 instead of t)
        sh_params = [
            ("t0", "T0:", "298.15"),
            ("b", "B:", "3800.0"),
            ("r0", "R0:", "10000.0"),
        ]
        
        self.sh_entries = {}
        if not hasattr(self, 'sh_value_labels'):
            self.sh_value_labels = {}
        
        for param, label, default in sh_params:
            frame = ttk.Frame(sh_frame)
            frame.pack(fill="x", pady=2)
            
            ttk.Label(frame, text=label, width=8).pack(side="left", padx=(0, 5))
            entry = ttk.Entry(frame, width=12)
            entry.pack(side="left", padx=(0, 5))
            entry.insert(0, default)
            self.sh_entries[(channel, param)] = entry
            
            btn = ttk.Button(frame, text="Set", width=8,
                           command=lambda c=channel, p=param, e=entry: self.send_sh_param(c, p, e.get()))
            btn.pack(side="left", padx=(0, 5))
            
            # Add current value label
            val_label = ttk.Label(frame, text="---", foreground="blue", width=12)
            val_label.pack(side="left")
            self.sh_value_labels[f'sh_val_{channel}_{param}'] = val_label
        
        # Postfilter controls
        pf_frame = ttk.LabelFrame(left_panel, text="Postfilter", padding=10)
        pf_frame.pack(fill="x")
        
        frame = ttk.Frame(pf_frame)
        frame.pack(fill="x", pady=2)
        
        ttk.Label(frame, text="Rate [Hz]:", width=8).pack(side="left", padx=(0, 5))
        pf_entry = ttk.Entry(frame, width=12)
        pf_entry.pack(side="left", padx=(0, 5))
        pf_entry.insert(0, "1.0")
        self.pf_entries = {}
        self.pf_entries[channel] = pf_entry
        
        btn = ttk.Button(frame, text="Set", width=8,
                       command=lambda c=channel, e=pf_entry: self.send_pf_command(c, e.get()))
        btn.pack(side="left")
        
        # Create plots for this channel
        self.create_channel_plots(channel, right_panel)
        
        # Current values display at bottom of left panel
        values_frame = ttk.LabelFrame(left_panel, text="Current Values", padding=10)
        values_frame.pack(fill="x", pady=(10, 0))
        
        # Store value labels for this channel
        if not hasattr(self, 'value_labels'):
            self.value_labels = {}
        
        # Create 2-column layout for values
        values_row1 = ttk.Frame(values_frame)
        values_row1.pack(fill="x", pady=2)
        
        col1 = ttk.Frame(values_row1)
        col1.pack(side="left", fill="x", expand=True, padx=(0, 5))
        
        col2 = ttk.Frame(values_row1)
        col2.pack(side="left", fill="x", expand=True)
        
        # Column 1: Temperature, TEC Current, PID
        self.value_labels[f'temp_{channel}'] = ttk.Label(col1, text="Temperature: ---", font=("Consolas", 9))
        self.value_labels[f'temp_{channel}'].pack(anchor="w", pady=2)
        
        self.value_labels[f'tec_i_{channel}'] = ttk.Label(col1, text="TEC Current: --- A", font=("Consolas", 9))
        self.value_labels[f'tec_i_{channel}'].pack(anchor="w", pady=2)
        
        self.value_labels[f'pid_{channel}'] = ttk.Label(col1, text="PID: ---", font=("Consolas", 9))
        self.value_labels[f'pid_{channel}'].pack(anchor="w", pady=2)
        
        # Column 2: Time, I_set, Vref
        self.value_labels[f'time_{channel}'] = ttk.Label(col2, text="Time: --- s", font=("Consolas", 9))
        self.value_labels[f'time_{channel}'].pack(anchor="w", pady=2)
        
        self.value_labels[f'i_set_{channel}'] = ttk.Label(col2, text="I_set: ---", font=("Consolas", 9))
        self.value_labels[f'i_set_{channel}'].pack(anchor="w", pady=2)
        
        self.value_labels[f'vref_{channel}'] = ttk.Label(col2, text="Vref: ---", font=("Consolas", 9))
        self.value_labels[f'vref_{channel}'].pack(anchor="w", pady=2)
    
    def build_autotune_tab(self, parent):
        # Main container for autotune tab
        main_frame = ttk.Frame(parent)
        main_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Left panel for channel selection and parameters
        left_panel = ttk.Frame(main_frame, width=400)
        left_panel.pack(side="left", fill="y", padx=(0, 10))
        left_panel.pack_propagate(False)
        
        # Right panel for status and results
        right_panel = ttk.Frame(main_frame)
        right_panel.pack(side="right", fill="both", expand=True)
        
        # Channel selection
        channel_frame = ttk.LabelFrame(left_panel, text="Channel Selection", padding=10)
        channel_frame.pack(fill="x", pady=(0, 10))
        
        ttk.Label(channel_frame, text="Select Channel:").pack(side="left", padx=(0, 10))
        self.autotune_channel_var = tk.StringVar(value="0")
        channel_combo = ttk.Combobox(channel_frame, textvariable=self.autotune_channel_var,
                                    values=["0", "1"], width=5, state="readonly")
        channel_combo.pack(side="left")
        
        # Autotune Parameters
        params_frame = ttk.LabelFrame(left_panel, text="Autotune Parameters", padding=10)
        params_frame.pack(fill="x", pady=(0, 10))
        
        autotune_params = [
            ("target_temp", "Target Temperature:", "20.0"),
            ("output_step", "Output Step (A):", "1.0"),
            ("noiseband", "Noise Band:", "1.5"),
            ("lookback", "Lookback (s):", "3.0"),
        ]
        
        self.autotune_entries = {}
        for param, label, default in autotune_params:
            frame = ttk.Frame(params_frame)
            frame.pack(fill="x", pady=5)
            
            ttk.Label(frame, text=label, width=20).pack(side="left", padx=(0, 10))
            entry = ttk.Entry(frame, width=12)
            entry.pack(side="left")
            entry.insert(0, default)
            self.autotune_entries[param] = entry
        
        # Tuning rule selection
        rule_frame = ttk.LabelFrame(left_panel, text="Tuning Rule", padding=10)
        rule_frame.pack(fill="x", pady=(0, 10))
        
        self.tuning_rule_var = tk.StringVar(value="ziegler-nichols")
        tuning_combo = ttk.Combobox(rule_frame, textvariable=self.tuning_rule_var,
                                   values=["ziegler-nichols", "tyreus-luyben", "ciancone-marlin", 
                                           "pessen-integral", "some-overshoot", "no-overshoot"],
                                   width=20, state="readonly")
        tuning_combo.pack()
        
        # Autotune controls
        control_frame = ttk.LabelFrame(left_panel, text="Controls", padding=10)
        control_frame.pack(fill="x")
        
        # Autotune buttons
        btn_frame = ttk.Frame(control_frame)
        btn_frame.pack(fill="x", pady=10)
        
        self.autotune_start_btn = ttk.Button(btn_frame, text="Start Autotune",
                                            command=self.start_autotune_from_tab,
                                            width=15)
        self.autotune_start_btn.pack(side="left", padx=(0, 10))
        
        self.autotune_stop_btn = ttk.Button(btn_frame, text="Stop Autotune",
                                           command=self.stop_autotune_from_tab,
                                           width=15, state="disabled")
        self.autotune_stop_btn.pack(side="left")
        
        # Autotune status
        self.autotune_status_label = ttk.Label(control_frame, text="Status: Ready")
        self.autotune_status_label.pack(pady=(10, 0))
        
        # Results display in right panel
        results_frame = ttk.LabelFrame(right_panel, text="Autotune Results", padding=10)
        results_frame.pack(fill="both", expand=True)
        
        # Create text widget for results
        self.autotune_results_text = scrolledtext.ScrolledText(
            results_frame,
            wrap=tk.WORD,
            font=("Consolas", 10),
            height=20
        )
        self.autotune_results_text.pack(fill="both", expand=True, pady=(10, 0))
        
        # Add some default text
        self.autotune_results_text.insert(tk.END, "Autotune results will appear here...\n\n")
        self.autotune_results_text.insert(tk.END, "Instructions:\n")
        self.autotune_results_text.insert(tk.END, "1. Select channel and set parameters\n")
        self.autotune_results_text.insert(tk.END, "2. Click 'Start Autotune'\n")
        self.autotune_results_text.insert(tk.END, "3. Wait for the process to complete\n")
        self.autotune_results_text.insert(tk.END, "4. Results will be displayed here\n")
        self.autotune_results_text.config(state="disabled")
        
        # Results controls
        results_btn_frame = ttk.Frame(right_panel)
        results_btn_frame.pack(fill="x", pady=(10, 0))
        
        ttk.Button(results_btn_frame, text="Clear Results",
                  command=self.clear_autotune_results).pack(side="left", padx=5)
        
        ttk.Button(results_btn_frame, text="Apply to PID",
                  command=self.apply_autotune_results).pack(side="left", padx=5)
    
    def create_channel_plots(self, channel, parent):
        # Create figure with 2 subplots for this channel
        if channel == 0:
            self.fig0 = Figure(figsize=(10, 6), dpi=100)
            fig = self.fig0
        else:
            self.fig1 = Figure(figsize=(10, 6), dpi=100)
            fig = self.fig1
        
        # Create subplots
        ax_temp = fig.add_subplot(211)
        ax_teci = fig.add_subplot(212)
        
        # Set titles and labels
        ax_temp.set_title(f'Channel {channel} Temperature')
        ax_temp.set_xlabel('Time (s)')
        ax_temp.set_ylabel('Temperature')
        ax_temp.grid(True, alpha=0.3)
        
        ax_teci.set_title(f'Channel {channel} TEC Current (tec_i)')
        ax_teci.set_xlabel('Time (s)')
        ax_teci.set_ylabel('Current (A)')
        ax_teci.grid(True, alpha=0.3)
        
        # Create lines for plotting
        if channel == 0:
            self.temp_line0, = ax_temp.plot([], [], 'b-', linewidth=2, label='Temperature')
            self.teci_line0, = ax_teci.plot([], [], 'r-', linewidth=2, label='TEC Current')
            self.ax_temp0 = ax_temp
            self.ax_teci0 = ax_teci
        else:
            self.temp_line1, = ax_temp.plot([], [], 'b-', linewidth=2, label='Temperature')
            self.teci_line1, = ax_teci.plot([], [], 'r-', linewidth=2, label='TEC Current')
            self.ax_temp1 = ax_temp
            self.ax_teci1 = ax_teci
        
        # Add legends
        ax_temp.legend()
        ax_teci.legend()
        
        # Adjust layout
        fig.tight_layout()
        
        # Embed figure in tkinter
        canvas = FigureCanvasTkAgg(fig, master=parent)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)
        
        # Add plot controls
        plot_controls = ttk.Frame(parent)
        plot_controls.pack(fill="x", padx=10, pady=(0, 10))
        
        ttk.Button(plot_controls, text="Clear Plot", 
                  command=lambda c=channel: self.clear_channel_plot(c)).pack(side="left", padx=5)
        
        # Plot settings
        settings_frame = ttk.LabelFrame(plot_controls, text="Plot Settings", padding=5)
        settings_frame.pack(side="left", padx=20)
        
        ttk.Label(settings_frame, text="Max Points:").pack(side="left", padx=5)
        max_points_var = tk.StringVar(value="100")
        max_points_combo = ttk.Combobox(settings_frame, textvariable=max_points_var, 
                                       values=["50", "100", "200", "500"], width=8, state="readonly")
        max_points_combo.pack(side="left", padx=5)
        max_points_combo.bind("<<ComboboxSelected>>", 
                            lambda e, c=channel, v=max_points_var: self.change_channel_max_points(c, v.get()))
    
    def update_report_interval(self, event=None):
        """Update the auto-report interval"""
        try:
            interval = float(self.report_interval_var.get())
            self.update_interval = int(interval * 1000)  # Convert to milliseconds
            
            # Restart auto-report if it's running
            if self.auto_report_var.get() and self.connected:
                self.stop_auto_report()
                self.start_auto_report()
                
        except ValueError:
            messagebox.showerror("Invalid Interval", "Please enter a valid number")
    
    # Connection methods
    def toggle_connection(self):
        if not self.connected:
            self.connect()
        else:
            self.disconnect()
    
    def connect(self):
        try:
            self.host = self.host_entry.get()
            self.port = int(self.port_entry.get())
            
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.settimeout(5)
            
            self.socket.connect((self.host, self.port))
            self.connected = True
            
            self.connect_btn.config(text="Disconnect")
            self.status_label.config(text="Status: Connected", foreground="green")
            
            self.listening = True
            self.receive_thread = threading.Thread(target=self.receive_data, daemon=True)
            self.receive_thread.start()
            
            # Don't auto-open output window, just add to monitor if it exists
            if hasattr(self, 'monitor_text') and self.monitor_text:
                self.add_to_monitor(f"Connected to {self.host}:{self.port}", "info")
            
            # Auto-update all parameter values after connection established
            self.auto_update_all_parameters()
            
            if self.auto_report_var.get():
                self.start_auto_report()
            
        except Exception as e:
            messagebox.showerror("Connection Error", f"Failed to connect: {str(e)}")
            if self.socket:
                self.socket.close()
                self.socket = None
    
    def disconnect(self):
        self.listening = False
        self.stop_auto_report()
        
        # Stop any running autotune
        for channel in [0, 1]:
            if self.autotune_running[channel]:
                self.stop_autotune_from_tab()
        
        if self.socket:
            self.socket.close()
            self.socket = None
        
        self.connected = False
        self.connect_btn.config(text="Connect")
        self.status_label.config(text="Status: Disconnected", foreground="red")
        if hasattr(self, 'monitor_text') and self.monitor_text:
            self.add_to_monitor("Disconnected from device", "info")
    
    # Command sending methods
    def send_command(self, command):
        if not self.connected:
            messagebox.showwarning("Not Connected", "Please connect to the device first")
            return
        
        try:
            # Only add to monitor if window exists
            if hasattr(self, 'monitor_text') and self.monitor_text:
                self.add_to_monitor(f"> {command}", "command")
            
            self.socket.sendall((command + "\r\n").encode())
            
        except Exception as e:
            error_msg = f"Error sending command: {str(e)}"
            if hasattr(self, 'monitor_text') and self.monitor_text:
                self.add_to_monitor(error_msg, "error")
            self.disconnect()
    
    def send_report_command(self):
        """Send report command from top bar button"""
        self.send_command("report")
    
    def send_pwm_param(self, channel, param, value):
        if not self.connected:
            return
        try:
            command = f"pwm {channel} {param} {value}"
            self.send_command(command)
            # Auto-refresh PWM values after sending parameter
            self.root.after(200, lambda c=channel: self.refresh_pwm_funcs.get(c, lambda: None)())
        except Exception as e:
            error_msg = f"PWM Error: {str(e)}"
            if hasattr(self, 'monitor_text') and self.monitor_text:
                self.add_to_monitor(error_msg, "error")
    
    def enable_pid_mode(self, channel):
        if not self.connected:
            messagebox.showwarning("Not Connected", "Please connect to the device first")
            return
        
        try:
            command = f"pwm {channel} pid"
            self.send_command(command)
            
            # Update PID status
            self.pid_status[channel] = "enabled"
            self.update_pid_status_display(channel)
            
        except Exception as e:
            error_msg = f"PWM PID Mode Error: {str(e)}"
            if hasattr(self, 'monitor_text') and self.monitor_text:
                self.add_to_monitor(error_msg, "error")
    
    def disable_pid_mode(self, channel):
        """Disable PID by setting i_set to 0.0"""
        if not self.connected:
            messagebox.showwarning("Not Connected", "Please connect to the device first")
            return
        
        try:
            command = f"pwm {channel} i_set 0.0"
            self.send_command(command)
            
            # Update PID status
            self.pid_status[channel] = "disabled"
            self.update_pid_status_display(channel)
            
        except Exception as e:
            error_msg = f"Disable PID Error: {str(e)}"
            if hasattr(self, 'monitor_text') and self.monitor_text:
                self.add_to_monitor(error_msg, "error")
    
    def update_pid_status_display(self, channel):
        """Update the PID status display for a channel"""
        if channel in self.pid_status_labels:
            status = self.pid_status[channel]
            if status == "enabled":
                self.pid_status_labels[channel].config(text="Enabled", foreground="green")
            elif status == "disabled":
                self.pid_status_labels[channel].config(text="Disabled", foreground="red")
            else:
                self.pid_status_labels[channel].config(text="Unknown", foreground="gray")
    
    def send_pid_param(self, channel, param, value):
        if not self.connected:
            return
        try:
            command = f"pid {channel} {param} {value}"
            self.send_command(command)
            # Auto-refresh PID values after sending parameter
            self.root.after(200, lambda c=channel: self.refresh_pid_funcs.get(c, lambda: None)())
        except Exception as e:
            error_msg = f"PID Error: {str(e)}"
            if hasattr(self, 'monitor_text') and self.monitor_text:
                self.add_to_monitor(error_msg, "error")
    
    def send_sh_param(self, channel, param, value):
        """Send Steinhart-Hart parameter (corrected: t0 instead of t)"""
        if not self.connected:
            return
        try:
            command = f"s-h {channel} {param} {value}"
            self.send_command(command)
            # Auto-refresh S-H values after sending parameter
            self.root.after(200, lambda c=channel: self.refresh_sh_funcs.get(c, lambda: None)())
        except Exception as e:
            error_msg = f"SH Error: {str(e)}"
            if hasattr(self, 'monitor_text') and self.monitor_text:
                self.add_to_monitor(error_msg, "error")
    
    def send_pf_command(self, channel, rate):
        if not self.connected:
            return
        try:
            command = f"postfilter {channel} rate {rate}"
            self.send_command(command)
        except Exception as e:
            error_msg = f"Postfilter Error: {str(e)}"
            if hasattr(self, 'monitor_text') and self.monitor_text:
                self.add_to_monitor(error_msg, "error")
    
    # PID Autotune methods from tab
    def start_autotune_from_tab(self):
        if not self.connected:
            messagebox.showwarning("Not Connected", "Please connect to the device first")
            return
        
        try:
            channel = int(self.autotune_channel_var.get())
            
            if self.autotune_running[channel]:
                messagebox.showwarning("Autotune Already Running", f"Autotune is already running on channel {channel}")
                return
            
            # Get autotune parameters
            target_temp = float(self.autotune_entries["target_temp"].get())
            output_step = float(self.autotune_entries["output_step"].get())
            noiseband = float(self.autotune_entries["noiseband"].get())
            lookback = float(self.autotune_entries["lookback"].get())
            sampletime = 1.0  # Default sample time from report data
            
            # Get current output from device (i_set value)
            current_output = 0.0
            if len(self.tec_i_data[channel]) > 0:
                current_output = self.tec_i_data[channel][-1]
            elif hasattr(self, 'value_labels') and f'i_set_{channel}' in self.value_labels:
                # Try to parse from current values display
                label_text = self.value_labels[f'i_set_{channel}'].cget("text")
                if "I_set:" in label_text:
                    try:
                        current_output = float(label_text.split(":")[1].strip().split()[0])
                    except:
                        current_output = 0.0
            
            # Create autotune instance
            self.autotune_tuners[channel] = PIDAutotune(
                setpoint=target_temp,
                out_step=output_step,
                lookback=lookback,
                noiseband=noiseband,
                sampletime=sampletime
            )
            
            # Set initial output based on current operating point
            self.autotune_tuners[channel].set_initial_output(current_output)
            
            # Start autotune
            self.autotune_running[channel] = True
            self.autotune_start_btn.config(state="disabled")
            self.autotune_stop_btn.config(state="normal")
            self.autotune_status_label.config(text="Status: Running", foreground="blue")
            
            # Clear results text
            self.autotune_results_text.config(state="normal")
            self.autotune_results_text.delete(1.0, tk.END)
            self.autotune_results_text.insert(tk.END, f"Starting PID autotune on channel {channel}...\n")
            self.autotune_results_text.insert(tk.END, f"Target temperature: {target_temp}°C\n")
            self.autotune_results_text.insert(tk.END, f"Output step: {output_step} A\n")
            self.autotune_results_text.insert(tk.END, f"Noise band: {noiseband}°C\n")
            self.autotune_results_text.insert(tk.END, f"Lookback: {lookback} s\n")
            self.autotune_results_text.insert(tk.END, f"Initial output: {current_output:.4f} A\n")
            self.autotune_results_text.insert(tk.END, "\nAutotune in progress...\n")
            self.autotune_results_text.see(tk.END)
            self.autotune_results_text.config(state="disabled")
            
            # Send initial command to start autotune
            initial_output = self.autotune_tuners[channel].output()
            self.send_command(f"pwm {channel} i_set {initial_output}")
            
            # Start autotune loop
            self._autotune_loop_from_tab(channel)
            
            if hasattr(self, 'monitor_text') and self.monitor_text:
                self.add_to_monitor(f"Started PID autotune on channel {channel}", "info")
            
        except ValueError as e:
            messagebox.showerror("Invalid Parameter", f"Please check autotune parameters: {str(e)}")
        except Exception as e:
            error_msg = f"Autotune Start Error: {str(e)}"
            if hasattr(self, 'monitor_text') and self.monitor_text:
                self.add_to_monitor(error_msg, "error")
    
    def stop_autotune_from_tab(self):
        channel = int(self.autotune_channel_var.get())
        
        if not self.autotune_running[channel]:
            return
        
        self.autotune_running[channel] = False
        
        if self.autotune_jobs[channel]:
            self.root.after_cancel(self.autotune_jobs[channel])
            self.autotune_jobs[channel] = None
        
        # Set output to zero
        self.send_command(f"pwm {channel} i_set 0.0")
        
        self.autotune_start_btn.config(state="normal")
        self.autotune_stop_btn.config(state="disabled")
        self.autotune_status_label.config(text="Status: Stopped", foreground="orange")
        
        # Update results text
        self.autotune_results_text.config(state="normal")
        self.autotune_results_text.insert(tk.END, "\nAutotune stopped by user.\n")
        self.autotune_results_text.see(tk.END)
        self.autotune_results_text.config(state="disabled")
        
        if hasattr(self, 'monitor_text') and self.monitor_text:
            self.add_to_monitor(f"Stopped PID autotune on channel {channel}", "info")
    
    def _autotune_loop_from_tab(self, channel):
        """Main autotune loop from tab"""
        if not self.autotune_running[channel] or not self.connected:
            self.stop_autotune_from_tab()
            return
        
        try:
            # Get current temperature from latest data
            if len(self.temp_data[channel]) > 0:
                current_temp = self.temp_data[channel][-1]
                current_time = self.time_data[channel][-1] if len(self.time_data[channel]) > 0 else time.time()
                
                tuner = self.autotune_tuners[channel]
                
                # Run autotune algorithm
                done = tuner.run(current_temp, current_time)
                
                # Get new output value
                tuner_output = tuner.output()
                
                # Send output to device
                self.send_command(f"pwm {channel} i_set {tuner_output}")
                
                # Log autotune progress periodically
                if hasattr(self, 'autotune_results_text') and self.autotune_results_text:
                    # Update results with current status every 20 iterations
                    if self.line_counter % 20 == 0:
                        self.autotune_results_text.config(state="normal")
                        self.autotune_results_text.insert(tk.END, 
                            f"\nTemp: {current_temp:.4f}°C, Output: {tuner_output:.4f}A, "
                            f"State: {tuner.state().name}, Peaks: {tuner._peak_count}\n")
                        self.autotune_results_text.see(tk.END)
                        self.autotune_results_text.config(state="disabled")
                
                if done:
                    if tuner.state() == PIDAutotuneState.SUCCEEDED:
                        # Autotune succeeded, get PID parameters
                        tuning_rule = self.tuning_rule_var.get()
                        pid_params = tuner.get_pid_parameters(tuning_rule)
                        
                        # Display results
                        self.autotune_results_text.config(state="normal")
                        self.autotune_results_text.insert(tk.END, "\n" + "="*50 + "\n")
                        self.autotune_results_text.insert(tk.END, "AUTOTUNE COMPLETED SUCCESSFULLY!\n")
                        self.autotune_results_text.insert(tk.END, "="*50 + "\n\n")
                        self.autotune_results_text.insert(tk.END, f"Ultimate Gain (Ku): {tuner._Ku:.4f}\n")
                        self.autotune_results_text.insert(tk.END, f"Ultimate Period (Pu): {tuner._Pu:.4f} s\n")
                        self.autotune_results_text.insert(tk.END, f"Tuning Rule: {tuning_rule}\n\n")
                        self.autotune_results_text.insert(tk.END, "Calculated PID Parameters:\n")
                        self.autotune_results_text.insert(tk.END, f"  Kp: {pid_params.Kp:.4f}\n")
                        self.autotune_results_text.insert(tk.END, f"  Ki: {pid_params.Ki:.4f}\n")
                        self.autotune_results_text.insert(tk.END, f"  Kd: {pid_params.Kd:.4f}\n")
                        self.autotune_results_text.see(tk.END)
                        self.autotune_results_text.config(state="disabled")
                        
                        # Store results for later application
                        self.last_autotune_results = {
                            'channel': channel,
                            'Ku': tuner._Ku,
                            'Pu': tuner._Pu,
                            'Kp': pid_params.Kp,
                            'Ki': pid_params.Ki,
                            'Kd': pid_params.Kd,
                            'tuning_rule': tuning_rule
                        }
                        
                        self.autotune_status_label.config(text="Status: Success", foreground="green")
                        
                    else:
                        # Autotune failed
                        self.autotune_results_text.config(state="normal")
                        self.autotune_results_text.insert(tk.END, f"\nAutotune FAILED - State: {tuner.state().name}\n")
                        self.autotune_results_text.see(tk.END)
                        self.autotune_results_text.config(state="disabled")
                        
                        self.autotune_status_label.config(text="Status: Failed", foreground="red")
                    
                    # Stop autotune
                    self.stop_autotune_from_tab()
                    return
        
        except Exception as e:
            error_msg = f"Autotune Error: {str(e)}"
            self.autotune_results_text.config(state="normal")
            self.autotune_results_text.insert(tk.END, f"\nERROR: {error_msg}\n")
            self.autotune_results_text.see(tk.END)
            self.autotune_results_text.config(state="disabled")
            
            if hasattr(self, 'monitor_text') and self.monitor_text:
                self.add_to_monitor(error_msg, "error")
            self.stop_autotune_from_tab()
            return
        
        # Schedule next iteration (500ms interval for better stability)
        self.autotune_jobs[channel] = self.root.after(500, lambda: self._autotune_loop_from_tab(channel))
    
    def clear_autotune_results(self):
        """Clear the autotune results text"""
        self.autotune_results_text.config(state="normal")
        self.autotune_results_text.delete(1.0, tk.END)
        self.autotune_results_text.insert(tk.END, "Results cleared.\n\n")
        self.autotune_results_text.insert(tk.END, "Autotune results will appear here...\n")
        self.autotune_results_text.see(tk.END)
        self.autotune_results_text.config(state="disabled")
    
    def apply_autotune_results(self):
        """Apply the last autotune results to PID parameters"""
        if not hasattr(self, 'last_autotune_results'):
            messagebox.showwarning("No Results", "No autotune results to apply")
            return
        
        channel = self.last_autotune_results['channel']
        Kp = self.last_autotune_results['Kp']
        Ki = self.last_autotune_results['Ki']
        Kd = self.last_autotune_results['Kd']
        
        # Update PID parameter fields in the channel tab
        if (channel, "kp") in self.pid_entries:
            self.pid_entries[(channel, "kp")].delete(0, tk.END)
            self.pid_entries[(channel, "kp")].insert(0, f"{Kp:.4f}")
        
        if (channel, "ki") in self.pid_entries:
            self.pid_entries[(channel, "ki")].delete(0, tk.END)
            self.pid_entries[(channel, "ki")].insert(0, f"{Ki:.4f}")
        
        if (channel, "kd") in self.pid_entries:
            self.pid_entries[(channel, "kd")].delete(0, tk.END)
            self.pid_entries[(channel, "kd")].insert(0, f"{Kd:.4f}")
        
        # Send PID parameters to device
        self.send_command(f"pid {channel} kp {Kp:.4f}")
        self.send_command(f"pid {channel} ki {Ki:.4f}")
        self.send_command(f"pid {channel} kd {Kd:.4f}")
        
        # Update results text
        self.autotune_results_text.config(state="normal")
        self.autotune_results_text.insert(tk.END, f"\nApplied PID parameters to channel {channel}:\n")
        self.autotune_results_text.insert(tk.END, f"  Kp: {Kp:.4f}\n")
        self.autotune_results_text.insert(tk.END, f"  Ki: {Ki:.4f}\n")
        self.autotune_results_text.insert(tk.END, f"  Kd: {Kd:.4f}\n")
        self.autotune_results_text.see(tk.END)
        self.autotune_results_text.config(state="disabled")
        
        messagebox.showinfo("Parameters Applied", f"PID parameters applied to channel {channel}")
    
    # Auto-update methods
    def auto_update_all_parameters(self):
        """Request all parameter values from device after connection"""
        if not self.connected:
            return
        
        # Request PWM parameters for all channels
        self.send_command("pwm")
        
        # Request PID parameters for all channels
        self.root.after(300, lambda: self.send_command("pid"))
        
        # Request S-H parameters for all channels
        self.root.after(600, lambda: self.send_command("s-h"))
    
    # Data receiving and processing
    def receive_data(self):
        buffer = ""
        while self.listening and self.socket:
            try:
                data = self.socket.recv(1024)
                if not data:
                    break
                
                buffer += data.decode('utf-8', errors='ignore')
                
                while '\n' in buffer:
                    line, buffer = buffer.split('\n', 1)
                    line = line.strip()
                    if line:
                        self.message_queue.put(line)
                
            except socket.timeout:
                continue
            except Exception as e:
                if self.listening:
                    self.message_queue.put(f"Receive error: {str(e)}")
                break
        
        if self.listening:
            self.message_queue.put("Connection closed by device")
            self.root.after(0, self.disconnect)
    
    def process_queue(self):
        try:
            while not self.message_queue.empty():
                message = self.message_queue.get_nowait()
                
                if message.startswith('[') or 'channel' in message:
                    # Try to parse as report data first
                    if not self.process_report_data(message):
                        # Try to parse as PID parameters
                        if not self.parse_pid_response(message):
                            # Try to parse as PWM parameters
                            if not self.parse_pwm_response(message):
                                # Try to parse as S-H parameters
                                self.parse_sh_response(message)
                
                if hasattr(self, 'monitor_text') and self.monitor_text:
                    self.add_to_monitor(f"< {message}", "response")
        except:
            pass
        
        self.root.after(100, self.process_queue)
    
    def process_report_data(self, json_str):
        try:
            json_str = json_str.strip()
            if not json_str.startswith('['):
                start = json_str.find('[')
                end = json_str.rfind(']') + 1
                if start != -1 and end != 0:
                    json_str = json_str[start:end]
                else:
                    return False
            
            data = json.loads(json_str)
            
            for channel_data in data:
                channel = channel_data.get('channel', 0)
                current_time = channel_data.get('time', 0)
                temperature = channel_data.get('temperature')
                tec_i = channel_data.get('tec_i')
                i_set = channel_data.get('i_set')
                vref = channel_data.get('vref')
                pid_engaged = channel_data.get('pid_engaged', False)
                
                # Update PID status from device response
                if pid_engaged:
                    self.pid_status[channel] = "enabled"
                else:
                    self.pid_status[channel] = "disabled"
                self.update_pid_status_display(channel)
                
                # Store data for plotting
                self.time_data[channel].append(current_time)
                
                # Handle temperature (could be None)
                if temperature is not None:
                    self.temp_data[channel].append(temperature)
                else:
                    # Try to get temperature from sensors if direct temperature is None
                    sens = channel_data.get('sens')
                    if sens is not None:
                        self.temp_data[channel].append(sens)
                    else:
                        self.temp_data[channel].append(0.0)
                
                # Handle TEC current
                if tec_i is not None:
                    self.tec_i_data[channel].append(tec_i)
                else:
                    self.tec_i_data[channel].append(0.0)
                
                # Update current values display with all available data
                self.update_value_labels(channel, channel_data)
            
            # Update plots
            self.update_channel_plots()
            
            return True
        except json.JSONDecodeError as e:
            if hasattr(self, 'monitor_text') and self.monitor_text:
                self.add_to_monitor(f"JSON Parse Error: {e}", "error")
            return False
        except Exception as e:
            if hasattr(self, 'monitor_text') and self.monitor_text:
                self.add_to_monitor(f"Data processing error: {e}", "error")
            return False
    
    def parse_pid_response(self, json_str):
        """Parse PID parameters response and update GUI labels
        Expected format: [{"channel":0,"parameters":{"kp":0e0,"ki":0e0,"kd":0e0,...},...}]
        """
        try:
            json_str = json_str.strip()
            if not json_str.startswith('['):
                return False
            
            data = json.loads(json_str)
            
            # Check if this is a PID response by looking for "parameters" key
            if not isinstance(data, list) or len(data) == 0:
                return False
            
            if 'parameters' not in data[0]:
                return False
            
            # This is a PID response
            for item in data:
                channel = item.get('channel', 0)
                params = item.get('parameters', {})
                target = item.get('target', 0)
                integral = item.get('integral', 0)
                
                # Update PID parameter labels in the UI
                if hasattr(self, 'pid_value_labels'):
                    prefix = f'pid_val_{channel}_'
                    
                    if prefix + 'kp' in self.pid_value_labels:
                        self.pid_value_labels[prefix + 'kp'].config(
                            text=f"{params.get('kp', 0):.6g}")
                    if prefix + 'ki' in self.pid_value_labels:
                        self.pid_value_labels[prefix + 'ki'].config(
                            text=f"{params.get('ki', 0):.6g}")
                    if prefix + 'kd' in self.pid_value_labels:
                        self.pid_value_labels[prefix + 'kd'].config(
                            text=f"{params.get('kd', 0):.6g}")
                    if prefix + 'output_min' in self.pid_value_labels:
                        self.pid_value_labels[prefix + 'output_min'].config(
                            text=f"{params.get('output_min', 0):.6g}")
                    if prefix + 'output_max' in self.pid_value_labels:
                        self.pid_value_labels[prefix + 'output_max'].config(
                            text=f"{params.get('output_max', 0):.6g}")
                    if prefix + 'integral_min' in self.pid_value_labels:
                        self.pid_value_labels[prefix + 'integral_min'].config(
                            text=f"{params.get('integral_min', 0):.6g}")
                    if prefix + 'integral_max' in self.pid_value_labels:
                        self.pid_value_labels[prefix + 'integral_max'].config(
                            text=f"{params.get('integral_max', 0):.6g}")
                    if prefix + 'target' in self.pid_value_labels:
                        self.pid_value_labels[prefix + 'target'].config(
                            text=f"{target:.6g}")
            
            return True
        except (json.JSONDecodeError, KeyError, TypeError):
            return False
    
    def parse_pwm_response(self, json_str):
        """Parse PWM parameters response and update GUI labels
        Expected format: [{"channel":0,"center":"vref","i_set":{"value":...,"max":...},...}]
        """
        try:
            json_str = json_str.strip()
            if not json_str.startswith('['):
                return False
            
            data = json.loads(json_str)
            
            # Check if this is a PWM response by looking for "center" key
            if not isinstance(data, list) or len(data) == 0:
                return False
            
            if 'center' not in data[0]:
                return False
            
            # This is a PWM response
            for item in data:
                channel = item.get('channel', 0)
                
                # Update PWM parameter labels in the UI
                if hasattr(self, 'pwm_value_labels'):
                    prefix = f'pwm_val_{channel}_'
                    
                    i_set = item.get('i_set', {})
                    if prefix + 'i_set' in self.pwm_value_labels:
                        self.pwm_value_labels[prefix + 'i_set'].config(
                            text=f"{i_set.get('value', 0):.6g}")
                    
                    max_v = item.get('max_v', {})
                    if prefix + 'max_v' in self.pwm_value_labels:
                        self.pwm_value_labels[prefix + 'max_v'].config(
                            text=f"{max_v.get('value', 0):.6g}")
                    
                    max_i_pos = item.get('max_i_pos', {})
                    if prefix + 'max_i_pos' in self.pwm_value_labels:
                        self.pwm_value_labels[prefix + 'max_i_pos'].config(
                            text=f"{max_i_pos.get('value', 0):.6g}")
                    
                    max_i_neg = item.get('max_i_neg', {})
                    if prefix + 'max_i_neg' in self.pwm_value_labels:
                        self.pwm_value_labels[prefix + 'max_i_neg'].config(
                            text=f"{max_i_neg.get('value', 0):.6g}")
            
            return True
        except (json.JSONDecodeError, KeyError, TypeError):
            return False
    
    def parse_sh_response(self, json_str):
        """Parse Steinhart-Hart parameters response and update GUI labels
        Expected format: [{"channel":0,"params":{"t0":...,"r0":...,"b":...}},...]
        """
        try:
            json_str = json_str.strip()
            if not json_str.startswith('['):
                return False
            
            data = json.loads(json_str)
            
            # Check if this is a S-H response by looking for "params" key
            if not isinstance(data, list) or len(data) == 0:
                return False
            
            if 'params' not in data[0]:
                return False
            
            # This is a S-H response
            for item in data:
                channel = item.get('channel', 0)
                params = item.get('params', {})
                
                # Update S-H parameter labels in the UI
                if hasattr(self, 'sh_value_labels'):
                    prefix = f'sh_val_{channel}_'
                    
                    if prefix + 't0' in self.sh_value_labels:
                        self.sh_value_labels[prefix + 't0'].config(
                            text=f"{params.get('t0', 0):.6g}")
                    if prefix + 'r0' in self.sh_value_labels:
                        self.sh_value_labels[prefix + 'r0'].config(
                            text=f"{params.get('r0', 0):.6g}")
                    if prefix + 'b' in self.sh_value_labels:
                        self.sh_value_labels[prefix + 'b'].config(
                            text=f"{params.get('b', 0):.6g}")
            
            return True
        except (json.JSONDecodeError, KeyError, TypeError):
            return False
    
    # Plot methods
    def update_value_labels(self, channel, data):
        # Try to get temperature from different possible fields
        temp = data.get('temperature')
        if temp is None:
            temp = data.get('sens')  # Try 'sens' field
        if temp is None:
            temp = '---'
        
        tec_i = data.get('tec_i', '---')
        if tec_i is None:
            tec_i = '---'
        else:
            tec_i = f"{tec_i:.4f} A"
        
        i_set = data.get('i_set', '---')
        if i_set is None:
            i_set = '---'
        else:
            i_set = f"{i_set:.4f} A"
        
        vref = data.get('vref', '---')
        if vref is None:
            vref = '---'
        else:
            vref = f"{vref:.3f} V"
        
        pid_status = "ENGAGED" if data.get('pid_engaged', False) else "DISENGAGED"
        current_time = data.get('time', '---')
        if current_time != '---':
            current_time = f"{current_time:.2f} s"
        
        if f'temp_{channel}' in self.value_labels:
            self.value_labels[f'temp_{channel}'].config(text=f"Temperature: {temp}")
            self.value_labels[f'tec_i_{channel}'].config(text=f"TEC Current: {tec_i}")
            self.value_labels[f'pid_{channel}'].config(text=f"PID: {pid_status}")
            self.value_labels[f'time_{channel}'].config(text=f"Time: {current_time}")
            self.value_labels[f'i_set_{channel}'].config(text=f"I_set: {i_set}")
            self.value_labels[f'vref_{channel}'].config(text=f"Vref: {vref}")
    
    def change_channel_max_points(self, channel, value):
        try:
            new_max = int(value)
            self.max_data_points = new_max
            
            self.time_data[channel] = deque(self.time_data[channel], maxlen=new_max)
            self.temp_data[channel] = deque(self.temp_data[channel], maxlen=new_max)
            self.tec_i_data[channel] = deque(self.tec_i_data[channel], maxlen=new_max)
            
            self.update_channel_plot(channel)
        except ValueError:
            pass
    
    def clear_channel_plot(self, channel):
        self.time_data[channel].clear()
        self.temp_data[channel].clear()
        self.tec_i_data[channel].clear()
        
        self.update_channel_plot(channel)
        
        if f'temp_{channel}' in self.value_labels:
            self.value_labels[f'temp_{channel}'].config(text="Temperature: ---")
            self.value_labels[f'tec_i_{channel}'].config(text="TEC Current: --- A")
            self.value_labels[f'pid_{channel}'].config(text="PID: ---")
            self.value_labels[f'time_{channel}'].config(text="Time: --- s")
            self.value_labels[f'i_set_{channel}'].config(text="I_set: ---")
            self.value_labels[f'vref_{channel}'].config(text="Vref: ---")
    
    def update_channel_plots(self):
        self.update_channel_plot(0)
        self.update_channel_plot(1)
    
    def update_channel_plot(self, channel):
        if channel == 0 and hasattr(self, 'temp_line0'):
            if len(self.time_data[0]) > 0:
                self.temp_line0.set_data(self.time_data[0], self.temp_data[0])
                self.teci_line0.set_data(self.time_data[0], self.tec_i_data[0])
                
                self.ax_temp0.relim()
                self.ax_temp0.autoscale_view()
                self.ax_teci0.relim()
                self.ax_teci0.autoscale_view()
                
                self.fig0.canvas.draw()
        
        elif channel == 1 and hasattr(self, 'temp_line1'):
            if len(self.time_data[1]) > 0:
                self.temp_line1.set_data(self.time_data[1], self.temp_data[1])
                self.teci_line1.set_data(self.time_data[1], self.tec_i_data[1])
                
                self.ax_temp1.relim()
                self.ax_temp1.autoscale_view()
                self.ax_teci1.relim()
                self.ax_teci1.autoscale_view()
                
                self.fig1.canvas.draw()
    
    # Auto-report methods
    def toggle_auto_report(self):
        if self.auto_report_var.get():
            if self.connected:
                self.start_auto_report()
            else:
                messagebox.showwarning("Not Connected", "Please connect to the device first")
                self.auto_report_var.set(False)
        else:
            self.stop_auto_report()
    
    def start_auto_report(self):
        self.stop_auto_report()
        if self.connected:
            self._auto_report_loop()
    
    def _auto_report_loop(self):
        if not self.connected or not self.auto_report_var.get():
            self.stop_auto_report()
            return
        
        self.send_command("report")
        
        if self.connected and self.auto_report_var.get():
            self.auto_report_job = self.root.after(self.update_interval, self._auto_report_loop)
    
    def stop_auto_report(self):
        if self.auto_report_job:
            self.root.after_cancel(self.auto_report_job)
            self.auto_report_job = None
    
    # Monitor window methods
    def open_monitor_window(self):
        if self.monitor_window is not None and tk.Toplevel.winfo_exists(self.monitor_window):
            self.monitor_window.lift()
            return
        
        self.monitor_window = tk.Toplevel(self.root)
        self.monitor_window.title("Device Response Monitor")
        self.monitor_window.geometry("800x500")
        
        toolbar = ttk.Frame(self.monitor_window)
        toolbar.pack(fill="x", padx=5, pady=5)
        
        ttk.Button(toolbar, text="Clear Monitor", command=self.clear_monitor).pack(side="left", padx=5)
        ttk.Button(toolbar, text="Copy to Clipboard", command=self.copy_monitor_to_clipboard).pack(side="left", padx=5)
        ttk.Button(toolbar, text="Save to File...", command=self.save_monitor_to_file).pack(side="left", padx=5)
        
        ttk.Label(toolbar, text="Filter:").pack(side="left", padx=(20, 5))
        self.filter_var = tk.StringVar(value="all")
        ttk.Combobox(toolbar, textvariable=self.filter_var, values=["all", "commands only", "responses only"], 
                    width=15, state="readonly").pack(side="left", padx=5)
        
        ttk.Button(toolbar, text="Apply Filter", command=self.apply_filter).pack(side="left", padx=5)
        
        text_frame = ttk.Frame(self.monitor_window)
        text_frame.pack(fill="both", expand=True, padx=5, pady=5)
        
        self.monitor_text = scrolledtext.ScrolledText(
            text_frame, 
            wrap=tk.WORD,
            font=("Consolas", 10),
            bg="black",
            fg="white"
        )
        self.monitor_text.pack(fill="both", expand=True)
        
        self.monitor_text.tag_config("command", foreground="yellow")
        self.monitor_text.tag_config("response", foreground="cyan")
        self.monitor_text.tag_config("error", foreground="red")
        self.monitor_text.tag_config("info", foreground="green")
        
        # Custom command input section
        command_frame = ttk.LabelFrame(self.monitor_window, text="Send Custom Command", padding=5)
        command_frame.pack(fill="x", padx=5, pady=5)
        
        ttk.Label(command_frame, text="Command:").pack(side="left", padx=(0, 5))
        self.custom_command_entry = ttk.Entry(command_frame, width=50)
        self.custom_command_entry.pack(side="left", padx=(0, 5), fill="x", expand=True)
        self.custom_command_entry.bind("<Return>", lambda e: self.send_custom_command())
        
        ttk.Button(command_frame, text="Send", command=self.send_custom_command, width=10).pack(side="left", padx=5)
        ttk.Button(command_frame, text="Clear", command=lambda: self.custom_command_entry.delete(0, tk.END), width=10).pack(side="left")
        
        self.monitor_status = ttk.Label(self.monitor_window, text="Lines: 0", relief=tk.SUNKEN)
        self.monitor_status.pack(side="bottom", fill="x", padx=5, pady=5)
        
        self.monitor_window.protocol("WM_DELETE_WINDOW", self.close_monitor_window)
    
    def clear_monitor(self):
        if self.monitor_text:
            self.monitor_text.delete(1.0, tk.END)
            self.line_counter = 0
            self.update_monitor_status()
    
    def copy_monitor_to_clipboard(self):
        if self.monitor_text:
            content = self.monitor_text.get(1.0, tk.END)
            self.root.clipboard_clear()
            self.root.clipboard_append(content)
            messagebox.showinfo("Copied", "Monitor content copied to clipboard")
    
    def save_monitor_to_file(self):
        if self.monitor_text:
            file_path = filedialog.asksaveasfilename(
                defaultextension=".txt",
                filetypes=[("Text files", "*.txt"), ("All files", "*.*")]
            )
            if file_path:
                with open(file_path, 'w') as f:
                    content = self.monitor_text.get(1.0, tk.END)
                    f.write(content)
                messagebox.showinfo("Saved", f"Monitor content saved to:\n{file_path}")
    
    def apply_filter(self):
        messagebox.showinfo("Filter", "Filter functionality will be implemented in next version")
    
    def send_custom_command(self):
        """Send a custom command from the monitor window"""
        if not self.connected:
            messagebox.showwarning("Not Connected", "Please connect to the device first")
            return
        
        if not hasattr(self, 'custom_command_entry') or not self.custom_command_entry:
            return
        
        command = self.custom_command_entry.get().strip()
        
        if not command:
            messagebox.showwarning("Empty Command", "Please enter a command to send")
            return
        
        try:
            self.send_command(command)
            self.custom_command_entry.delete(0, tk.END)
            self.custom_command_entry.focus()
        except Exception as e:
            messagebox.showerror("Error", f"Failed to send command: {str(e)}")
    
    def update_monitor_status(self):
        if self.monitor_window and self.monitor_status:
            self.monitor_status.config(text=f"Lines: {self.line_counter}")
    
    def add_to_monitor(self, text, msg_type="response"):
        if self.monitor_text and self.monitor_window and tk.Toplevel.winfo_exists(self.monitor_window):
            timestamp = time.strftime("%H:%M:%S")
            formatted_text = f"[{timestamp}] {text}\n"
            
            self.monitor_text.insert(tk.END, formatted_text, msg_type)
            self.monitor_text.see(tk.END)
            
            self.line_counter += 1
            self.update_monitor_status()
    
    def close_monitor_window(self):
        if self.monitor_window:
            self.monitor_window.destroy()
            self.monitor_window = None
            self.monitor_text = None

if __name__ == "__main__":
    # Set up logging for autotune (set to DEBUG for troubleshooting)
    logging.basicConfig(level=logging.WARNING)
    
    root = tk.Tk()
    app = DeviceController(root)
    root.mainloop()