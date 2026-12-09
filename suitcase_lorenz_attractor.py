import tkinter as tk
from tkinter import ttk
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle, Polygon
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
import random, colorsys
from tkinter import ttk, filedialog

class SuitcaseSimulation:
    def __init__(self, root):
        self.root = root
        self.root.title("Suitcase Dynamics: Pull vs Push")
        self.root.geometry("1100x800")

        self.lorenz_state = np.array([1.0, 1.0, 1.0])
        self.lorenz_speed = 2.0      # Lorenz time units per real second
        self.lorenz_amp = 40.0       # max force-angle swing in degrees
        self.force_angle_deg = 0.0   # angle actually applied (for the arrow)        
        self.lorenz_trail = []          # (x, z) points of the current ride
        self.lorenz_lat = 0.7    # sideways deviation strength (0 = none)
        self.lorenz_lon = 0.3    # along-push strength change (0 = none)

        # --- Suitcase Parameters ---
        # Local X = Length (Long axis), Local Y = Width (Short axis)
        self.length = 0.70       
        self.width = 0.45        
        self.mass = 15.0        
        
        # Dynamics State
        self.x = -0.3           
        self.y = 0.0            
        self.theta = 0.0        
        self.vx = 0.0           
        self.vy = 0.0           
        self.omega = 0.0        
        self.dt = 0.02          
        
        self.trail_x = []
        self.trail_y = []

        self.running = False
        self.after_id = None
        self.step_count = 0
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        # --- Physical parameters ---
        self.g = 9.81
        self.inertia = self.mass * (self.length**2 + self.width**2) / 12
        self.trail = 0.03          # caster trail d (m)
        self.I_swivel = 2e-3       # swivel inertia (kg m^2)
        self.b_swivel = 2e-3       # swivel bearing friction
        self.mu = 0.6              # wheel/floor friction coefficient
        self.c_rr = 0.02           # rolling resistance coefficient
        self.c_air = 1.0           # small viscous drag (N s/m)
        self.v_s = 0.05            # tanh smoothing velocity (m/s)
        self.substeps = 20         # physics substeps per frame (keeps it stable)
        self.force_mag = 40.0      # SPEED: handle force in N (top speed is roughly force_mag / c_air)
        self.sim_rate = 3          # SPEED: physics frames computed per redraw (playback speed multiplier)
        self.frame_delay = 1       # ms between redraws (1 = as fast as the computer can draw)
        self.max_steps = 400

        # Wheel mounts (swivel axes) in body frame
        l, w = self.length, self.width
        self.wheel_mounts = np.array([
            [ l/2 - 0.08,  w/2],
            [ l/2 - 0.08, -w/2],
            [-l/2 + 0.08,  w/2],
            [-l/2 + 0.08, -w/2],
        ])
        # Global rolling heading and swivel rate per wheel
        self.wheel_angles = np.zeros(4)
        self.wheel_rates = np.zeros(4)

        # --- Camera / track ---
        self.view_h = 2.2          # visible height in meters (width follows the window shape)
        self.view_cx = -0.3        # camera center on the X axis
        self.view_cy = 0.0   # camera center on the Y axis
        self.drag_x = None
        self.drag_y = None

        self.old_trails = []   # finished trails from previous runs
        self.wheel_trails = [([], []) for _ in range(4)]   # (xs, ys) per wheel, current ride
        self.ride_color = '#1f77b4'
        
        self.setup_ui()

    def lorenz_params(self):
        return 10.0, 28.0, 8.0 / 3.0      # sigma, rho, beta: fixed

    def lorenz_start(self):
        try:
            return np.array([float(self.x0_var.get()),
                             float(self.y0_var.get()),
                             float(self.z0_var.get())])
        except ValueError:
            return np.array([1.0, 1.0, 1.0])

    def lorenz_step(self, h):
        sigma, rho, beta = self.lorenz_params()
        def f(p):
            x, y, z = p
            return np.array([sigma * (y - x), x * (rho - z) - y, x * y - beta * z])
        d = h * self.lorenz_speed
        p = self.lorenz_state
        k1 = f(p)
        k2 = f(p + d / 2 * k1)
        k3 = f(p + d / 2 * k2)
        k4 = f(p + d * k3)
        self.lorenz_state = p + d / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    def wheel_contact_points(self):
        """Global position of each wheel's ground contact point (caster trail offset applied)."""
        c, s = np.cos(self.theta), np.sin(self.theta)
        R = np.array([[c, -s], [s, c]])
        mounts = self.wheel_mounts @ R.T + np.array([self.x, self.y])
        phi = self.wheel_angles
        return mounts - self.trail * np.column_stack((np.cos(phi), np.sin(phi)))

    def new_ride_color(self):
        h = random.random()
        r, g, b = colorsys.hsv_to_rgb(h, 0.85, 0.85)
        return '#%02x%02x%02x' % (int(r * 255), int(g * 255), int(b * 255))

    def get_contact_point_local(self, action):
        c, s = np.cos(self.theta), np.sin(self.theta)
        face_centers = [
            (-self.length / 2, 0),
            ( self.length / 2, 0),
            (0, -self.width / 2),
            (0,  self.width / 2),
        ]
        # Global x of each face center (relative to suitcase center)
        global_xs = [lx * c - ly * s for lx, ly in face_centers]
        idx = int(np.argmin(global_xs)) if action == "Push" else int(np.argmax(global_xs))
        return face_centers[idx]

    def view_width(self):
        """Visible width in meters, chosen so 1 m is the same length on both axes."""
        bbox = self.ax.get_window_extent()
        aspect = bbox.width / max(bbox.height, 1)
        return self.view_h * aspect

    def on_press(self, event):
        if event.button == 1 and event.inaxes == self.ax and event.xdata is not None:
            self.drag_x = event.xdata
            self.drag_y = event.ydata

    def on_release(self, event):
        self.drag_x = None

    def on_drag(self, event):
        if self.drag_x is None or event.xdata is None:
            return
        self.follow_var.set(False)
        self.view_cx += self.drag_x - event.xdata
        self.view_cy += self.drag_y - event.ydata
        self.plot_scene()

    def on_scroll(self, event):
        self.follow_var.set(False)
        if event.key == 'shift':      # Shift + wheel = vertical
            self.view_cy += event.step * self.view_h * 0.1
        else:                         # wheel = horizontal
            self.view_cx -= event.step * self.view_width() * 0.1
        self.plot_scene()

    def setup_ui(self):
        # --- Left Panel ---
        left_panel = ttk.Frame(self.root, padding="20", width=300)
        left_panel.pack(side=tk.LEFT, fill=tk.Y)
        left_panel.pack_propagate(False)

        ttk.Label(left_panel, text="Controls", font=('Arial', 16, 'bold')).pack(pady=(0, 20))

        # 1. Action Selection
        action_frame = ttk.LabelFrame(left_panel, text="1. Action", padding="10")
        action_frame.pack(fill=tk.X, pady=10)
        self.action_var = tk.StringVar(value="Push")
        self.action_combo = ttk.Combobox(action_frame, textvariable=self.action_var, 
                                         values=["Pull", "Push"], state="readonly", font=('Arial', 12))
        self.action_combo.pack(fill=tk.X)
        self.action_combo.bind("<<ComboboxSelected>>", self.on_change)

        # 2. Force Angle (manual entry only)
        angle_frame = ttk.LabelFrame(left_panel, text="2. Force Angle (Degrees)", padding="10")
        angle_frame.pack(fill=tk.X, pady=10)

        self.angle_var = tk.StringVar(value="0")
        self.manual_entry = ttk.Entry(angle_frame, textvariable=self.angle_var, font=('Arial', 12))
        self.manual_entry.pack(fill=tk.X)
        self.manual_entry.bind("<KeyRelease>", self.on_manual_entry)

        # Lorenz start point
        lor_frame = ttk.LabelFrame(left_panel, text="Lorenz Start Point", padding="6")
        lor_frame.pack(fill=tk.X, pady=10)

        self.x0_var = tk.StringVar(value="1")
        self.y0_var = tk.StringVar(value="1")
        self.z0_var = tk.StringVar(value="1")
        for col, (sym, var) in enumerate([("x₀", self.x0_var),
                                          ("y₀", self.y0_var),
                                          ("z₀", self.z0_var)]):
            ttk.Label(lor_frame, text=sym, font=('Arial', 11)).grid(row=0, column=col)
            ttk.Entry(lor_frame, textvariable=var, width=6,
                      justify='center').grid(row=1, column=col, padx=3)
            lor_frame.columnconfigure(col, weight=1)

        self.lorenz_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(lor_frame, text="Lorenz-driven angle",
                        variable=self.lorenz_var).grid(row=2, column=0, columnspan=3,
                                                       sticky='w', pady=(6, 0))

        # 3. Suitcase Initial Orientation
        orient_frame = ttk.LabelFrame(left_panel, text="3. Initial Orientation", padding="10")
        orient_frame.pack(fill=tk.X, pady=10)
        self.orient_var = tk.StringVar(value="Vertical") 
        self.orient_combo = ttk.Combobox(orient_frame, textvariable=self.orient_var, 
                                         values=["Horizontal", "Vertical"], state="readonly", font=('Arial', 12))
        self.orient_combo.pack(fill=tk.X)
        self.orient_combo.bind("<<ComboboxSelected>>", self.on_orient_change)

        # 4. Wheel Initial Angles (one block per wheel)
        wheel_frame = ttk.LabelFrame(left_panel, text="4. Wheel Angles (Degrees)", padding="6")
        wheel_frame.pack(fill=tk.X, pady=10)

        wheel_names = ["Front L", "Front R", "Rear L", "Rear R"]
        angle_values = ["0", "45", "90", "135", "180", "-45", "-90"]
        self.wheel_angle_vars = []
        self.wheel_angle_combos = []

        for i, name in enumerate(wheel_names):
            block = ttk.LabelFrame(wheel_frame, text=f"{i+1}. {name}", padding="4")
            block.grid(row=i // 2, column=i % 2, padx=3, pady=3, sticky="nsew")
            var = tk.StringVar(value="0")
            combo = ttk.Combobox(block, textvariable=var, values=angle_values,
                                 state="normal", width=6, font=('Arial', 11))
            combo.pack(fill=tk.X)
            combo.bind("<<ComboboxSelected>>", self.on_wheel_angle_change)
            combo.bind("<KeyRelease>", self.on_wheel_angle_change)
            self.wheel_angle_vars.append(var)
            self.wheel_angle_combos.append(combo)

        wheel_frame.columnconfigure(0, weight=1)
        wheel_frame.columnconfigure(1, weight=1)

        # 5. Camera
        cam_frame = ttk.LabelFrame(left_panel, text="5. Camera", padding="10")
        cam_frame.pack(fill=tk.X, pady=10)
        self.follow_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(cam_frame, text="Follow suitcase", variable=self.follow_var,
                        command=self.plot_scene).pack(anchor='w')
        ttk.Label(cam_frame, text="Drag or scroll to pan").pack(anchor='w')

        btn_frame = ttk.Frame(left_panel)
        btn_frame.pack(fill=tk.X, pady=(10, 0))

        for col in range(4):
            btn_frame.columnconfigure(col, weight=1, uniform="btn")

        ttk.Button(btn_frame, text="▶\nStart", style="Center.TButton",
                   command=self.start_simulation, width=5
                   ).grid(row=0, column=0, padx=2, sticky="ew", ipady=4)

        self.wheels_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(btn_frame, text="Wheel\ntracks", variable=self.wheels_var,
                        style="Center.Toolbutton", command=self.plot_scene,
                        width=5
                        ).grid(row=0, column=1, padx=2, sticky="ew", ipady=4)

        ttk.Button(btn_frame, text="🗑\nClear", style="Center.TButton",
                   command=self.clear_tracks, width=5
                   ).grid(row=0, column=2, padx=2, sticky="ew", ipady=4)

        ttk.Button(btn_frame, text="💾\nSave", style="Center.TButton",
                   command=self.save_image, width=5
                   ).grid(row=0, column=3, padx=2, sticky="ew", ipady=4)

        # --- Right Panel (Plot) ---
        right_panel = ttk.Frame(self.root)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.fig = Figure(figsize=(8, 8))
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right_panel)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.fig.subplots_adjust(left=0.06, right=0.98, top=0.93, bottom=0.08)

        self.canvas.mpl_connect('button_press_event', self.on_press)
        self.canvas.mpl_connect('motion_notify_event', self.on_drag)
        self.canvas.mpl_connect('button_release_event', self.on_release)
        self.canvas.mpl_connect('scroll_event', self.on_scroll)
        # Recompute the visible width when the window is resized
        self.canvas.get_tk_widget().bind("<Configure>", lambda e: self.plot_scene(), add='+')

        self.reset_simulation()

    def clear_tracks(self):
        """Remove all tracks: suitcase, wheels and Lorenz plot (old and current)."""
        self.old_trails = []
        self.trail_x, self.trail_y = [], []
        self.wheel_trails = [([], []) for _ in range(4)]
        self.lorenz_trail = []
        self.plot_scene()

    def save_image(self):
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG image", "*.png"), ("JPEG image", "*.jpg")],
            title="Save picture of the field")
        if not path:
            return

        # ---- 1. Collect every point that will be drawn ----
        xs, ys = [], []
        def add(a, b):
            if len(a):
                xs.append(np.asarray(a, dtype=float))
                ys.append(np.asarray(b, dtype=float))

        show_wheels = self.wheels_var.get()
        for ox, oy, wt, col, lt in self.old_trails:
            add(ox, oy)
            if show_wheels:
                for wx_, wy_ in wt:
                    add(wx_, wy_)
        add(self.trail_x, self.trail_y)
        if show_wheels:
            for wx_, wy_ in self.wheel_trails:
                add(wx_, wy_)

        # Suitcase body and wheels at their current position
        body = self.get_rotated_rect(self.x, self.y, self.width, self.length, self.theta)
        add(body[:, 0], body[:, 1])
        c, s = np.cos(self.theta), np.sin(self.theta)
        wheel_polys = []
        for i, (wx, wy) in enumerate(self.wheel_mounts):
            phi = self.wheel_angles[i]
            rx = self.x + (wx * c - wy * s) - self.trail * np.cos(phi)
            ry = self.y + (wx * s + wy * c) - self.trail * np.sin(phi)
            wc = self.get_rotated_rect(rx, ry, 0.08, 0.12, phi)
            wheel_polys.append(wc)
            add(wc[:, 0], wc[:, 1])

        xmin, xmax = min(a.min() for a in xs), max(a.max() for a in xs)
        ymin, ymax = min(a.min() for a in ys), max(a.max() for a in ys)

        # ---- 2. Image size: 1 m = same number of pixels on both axes ----
        dpi, pad_px, max_px = 100, 30, 8000        # pad_px = border in pixels
        W, H = max(xmax - xmin, 0.5), max(ymax - ymin, 0.5)
        ppm = min(300.0, (max_px - 2 * pad_px) / max(W, H))   # pixels per meter
        wpx = int(np.ceil(W * ppm + 2 * pad_px))
        hpx = int(np.ceil(H * ppm + 2 * pad_px))
        cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2

        fig = Figure(figsize=(wpx / dpi, hpx / dpi), dpi=dpi)
        ax = fig.add_axes([0, 0, 1, 1])             # axes fill the whole picture
        ax.set_xlim(cx - wpx / ppm / 2, cx + wpx / ppm / 2)
        ax.set_ylim(cy - hpx / ppm / 2, cy + hpx / ppm / 2)
        ax.set_facecolor('#f8f9fa')

        # Grid every 0.5 m, no tick labels (they would need extra margin)
        step = 0.5
        x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
        ax.set_xticks(np.arange(np.floor(x0 / step) * step, x1 + step, step))
        ax.set_yticks(np.arange(np.floor(y0 / step) * step, y1 + step, step))
        ax.tick_params(labelbottom=False, labelleft=False, length=0)
        ax.grid(True, linestyle=':', alpha=0.6)

        # ---- 3. Draw tracks, suitcase, wheels ----
        rides = [(ox, oy, wt, col) for ox, oy, wt, col, lt in self.old_trails]
        rides.append((self.trail_x, self.trail_y, self.wheel_trails, self.ride_color))
        for ox, oy, wt, col in rides:
            if len(ox):
                ax.plot(ox, oy, color=col, linewidth=1.5, linestyle='--', alpha=0.6)
            if show_wheels:
                for wx_, wy_ in wt:
                    if len(wx_):
                        ax.plot(wx_, wy_, color=col, linewidth=1.3, alpha=0.9)

        ax.add_patch(Polygon(body, closed=True, facecolor='#add8e6',
                             edgecolor='black', linewidth=2, zorder=3))
        for wc in wheel_polys:
            ax.add_patch(Polygon(wc, closed=True, facecolor='black',
                                 edgecolor='black', zorder=5))
        ax.text(0.01, 0.01, f"grid = 0.5 m   |   {wpx}x{hpx} px",
                transform=ax.transAxes, fontsize=8, color='gray')

        fig.savefig(path, dpi=dpi)                  # no bbox_inches='tight': keeps the exact size

        # ---- 4. Lorenz plot goes into a second file, if there is any data ----
        lorenz = [lt for *_, lt in self.old_trails if lt]
        cols = [col for ox, oy, wt, col, lt in self.old_trails if lt]
        if self.lorenz_trail:
            lorenz.append(self.lorenz_trail)
            cols.append(self.ride_color)
        if lorenz:
            lf = Figure(figsize=(6, 5), dpi=150)
            la = lf.add_subplot(111)
            for lt, col in zip(lorenz, cols):
                pts = np.array(lt[::5])
                la.plot(pts[:, 0], pts[:, 1], color=col, linewidth=0.7)
            la.set_title("Lorenz attractor (x–z)")
            la.set_xlabel("x"); la.set_ylabel("z")
            la.grid(True, linestyle=':', alpha=0.5)
            lf.tight_layout()
            base, ext = path.rsplit('.', 1) if '.' in path else (path, 'png')
            lf.savefig(f"{base}_lorenz.{ext}")

    # --- Event Handlers ---
    def on_change(self, event=None):
        self.plot_scene()

    def on_orient_change(self, event):
        if self.orient_var.get() == "Vertical":
            self.theta = np.radians(90)
        else:
            self.theta = 0.0
        self.plot_scene()

    def on_manual_entry(self, event=None):
        self.plot_scene()

    def on_close(self):
        self.stop_simulation()
        self.root.destroy()

    def set_wheel_angles(self):
        angles = []
        for var in self.wheel_angle_vars:
            try:
                angles.append(np.radians(float(var.get())))
            except ValueError:
                angles.append(0.0)          # empty / invalid text -> 0°
        self.wheel_angles = np.array(angles)

    def on_wheel_angle_change(self, event=None):
        if self.running:                    # don't disturb a running simulation
            return
        self.set_wheel_angles()
        self.wheel_rates = np.zeros(4)
        self.plot_scene()

    def physics_step(self, F_world, action, h):
        c, s = np.cos(self.theta), np.sin(self.theta)
        R = np.array([[c, -s], [s, c]])

        # Mount points relative to center, in global frame
        r = self.wheel_mounts @ R.T
        v_body = np.array([self.vx, self.vy])
        vA = v_body + self.omega * np.column_stack((-r[:, 1], r[:, 0]))

        phi = self.wheel_angles
        t = np.column_stack((np.cos(phi), np.sin(phi)))
        n = np.column_stack((-np.sin(phi), np.cos(phi)))

        u = np.sum(vA * t, axis=1)                      # rolling speed
        w = np.sum(vA * n, axis=1)                      # lateral speed of axis
        slip = w - self.trail * self.wheel_rates        # lateral slip at contact

        N = self.mass * self.g / 4
        Fn = -self.mu * N * np.tanh(slip / self.v_s)
        Fr = -self.c_rr * N * np.tanh(u / self.v_s)
        Fi = Fn[:, None] * n + Fr[:, None] * t          # force on body at each mount

        # Handle force
        lx, ly = self.get_contact_point_local(action)
        rh = R @ np.array([lx, ly])
        tau_handle = rh[0] * F_world[1] - rh[1] * F_world[0]

        F = F_world + Fi.sum(axis=0) - self.c_air * v_body
        tau = tau_handle + np.sum(r[:, 0] * Fi[:, 1] - r[:, 1] * Fi[:, 0])

        # Swivel dynamics
        swivel_acc = (-self.trail * Fn - self.b_swivel * self.wheel_rates) / self.I_swivel

        # Semi-implicit Euler
        self.vx += F[0] / self.mass * h
        self.vy += F[1] / self.mass * h
        self.omega += tau / self.inertia * h
        self.wheel_rates += swivel_acc * h

        self.x += self.vx * h
        self.y += self.vy * h
        self.theta += self.omega * h
        self.wheel_angles = self.wheel_angles + self.wheel_rates * h

    def simulate_step(self, angle_deg):
        if not self.running:
            return

        base = np.radians(angle_deg)
        e = np.array([np.cos(base), np.sin(base)])
        n = np.array([-e[1], e[0]])
        action = self.action_var.get()
        h = self.dt / self.substeps

        for _ in range(self.sim_rate):
            for _ in range(self.substeps):
                F_dir = e.copy()
                if self.lorenz_var.get():
                    self.lorenz_step(h)
                    lx, ly, lz = self.lorenz_state
                    self.lorenz_trail.append((lx, lz))
                    lat = np.clip(lx / 20.0, -1, 1)
                    lon = np.clip((lz - 24.0) / 25.0, -1, 1)
                    F_dir = e * (1 + self.lorenz_lon * lon) + n * self.lorenz_lat * lat
                self.physics_step(self.force_mag * F_dir, action, h)

            self.trail_x.append(self.x)
            self.trail_y.append(self.y)
            for i, (px, py) in enumerate(self.wheel_contact_points()):
                self.wheel_trails[i][0].append(px)
                self.wheel_trails[i][1].append(py)

        self.force_angle_deg = np.degrees(np.arctan2(F_dir[1], F_dir[0]))
        self.step_count += 1
        self.plot_scene()

        if self.step_count >= self.max_steps:
            self.running = False
            self.after_id = None
        else:
            self.after_id = self.root.after(self.frame_delay, lambda: self.simulate_step(angle_deg))

    def reset_state(self):
        """Reset only the physics state (not the UI controls)."""
        self.lorenz_state = self.lorenz_start()
        self.force_angle_deg = 0.0

        self.x = -0.3
        self.y = 0.0
        self.theta = np.radians(90) if self.orient_var.get() == "Vertical" else 0.0
        self.vx = self.vy = self.omega = 0.0
        self.trail_x = []
        self.trail_y = []
        self.set_wheel_angles()
        self.wheel_rates = np.zeros(4)
        self.view_cx = self.x
        self.view_cy = self.y
        self.wheel_trails = [([], []) for _ in range(4)]
        self.ride_color = self.new_ride_color()

        self.lorenz_trail = []

    def stop_simulation(self):
        self.running = False
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None

    def start_simulation(self):
        self.stop_simulation()
        if self.trail_x:                                   # save the previous run
            self.old_trails.append((self.trail_x, self.trail_y,
                                    self.wheel_trails, self.ride_color,
                                    self.lorenz_trail))
        self.reset_state()
        # self.old_trails = []
        try:
            angle_deg = float(self.angle_var.get())
        except ValueError:
            angle_deg = 0.0
        self.running = True
        self.step_count = 0
        self.simulate_step(angle_deg)

    def reset_simulation(self):
        self.stop_simulation()
        for var in self.wheel_angle_vars:
            var.set("0")
        self.reset_state()
        self.action_var.set("Push")
        self.angle_var.set("0")
        self.x0_var.set("1"); self.y0_var.set("1"); self.z0_var.set("1")
        self.plot_scene()

    def get_rotated_rect(self, cx, cy, w, l, angle):
        # l = length (local X), w = width (local Y)
        c, s = np.cos(angle), np.sin(angle)
        corners = np.array([
            [-l/2, -w/2], 
            [ l/2, -w/2], 
            [ l/2,  w/2], 
            [-l/2,  w/2]
        ])
        rotated = np.dot(corners, np.array([[c, -s], [s, c]]).T) + np.array([cx, cy])
        return rotated

    def plot_scene(self):
        self.ax.clear()

        if self.follow_var.get():
            self.view_cx = self.x
            self.view_cy = self.y

        w = self.view_width()
        xmin, xmax = self.view_cx - w / 2, self.view_cx + w / 2
        ymin, ymax = self.view_cy - self.view_h / 2, self.view_cy + self.view_h / 2

        self.ax.set_facecolor('#f8f9fa')
        step = 0.5
        xt = np.arange(np.floor(xmin / step) * step, xmax + step, step)
        yt = np.arange(np.floor(ymin / step) * step, ymax + step, step)
        self.ax.set_xticks(xt)
        self.ax.set_xticklabels([f"{t:.1f}" for t in xt])
        self.ax.set_yticks(yt)
        self.ax.set_yticklabels([f"{t:.1f}" for t in yt])
        self.ax.set_xlim(xmin, xmax)
        self.ax.set_ylim(ymin, ymax)
        self.ax.grid(True, linestyle=':', alpha=0.6)
        self.ax.set_xlabel("X (m)")
        self.ax.set_ylabel("Y (m)")
        self.ax.set_title(f"Infinite floor (top-down)   |   x = {self.x:.2f} m,  y = {self.y:.2f} m", fontsize=14, pad=10)

        # Finished rides: centre line + 4 wheel lines in the ride's colour
        for ox, oy, wt, col, lt in self.old_trails:
            self.ax.plot(ox, oy, color=col, linewidth=1.5, linestyle='--', alpha=0.5, zorder=2)
            if self.wheels_var.get():
                for wx_, wy_ in wt:
                    self.ax.plot(wx_, wy_, color=col, linewidth=1.2, alpha=0.8, zorder=2)

        # Current ride
        if len(self.trail_x) > 0:
            self.ax.plot(self.trail_x, self.trail_y, color=self.ride_color,
                         linewidth=2, linestyle='--', alpha=0.6, zorder=2)
            if self.wheels_var.get():
                for wx_, wy_ in self.wheel_trails:
                    self.ax.plot(wx_, wy_, color=self.ride_color, linewidth=1.5, zorder=2)

        # --- 1. Suitcase Body ---
        corners = self.get_rotated_rect(self.x, self.y, self.width, self.length, self.theta)
        polygon = Polygon(corners, closed=True, facecolor='#add8e6', edgecolor='black', linewidth=2, zorder=3)
        self.ax.add_patch(polygon)

        self.ax.plot(self.x, self.y, 'ro', markersize=8, zorder=4)

        # --- 2. Wheels ---
        wheel_w = 0.08
        wheel_l = 0.12
        
        for i, (wx, wy) in enumerate(self.wheel_mounts):
            c, s = np.cos(self.theta), np.sin(self.theta)
            phi = self.wheel_angles[i]
            ax_ = self.x + (wx * c - wy * s)
            ay_ = self.x * 0 + self.y + (wx * s + wy * c)
            rx = ax_ - self.trail * np.cos(phi)
            ry = ay_ - self.trail * np.sin(phi)

            wheel_corners = self.get_rotated_rect(rx, ry, wheel_w, wheel_l, phi)
            w_poly = Polygon(wheel_corners, closed=True, facecolor='black', edgecolor='black', zorder=5)
            self.ax.add_patch(w_poly)

        # --- 3. Force Vector ---
        if self.running and self.lorenz_var.get():
            user_angle = self.force_angle_deg
        else:
            try:
                user_angle = float(self.angle_var.get())
            except ValueError:
                user_angle = 0.0

        action = self.action_var.get()
        angle_rad = np.radians(user_angle)

        # Smaller, thinner, red arrow
        force_len = 0.35
        head_len = 0.08
        head_wid = 0.05

        c, s = np.cos(self.theta), np.sin(self.theta)
        local_x, local_y = self.get_contact_point_local(action)

        # Contact point in global coordinates
        contact_x = self.x + (local_x * c - local_y * s)
        contact_y = self.y + (local_x * s + local_y * c)

        dx = force_len * np.cos(angle_rad)
        dy = force_len * np.sin(angle_rad)

        if action == "Push":
            # Arrow TIP touches the contact point
            start_x, start_y = contact_x - dx, contact_y - dy
        else:
            # Arrow TAIL starts at the contact point
            start_x, start_y = contact_x, contact_y

        self.ax.arrow(start_x, start_y, dx, dy,
                      width=0.012, head_width=head_wid, head_length=head_len,
                      fc='red', ec='red', linewidth=0.5, zorder=6,
                      length_includes_head=True)

        # --- 4. Lorenz inset (top-right corner), old rides stay ---
        inset = self.ax.inset_axes([0.72, 0.64, 0.27, 0.34], zorder=10)
        inset.set_facecolor((1, 1, 1, 0.9))
        inset.set_title("Lorenz  (x–z)", fontsize=9, pad=2)
        inset.tick_params(labelsize=7)
        inset.grid(True, linestyle=':', alpha=0.5)

        has_data = False
        for ox, oy, wt, col, lt in self.old_trails:
            if lt:
                pts = np.array(lt[::5])
                inset.plot(pts[:, 0], pts[:, 1], color=col, linewidth=0.7, alpha=0.6)
                has_data = True

        if self.lorenz_trail:
            pts = np.array(self.lorenz_trail[::5] + [self.lorenz_trail[-1]])
            inset.plot(pts[:, 0], pts[:, 1], color=self.ride_color, linewidth=0.9)
            inset.plot(pts[-1, 0], pts[-1, 1], 'o', color='red', markersize=4)
            has_data = True

        if not has_data:
            inset.set_xlim(-25, 25)
            inset.set_ylim(0, 55)

        self.canvas.draw_idle()

if __name__ == "__main__":
    root = tk.Tk()
    app = SuitcaseSimulation(root)
    root.mainloop()
