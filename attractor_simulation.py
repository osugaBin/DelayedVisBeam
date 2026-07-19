import numpy as np
import matplotlib.pyplot as plt

def simulate_real_attractor(tau=0.01, mu=0.5, T_end=150.0, dt=0.0002, initial_u_func=None):
    # --- 1. 对齐论文参数 ---
    L = np.pi               # 梁长度对齐论文 [cite: 702]
    nx = 40                 # 增加空间分辨率以保证精度
    dx = L / (nx - 1)
    N = nx
    x = np.linspace(0, L, nx)
    
    nt = int(T_end / dt)
    
    g0 = 0.5                # 粘弹性强度 [cite: 703]
    alpha = 1.0             # 衰减速率 [cite: 703]
    kappa = 1.0 - g0/alpha  # 理论松弛模量 = 0.5 [cite: 703]
    
    # 边界参数对齐论文 [cite: 707]
    c0 = 1.0
    c1 = -1.0
    
    # --- 2. 初始化 ---
    u = np.zeros((nt, N))
    if initial_u_func is not None:
        u[0, :] = initial_u_func(x)
        u[1, :] = u[0, :]
    
    delay_steps = int(tau / dt)
    M_xxxx = np.zeros(N)
    u_xxxx_prev = np.zeros(N)
    M_xxx = 0.0
    u_xxx_prev = 0.0
    exp_a = np.exp(-alpha * dt)
    
    u_L = np.zeros(nt)
    ut_L = np.zeros(nt)
    
    # --- 3. 时间步循环 ---
    for n in range(1, nt - 1):
        # 内部节点采用五点中心差分计算四阶导数 [cite: 690]
        u_xxxx_curr = np.zeros(N)
        # 固定端 (x=0) 边界处理
        u_minus1 = u[n, 1] 
        # 自由/支撑端 (x=L) 虚点外推
        u_N_ghost = 2 * u[n, N-1] - u[n, N-2] 
        
        u_padded = np.zeros(N + 2)
        u_padded[0] = u_minus1
        u_padded[1:N+1] = u[n, :]
        u_padded[N+1] = u_N_ghost
        
        for i in range(1, N-1):
            u_xxxx_curr[i] = (u_padded[i+3] - 4*u_padded[i+2] + 6*u_padded[i+1] - 4*u_padded[i] + u_padded[i-1]) / dx**4
            
        # 递归更新记忆项 (M^n) [cite: 696]
        M_xxxx_curr = exp_a * M_xxxx + (g0 * dt / 2.0) * (exp_a * u_xxxx_prev + u_xxxx_curr)
        Ig_xxxx = u_xxxx_curr - M_xxxx_curr
        
        # 延迟反馈项 mu * u_t(t - tau) [cite: 37]
        u_t_delayed = np.zeros(N)
        if n > delay_steps:
            idx = n - delay_steps
            u_t_delayed = (u[idx, :] - u[max(0, idx-1), :]) / dt
            
        # 更新位移 (显式格式)
        for i in range(1, N-1):
            u[n+1, i] = 2 * u[n, i] - u[n-1, i] - dt**2 * (Ig_xxxx[i] + mu * u_t_delayed[i])
            
        # 边界更新逻辑 (基于力平衡和仿射响应) [cite: 56, 61]
        u_xxx_curr = (-u[n, N-1] + 2*u[n, N-2] - u[n, N-3]) / dx**3
        M_xxx_curr = exp_a * M_xxx + (g0 * dt / 2.0) * (exp_a * u_xxx_prev + u_xxx_curr)
        
        A_factor = kappa / dx**3
        # 稳态推导补偿
        B_next = A_factor * (2 * u[n+1, N-2] - u[n+1, N-3]) - M_xxx_curr - c1
        
        u[n+1, N-1] = (u[n, N-1] + dt * B_next) / (1.0 + dt * (A_factor + c0))
        u[n+1, 0] = 0.0 # 固定端位移为0
        
        # 状态传递
        M_xxxx = M_xxxx_curr
        u_xxxx_prev = u_xxxx_curr.copy()
        M_xxx = M_xxx_curr
        u_xxx_prev = u_xxx_curr
        
        u_L[n+1] = u[n+1, -1]
        ut_L[n] = (u[n+1, -1] - u[n-1, -1]) / (2 * dt)
        
        if np.isnan(u_L[n+1]) or abs(u_L[n+1]) > 100:
            print(f"Instability at step {n}")
            break
            
    return u_L[:n], ut_L[:n]

# --- 4. 稳态函数与初始配置 ---
def u_eq_theoretical(x):
    # 根据 L=pi, kappa=0.5, c0=1, c1=-1 推导出的稳态曲线
    L = np.pi
    kappa = 0.5
    c0 = 1.0
    c1 = -1.0
    # 稳态端点位移 u_inf 约等于 0.954
    u_inf = (-2 * c1 * L**3) / (6 * kappa + 2 * c0 * L**3)
    # 返回一个满足边界条件的形状
    return u_inf * (1.5 * (x/L)**2 - 0.5 * (x/L)**3)

def init_1(x): return 2.0 * u_eq_theoretical(x)
def init_2(x): return -1.0 * u_eq_theoretical(x)
def init_3(x): return 0.0 * x

# --- 5. 执行模拟与绘图 ---
scenarios = [
    {"init": init_1, "color": "orange", "label": r"Trajectory 1: $u(x,0) = 2 u_{eq}$"},
    {"init": init_2, "color": "green", "label": r"Trajectory 2: $u(x,0) = -u_{eq}$"},
    {"init": init_3, "color": "purple", "label": r"Trajectory 3: $u(x,0) = 0$"}
]

plt.rcParams['font.family'] = 'serif'
plt.figure(figsize=(8, 6))

for s in scenarios:
    print(f"Simulating {s['label']}...")
    # 增加模拟时长以确保在 L=pi 时能充分收敛
    u_L, ut_L = simulate_real_attractor(tau=0.01, mu=0.5, T_end=150.0, dt=0.0002, initial_u_func=s["init"])
    if len(u_L) > 0:
        plt.plot(u_L, ut_L, color=s["color"], label=s["label"], linewidth=1.2)
        plt.scatter(u_L[0], ut_L[0], color=s["color"], marker='o', s=30)

# 计算理论稳态红星位置
L_final = np.pi
kappa_final = 0.5
u_steady = (-2 * (-1.0) * L_final**3) / (6 * kappa_final + 2 * 1.0 * L_final**3)
plt.scatter(u_steady, 0.0, color='red', marker='*', s=250, label=f"Attractor ({u_steady:.3f}, 0.0)", zorder=5)

plt.xlabel(r"Boundary Displacement $u(L, t)$", fontsize=12)
plt.ylabel(r"Boundary Velocity $u_t(L, t)$", fontsize=12)
plt.title(f"Phase Space Attractor", fontsize=13)
plt.legend(loc='upper right', fontsize=9)
plt.grid(True, linestyle="--", alpha=0.6)
plt.axhline(0, color='black', linewidth=0.8)
plt.tight_layout()

plt.show()