README_quantum.txt  (2026-10-30)
新增两个脚本，都放在 wada_M0M1（需要同目录的 wada_sb.py）。论文草稿在 ..\paper\main.tex。

=====================================================================
1. adiabatic_decision.py  —— 只用冻结势能面，不做动力学，几分钟（需要 scipy）
=====================================================================
内容：中心阱的鞍点能量 U_s(mu)、中心阱到鞍点为止的相体积 Omega_s(mu)；
      绝热不变量（Ott 1979）给出“何时能越过势垒”的 mu_cross；
      经典初值（方形 / 圆盘动量，L=0.3）和量子真空（Omega_0 = (2 pi hbar)^2 / 2）各给一组。
      K=3 时检查 Henon-Heiles 标度：E_HH = 9 gamma^2 (U_s-U_c)/|mu|^3 -> 1/6。
命令：
  python adiabatic_decision.py --out adiabatic_K3
  python adiabatic_decision.py --K 4 --P 6 --gamma 0.375 --out adiabatic_K4P6
  python adiabatic_decision.py --K 4 --P 4 --gamma 0.15 --out adiabatic_K4P4     (二阶：应没有 mu<0 的穿越)
  python adiabatic_decision.py --hx -0.01 --out adiabatic_hx-0.01
看什么：report 里 mu_cross 中位数是否落在 jacobi_n1e4 的 mu_exit 慢泵浦极限附近
        （mu_exit = +0.345, -0.159, -0.306, -0.388，Tr 10…300；mu_cross 是下界）；
        HH 检查是否趋于 0.1667；量子 mu_cross 与 HH 闭式 (54 gamma^2 hbar)^(2/5) 的差别。

=====================================================================
2. qsb_wave.py  —— 量子化 SB 单元（同一个 pp-wave 上的 Schroedinger 波），GPU
=====================================================================
方法：分裂算符 FFT；读出孔 = 复吸收势 CAP，被孔 k 吸收的概率 = 量子结果概率 P_k；
      同时跑 TWA（Wigner 采样的经典轨迹，同一模型、同一孔）和包中心的经典轨迹。
网格自动：N ~ 2*Lbox*pmax/(pi*hbar)。hbar=0.01 -> 576；0.005 -> 1152；0.0025 -> 2304。

先做冒烟测试（几分钟）：
  python qsb_wave.py --mode line --hbar 0.02 0.01 --T-ramp 10 30 --n-line 9 --n-twa 500 --device cuda:0 --out qsb_smoke
  检查：qsb_report.txt 里 resolved_q + left_norm 接近 1（否则有概率跑到边界吸收层，加大 --Lbox）；
        png 里量子 P_k 与 TWA 大体一致；快照里波包分成 K 瓣。

主运行（每个 GPU 一个进程，按 hbar 分开）：
  python qsb_wave.py --mode line --hbar 0.02 --T-ramp 10 30 100 --device cuda:0 --out qsb_line_h0.02
  python qsb_wave.py --mode line --hbar 0.01 --T-ramp 10 30 100 --device cuda:1 --out qsb_line_h0.01
  python qsb_wave.py --mode line --hbar 0.005 --T-ramp 10 30 100 --device cuda:2 --out qsb_line_h0.005
  python qsb_wave.py --mode line --hbar 0.0025 --T-ramp 10 30 100 --device cuda:3 --out qsb_line_h0.0025
  python qsb_wave.py --mode vacuum --hbar 0.01 0.005 --T-ramp 10 30 100 300 --hx 0 -0.005 -0.01 -0.02 --device cuda:4 --out qsb_vac
  静态对照（M1 q-plane 切片，Wada 窗口内 / 外）：
  python qsb_wave.py --mode line --family qline --static --dE 0.3 --L 1.0 --hbar 0.01 0.005 --device cuda:5 --out qsb_static_dE0.3
  python qsb_wave.py --mode line --family qline --static --dE 3 --L 1.0 --hbar 0.01 0.005 --device cuda:6 --out qsb_static_dE3
  （qline 的 --L、--phi、--center 请按 v3_m1 qplane 图选一条穿过边界的线。）

收敛检查（选一个配置）：--dt 0.002（默认 0.004 的一半）和 --pmax 4.5（加大 N），P_k 不应变化。
（v0.1 修订：默认 dt 改为 0.004，与经典运行一致；盒子与动量范围按能量上界自动放大，静态 dE=3 不再碰边界吸收层；
  过夜运行请直接用 overnight.py，见 README_overnight.txt。）

论文要用的量（qsb_report.txt）：
  line：f_unc（未决定的波包比例）随 hbar 的斜率 vs 经典 alpha/2；
        f_allK（未决定的波包中 K 个结果都出现的比例）vs W_verified（Tr10 0.28，Tr>=50 ~0.96-0.99）；
        量子 vs TWA 的 L1 差。
  vacuum：p_lowest（量子 / TWA）随 Tr、hbar；决策 mu 中位数 vs adiabatic_decision.py 的量子 mu_cross。

注意：
  - 单个 GPU、hbar=0.0025、Tr=100：每批 8 个波包约 4 万步，FFT 2304^2，估计十几到几十分钟/批（未实测）。
  - 不同 hbar 的结果分在不同 out 目录；拟合 hbar 标度时把各目录 qsb_summary.csv 合并（或一个进程跑多个 hbar）。
  - 量子模型是 SB 可分哈密顿量的 Weyl 量子化（两自由度），不是单模 K 光子 KPO（后者一自由度、可积）。
