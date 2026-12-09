M0 / M1 / M2 代码说明 —— 多态 SB 的测地线散射与 Wada 决策边界
版本 0.3.0，2026-10-30（v0.2 与 v0.1 的说明保留在下方）

==================== 多自旋快速检验 ms_quick.py（真实 SB 网络里规律是否还在） ====================

模型：绝热 SB（aSB，Goto, Tatsumura & Dixon, Sci. Adv. 2019）——N 个耦合 Kerr 振子，Hamilton 系统：
  V = Σ [K x^4/4 + (a0 - p(t)) x^2/2] - (c0/2) x·J·x - c0 h·x，p(t) 从 0 线性升到 p1=1.5，再保持 T_hold；
  c0 = xi·a0/(σ_J √N)，xi=0.35；读出 s = sign(x)（无场时按全局翻转归并）。
实例：SK（高斯 J），N = 4, 8, 16 各 3 个，基态枚举。原点失稳点 p_c = a0 - c0 λmax(J) 会打印。
几何：Jacobi 方程 ξ'' = -a0 Hess V ξ，Hess V = diag(3K x^2 + a0 - p) - c0 J；Ricci = 迹/N，Weyl = 无迹部分。
检验：B 塌缩、C 单参数预测（同 jacobi_quick）；L 每个实例拟合 ln eps* = a - λ_eff T_ramp；
      P 成功概率 p_gs 随 T_ramp；T 最后一次变号时的泵浦值与 p_c 比较（决策是否在失稳之前）。
默认 T_ramp = 10, 30, 100, 300, 1000；每点 2000 条；eps 1e-12 … 1e-1；dt = 0.02；共 630 个任务，144 核几分钟。
慢泵浦时 eps* 可能低于双精度极限（~1e-13），这些点标为 below_range，不进入指数拟合。

  python ms_quick.py --Ns 4 --n-inst 1 --T-ramps 30 100 --n 500 --out ms_smoke   # 流程检查
  python ms_quick.py --out ms_quick                                               # 正式
  python ms_quick.py --dt 0.01 --out ms_dt001                                     # 步长复核（可选）

看 ms_quick/ms_report.txt：B、C 是否通过；L 的 R^2；p_gs 随 T_ramp；before_pc。请发回 ms_quick 文件夹全部内容。

==================== M3 快速检验 m3_quick.py（偏置场：慢泵浦能否提高落入最深阱的概率） ====================

模型：M2（K=3, kappa=1, gamma=0.5, mu: -1 → 0.5）加局部场 hx < 0，使 θ=π 的阱最深。初动量在圆盘 |p| < L 内均匀
（C3 对称；hx=0 时三个通道应各 1/3，作为对称性检查）。比较三种预期：
  (1) 绝热：越慢越接近 1；(2) 混沌冲掉偏置：越慢越接近 1/3；(3) 过渡态（统计/几何）：在越过中心阱周围某个鞍点时，
      按各鞍点的通量 w_k = max(0, E - U_s,k) / nu_k 分配。
每条轨迹的决策分两类：crossed（中心阱还在时越过鞍点）和 drained（中心阱消失时仍在其中：无场时是 mu≈0 的分岔；
有场时中心阱更早与一个外阱合并，因为决策窗口里势垒只有 ~0.001–0.01，场的倾斜很快超过它）。
默认 hx = 0, -0.002, -0.005, -0.01, -0.02, -0.05；T_ramp = 10, 30, 100, 300, 1000；每点 4000 条；
dt=4e-3，最慢两个 T_ramp 另做 dt/2。先算鞍点表（mu 网格 301 点），再并行跑轨迹，共约 170 个任务。

  python m3_quick.py --hx 0 -0.01 --T-ramps 30 100 --n 1000 --no-dt-check --out m3_smoke   # 流程检查
  python m3_quick.py --out m3_quick                                                        # 正式

看 m3_quick/m3_report.txt：hx=0 行的 p_ch 应约为 1/3；p_lowest 随 T_ramp 的走向；crossed 组的 p_low 与 p_TST 是否一致；
drained 组的 p_low；各 hx 中心阱存在的 mu 区间。请发回 m3_quick 文件夹全部内容。

==================== 快速几何检验 jacobi_quick.py（先跑这个；多核并行，几分钟） ====================

目的：在跑几小时的 v3 之前，先确认"几何（测地偏离 / 曲率）能解释并预测 SB 决策的敏感度"这件事站不站得住。
沿每条轨迹同时积分 Jacobi 方程 xi'' = -Hess U xi（Hess U 即 pp-wave 曲率 R_uiuj），并把曲率分成
Ricci（迹，泵浦）与 Weyl（无迹，K 重耦合）两部分。默认 8 组：gamma=0.5 × T_ramp 10/30/100/300，
gamma=0.35、0.7 × T_ramp 30/100；每组 2000 条轨迹，eps = 1e-10 … 1e-1 共 10 个。

  每组拆成 12 个独立任务（1 个 Jacobi 积分 + 1 个基准 + 10 个 eps），默认 8 组共 96 个任务，
  用进程池同时跑（--workers，默认 = CPU 数；每个进程单线程 numpy）。144 核机器上墙钟时间约等于
  最慢一组（Tr300）的一次积分，几分钟。这个规模下 GPU 没有帮助（每次只有几千条轨迹，开销在内核启动上），
  GPU 留给之后的 v3 大运行。

  python jacobi_quick.py --n 1000 --configs 0.5:30 0.5:100 --out jq_smoke    # 流程检查，< 1 分钟
  python jacobi_quick.py --out jacobi_quick                                    # 正式快速检验（96 个任务）
  python jacobi_quick.py --n 10000 --configs 0.5:10 0.5:30 0.5:100 0.5:300 0.5:300:0.002 \
      0.35:30 0.35:100 0.7:30 0.7:100 --out jacobi_n1e4                        # 统计量更大，含 Tr300 的 dt 复核

看 jacobi_quick/jacobi_report.txt 的四条：
  A  切向积分器与 wada_sb.integrate 的标签一致率应 ≥ 0.99（代码正确性）
  B  每条轨迹的翻转概率只依赖 Lambda_i + ln eps：各组 x50 的离散度 / ln eps* 的离散度 ≪ 1（例如 < 0.2）
     → 线性化的测地偏离控制了敏感度
  C  只拟合一个参数 ell，用 Lambda 分布预测各组 eps*：|ln 预测 - ln 实测| < 1 为通过
  D  weyl_share（需要 Weyl 才有的不稳定性占比）与出口时的 mu：若决策在 mu < 0 且 weyl_share 高，
     支持"Weyl 决定选哪个，泵浦（Ricci）决定何时与多敏感"
B、C 通过再跑 v3；不通过就先回来讨论。请发回 jacobi_quick 文件夹全部内容（report、csv、json、png）。

==================== v0.3 新增 ====================

本版只在 Claude 环境里做了语法检查（py_compile、pyflakes）和预设参数解析，没有运行任何模拟。

改动（wada_sb.py）
  1. Wada 网格法的细化点复核：每个盒子里第一次带来新颜色的细化点（promotion point）都会保存，
     全部用 dt/2 重新积分，另随机抽 --wada-dop-n（默认 100）个用 DOP853 重算。
     metrics.wada_grid 新字段：W_verified（只认网格本身或经 dt/2 确认的颜色；每个 (盒子, 颜色) 只复核第一个点，
     所以是下界）、promotion_verification.{n_promotion_points, dt_half_confirmed, dop853_confirmed}。
     --no-wada-verify 关闭。
  2. 敏感尺度 eps*：metrics.uncertainty.eps_f0p1 / eps_f0p01 = f(eps) 首次达到 0.1 / 0.01 的 eps（对数插值）。
     status = ok / below_range（最小 eps 处已超过，eps* < feps_min）/ above_range / upper_bound。
  3. --analysis-hole-frac F（m1/m2）：初位置落在每个极小点周围 F × d_k 圆盘内的初值标为 -4、不进统计，
     动力学里的孔仍由 --hole-frac 决定。用于在相同区域上比较不同孔大小。
  4. 局部场打破对称时，metrics.lowest_well 给出最深极小点对应的通道、与次深极小的能量差和落入比例。
  5. verify_dop853 拆出 dop853_labels()，行为不变。energy 漂移仍记录在出口那一步（见文件头说明）。

run_batch.py：新预设与 SUMMARY 新列
  v3_holes   hf = 0.1 … 0.45，统一 --L 2.7、T=1000、--analysis-hole-frac 0.45；另有 hf=0.1/0.45 不加掩膜的对照
  v3_verify  M0 K=3,5；M1 dE=0.01/0.3/1/3（qplane 600²）；M1 origin L=0.5 —— 细化点复核，f(eps) 样本 1e5
  v3_m2      T_ramp = 10,30,50,100,150,200,300（dt=4e-3），加 Tr100 dt=2e-3、Tr300 dt=2e-3 与 1e-3；
             f(eps) 从 1e-12 到 0.1 共 23 点、5 万对 —— 拟合 eps*(T_ramp)
  v3_m3      M2 加局部场 hx = -0.02, -0.05（θ=π 的阱最深），T_ramp = 10,30,100,300，400²，不做 Wada 测试
             —— 看慢泵浦是否提高落入最深阱的比例 p_lowest_well
  v3_gpu0 = v3_holes + v3_verify + v3_m3；v3_gpu1 = v3_m2
  新列：dt, analysis_hole_frac, W_verified, promo_n, promo_dt_half_confirmed, promo_dop853_confirmed,
        feps_pairs, eps_f0p1(_status), eps_f0p01(_status), lowest_well_channel, lowest_well_U_gap, p_lowest_well

运行
  nohup python run_batch.py --preset v3_gpu0 --backend torch --device cuda:0 --out runs_v3 > v3_gpu0.out 2>&1 &
  nohup python run_batch.py --preset v3_gpu1 --backend torch --device cuda:1 --out runs_v3 > v3_gpu1.out 2>&1 &
  耗时：v3_m2 里 dt=1e-3 的 Tr300 最慢（50 万步 × 每次积分调用，估计一到两小时）；v3_gpu1 总计可能 5–8 小时。
  可先 --dry-run 看命令，或用 --only 子串只跑一部分。

不需要新模拟的部分（现在就可以跑，几秒）
  python common_mask.py runs_v2 --pattern "v2_m1_dE0.3_hf*_metrics.json" --mask-frac 0.45
  在共同掩膜（hf=0.45 的孔区 + 共同窗口）上重算 v0.2 孔大小 run 的网格级 W、merging（像素与物理长度）、S_b、alpha，
  输出 runs_v2/common_mask_hf0.45.csv 和 .png。细化后的 W 要等 v3_holes。

请发回
  runs_v3 的 SUMMARY.csv、*_metrics.json、*.png、batch_*.log；以及 runs_v2/common_mask_hf0.45.csv/.png。

==================== v0.2 新增 ====================

改动
  1. Wada 网格法细化上限 --wada-qmax 默认 11（v0.1 为 7，所有 run 都在 q=7 仍有升级，W 被低估）。
     metrics 中 wada_grid.converged = (最后一次升级 < qmax)，W_change_last_two_levels 为最后两级的变化。
  2. 起点就在读出孔内的初值（t_exit = 0）标为 -4（浅粉色），不进入任何统计；--keep-start-in-hole 可恢复旧行为。
     fractions.start_in_hole 给出这类初值的比例。
  3. 新模型 M2：泵浦上升 mu(t) = mu0 → mu1（--T-ramp，--ramp-shape linear/smooth），之后保持 --T-hold（默认 200）。
     读出孔取最终势（mu1）的极小点；--hole-start-time 可让孔在某时刻之后才生效（例如等于 T_ramp）。
     每个 M2 run 还沿泵浦跟踪势形（极小点个数、鞍点/极小能量、原点类型），输出 <tag>_track.png 和 metrics.landscape_track。
     K=3, kappa=1, mu: -1 → 0.5 时：原点先是唯一极小；mu≈-0.56 时三个外阱出现；mu=0 时原点变成退化鞍（monkey saddle）；之后原点为极大。
  4. 新初值族 qplane_p0：位置平面 (x,y)、零初动量（SB 常用的小随机位置初始化）。--L 设定默认方形切片的半宽。
  5. 新脚本 analyze_rings.py：不重新模拟，按切片半径（origin_p 即 |p|）分环统计边界间距、S_b、边界盒比例；
     M1 的 origin_p 还换算成相对能量 dE。可以直接用于 v0.1 已有的 m1e 结果：
       python analyze_rings.py runs_wada/m1e_K3_k1_mu0.5_origin_p_metrics.json

运行（两张卡分别后台运行）
  nohup python run_batch.py --preset v2 --backend torch --device cuda:0 --out runs_v2 > v2_gpu0.out 2>&1 &
  nohup python run_batch.py --preset m2 --backend torch --device cuda:1 --out runs_v2 > m2_gpu1.out 2>&1 &
  都结束后：
  python run_batch.py --summarize-only --out runs_v2
  python analyze_rings.py runs_v2 --pattern "*origin_p*_metrics.json"

  可先 --dry-run 查看命令；子预设 v2_qconv / v2_res / v2_dEscan / v2_holes / v2_origin 可单独跑。
  M2 的 run 在退火期间所有轨迹都不出口，耗时主要由总步数决定（T_ramp=300 时 T=500，dt=4e-3 → 12.5 万步），
  诊断部分（f(eps)、Wada 细化、dt/2）每次都要重新积分全程，单个 run 可能需要十几到几十分钟。

预设内容
  v2_qconv   M0 K=3,4,5（1000²），qmax=11，检验 W 是否收敛到 Rossetto 的 ≈0.99
  v2_res     分辨率检验：M0 K=3,5 的 2000²；M1 dE=0.3 与 dE=3 的 800² 与 1600² 成对
             判据：Wada → 边界间距 p99（像素）不随分辨率增大；非 Wada → 随分辨率近似成比例增大
  v2_dEscan  M1（K=3, kappa=1, mu=0.5）dE = 0.01 … 3 共 10 点（600²），得到 W、边界间距、alpha 随能量的曲线
  v2_holes   读出孔 hole_frac = 0.1 … 0.45（T=1000），检验结论对读出定义的依赖
  v2_origin  M1 原点出发的动量平面，L=3（全貌）与 L=0.5（SB 小初值区放大）
  m2         T_ramp = 10, 30, 100, 300 × {origin_p, qplane_p0}（L=0.3）；另加 smooth 上升与“退火结束后才读出”各一组

请发回
  runs_v2 里的 SUMMARY.csv、所有 *_metrics.json、所有 PNG（含 *_track.png、*_rings.png）、*_rings.csv、batch_*.log。

==================== 以下为 v0.1 的说明 ====================

本代码未在 Claude 的环境里运行过，只做了语法检查（py_compile）。请先跑 smoke 确认流程，再跑正式预设。

一、模型

单个复变量 z = x + i y，单位质量，冻结泵浦：
    H = |p|^2/2 + U(x,y)
    U = gamma*Re(z^K) + kappa*|z|^P/P - mu*|z|^2/2 - (hx*x + hy*y)
每条轨迹都是 Brinkmann pp-wave  ds^2 = dx^2+dy^2 - 2 du dv - H du^2（H = 2U）中零测地线的投影。
  gamma*Re(z^K)：调和项，真空、纯 Weyl 曲率，给出 K 个决策通道
  -mu|z|^2/2：纯 Ricci 曲率，即 SB 泵浦
  kappa|z|^P/P：两者都有，把逃逸通道变成有限处的读出阱

M0：kappa = mu = h = 0，gamma = 1/2，即 Rossetto, de Andrade, Muller, Chaos 36, 063136 (2026) 的 V_n = Re(z^n)/2。
    出口：r >= 5 判为逃逸，通道 = floor(theta / (2pi/K))。
M1：kappa > 0 约束，可加泵浦 mu 和局部场 h。K 个谷变成 K 个阱。
    出口：首次进入某个极小点周围的“读出孔”（圆盘），即 leaky Hamiltonian system。
    孔半径 = hole_frac × 该极小点到最近非极小临界点的距离（默认 0.3）。

标签：0..K-1 = 出口通道；-1 = T 内未出口（灰）；-2 = 初值不合法（白）；-3 = M1 中跑到 R_far（黑，表示势不约束）。

约束条件：P=4（Kerr）时只有 K=3、或 K=4 且 kappa>2 才是约束的。K>=5 需要 --P 6 或更高。代码会在 notes 里警告。

二、初值族（--family）

  pplane    Rossetto 的二维动量平面：y0=0，(px,py) 为网格，x0 取 U(x0,0)=E-|p|^2/2 的外侧根。M0 用 E=1。
  qplane    位置平面 (x,y)，|p| 由能量 E 决定，方向默认切向（--pmode tangential/radial/fixed）。
  origin_p  从 z=z0（默认原点）出发、动量平面扫描，对应 SB 的自然起点；此时能量随像素变化。
  circle1d  Rossetto 的一维族：单位圆上的初位置、零初动量。

M1 能量可以用 --E 绝对值，或 --dE：E = U_saddle + dE × (U_saddle − U_min)，即“比鞍点高多少个势垒”。

三、环境

  Python 3.10+，numpy、scipy、matplotlib；GPU 需要已有的 CUDA 版 torch（float64，已关闭 TF32）。
  所有命令在本文件夹内执行。Windows 下命令相同。

四、运行顺序

  1. 流程检查（几分钟，CPU 即可）：
       python run_batch.py --preset smoke --out runs_smoke
     看 runs_smoke/SUMMARY.csv：dt_half_agree 和 dop853_agree 应接近 1；unresolved 应很小。

  2. 正式运行（两张 GPU 可分开同时跑；同一 --out 也可以，tag 不重复）：
       python run_batch.py --preset m0 --backend torch --device cuda:0 --out runs_wada
       python run_batch.py --preset m1 --backend torch --device cuda:1 --out runs_wada
     只有 CPU 时去掉 --backend/--device。可先 --dry-run 看命令；--only 子串 只跑部分；--skip-existing 续跑。
     需要更高分辨率时再跑 --preset m0_hires。

  3. 全部跑完后重建汇总表：
       python run_batch.py --summarize-only --out runs_wada

  单独运行示例：
       python wada_sb.py --model m0 --K 3 --family pplane --res 1000
       python wada_sb.py --model m1 --K 3 --kappa 1 --mu 0.5 --dE 0.3 --family qplane --res 800 --backend torch --device cuda:0

五、预设内容

  m0：K=3,4,5 的 pplane（1000²）；K=3..6 的 circle1d；K=5 在 (0.7478,0.2854) 处 3 级 ×10 放大（与 Rossetto 图 4 对照）。
  m1a：K=3、mu=0、E=1、pplane，kappa = 1, 0.3, 0.1, 0.03 —— 从 M0 连续过渡（kappa→0 应趋向 M0 的 K=3 结果）。
  m1b：K=3、kappa=1、mu=0.5、qplane，dE = 0.02, 0.1, 0.3, 1, 3 —— 能量窗口扫描（假说 H1）。
  m1c：孔大小 hole_frac = 0.15, 0.45 —— 结论对读出定义是否稳健。
  m1d：对照组 K=2（两个出口，不可能有 Wada）与 K=4（kappa=3）。
  m1e：K=3，从原点出发的动量平面（SB 自然起点）。

六、输出（每个 tag 一组）

  <tag>_metrics.json   全部数值结果（见下）
  <tag>_basin.png / _time.png（一维族为 _basin1d.png）  出口盆地图与 log10 出口时间图
  <tag>_zoom.png / _zoom.npz   放大序列（仅指定 --zoom-center 时）
  <tag>_landscape.png  M1 的势、临界点和读出孔
  <tag>_grid.npz       标签（int8）与出口时间（float32）
  SUMMARY.csv          所有运行的关键数字
  batch_*.log          完整终端输出

  metrics.json 主要字段：
    fractions            各通道比例、unresolved、far
    landscape            M1 临界点：位置、U、Hessian 本征值、ricci_trace（=ΔU）、weyl_norm（无迹部分）、孔
    wada_grid            Daza 2015 网格法：W（抽样的边界盒中看到全部颜色的比例）、95% 区间、逐级细化历史
    merging              边界重合检验：各通道边界之间的像素距离分布；worst_p99_px 小（≈1–3 像素）且不随分辨率增大 → 支持 Wada
    basin_entropy        S_b、S_bb（> ln2 表示分形边界）、边界盒比例随盒尺寸的标度 → alpha
    uncertainty          直接采样 f(eps) 拟合的不确定性指数 alpha（光滑边界 alpha≈1，分形边界 alpha<1）
    survival             出口时间生存曲线 P(t)，指数率（双曲型）与幂律指数（KAM 黏滞）
    verify_dt_half / verify_dop853 / verify_energy   数值检查

七、请发回

  runs_wada 文件夹中的：SUMMARY.csv、所有 *_metrics.json、所有 PNG、batch_*.log。
  *_grid.npz 体积较大，可以先不发；之后需要重新分析盆地时再发。

八、已知限制

  1. 固定步长 Verlet，出口每步检查一次；高速粒子理论上可能一步跨过小孔。dt 减半检查用于发现这个问题。
  2. Wada 网格法只抽样边界盒（默认 1000 个，qmax=7），W 有统计误差；merging 检验受分辨率影响，需比较 1000² 与 2000²。
  3. M1 的出口是人为定义的读出孔，不是无穷远逃逸；结论必须报告对 hole_frac 的依赖（m1c）。
  4. 冻结泵浦。泵浦上升（M2）、局部场扫描（M3）在下一步再做；h 可以用 --hx/--hy 先试。
