README_overnight.txt  (2026-10-30)   过夜运行：补论文 paper\main.tex 里需要计算的 [TBD]

=====================================================================
启动（在 wada_M0M1 文件夹里，一条命令）
=====================================================================
  python overnight.py
    默认使用 torch 能看到的全部 GPU（2×GH200 服务器上就是 cuda:0、cuda:1）；7.5 小时后不再启动新任务
    （已在跑的会跑完）；单个任务超过 9 小时被终止。
    GPU <= 4 张时自动用 breadth 顺序：先跑论文必需且便宜的任务（把 hbar 序列先补齐），再跑昂贵任务（最长的先跑）；
    实际队列写在 overnight\GPU_QUEUE.txt。
  其他用法：
  python overnight.py --skip-smoke           冒烟测试已通过时跳过
  python overnight.py --smoke-only           只跑冒烟测试（约 5-15 分钟），先确认环境
  python overnight.py --gpus 0 1             指定 GPU（会检查这些编号是否存在）
  python overnight.py --hours 8              改时间预算

依赖：numpy、scipy、matplotlib、torch（CUDA）。wada_sb.py、jacobi_quick.py 必须在同一文件夹（已经在）。
如果 8 卡机器不是这台电脑，把整个 wada_M0M1 文件夹复制过去再运行即可（脚本只用相对路径）。

=====================================================================
它做什么
=====================================================================
第 0 步  冒烟测试（极小设置）：adiabatic_decision、decision_geometry、qsb_wave（line / static / vacuum）、qsb_collect。
         哪一类失败，那一类就不排进夜间任务，其余照跑；失败原因在 overnight\logs\smoke_*.log。
第 1 步  GPU 任务共享一个优先队列（哪张卡空了就取下一个），同时 CPU 上跑 adiabatic_decision ×4 和 decision_geometry。
第 2 步  qsb_collect.py 合并所有量子结果 -> overnight\qsb_all。

任务与论文 TBD 的对应：
  GPU  qsb_line_h{0.02,0.01,0.005,0.0025}_Tr{10,30,100}  (+ Tr300 at 0.01, 0.005；0.0025 Tr300 只有剩余时间 >= 4 h 才启动)
       -> Sec. VIII 量子 Wada 信号：f_unc ~ hbar^(alpha/2)（主要看 Tr10、Tr30），f_allK -> W_verified（Tr>=100）
  GPU  qsb_vac_h{0.01,0.005,0.0025}_Tr{10,30,100,300}，每个含 hx = 0, -0.005, -0.01, -0.02
       -> Sec. VIII 量子选择概率 p_lowest、量子决策点 mu_dec（对照 adiabatic 的量子 mu_cross 与 (54 gamma^2 hbar)^(2/5)）
  GPU  qsb_static_dE{0.3,3}_h{0.005,0.01}、qsb_static_dE0.3_hf0.1_h{0.005,0.01}
       -> 静态对照：Wada 窗口内（dE=0.3）vs 窗口外（dE=3）vs 浅读出（hf=0.1）的 f_allK
  GPU  qsb_conv_*  -> dt 减半、加大网格的收敛检查
  CPU  adiabatic_K3 / K4P6 / K4P4 / K3_hx-0.01
       -> Sec. II.E：mu_cross（经典 L=0.3 方形与圆盘系综；量子真空），HH 检查 E_HH -> 1/6
  CPU  decision_geometry (mode both, K3 / K4P6 / K4P4, T_ramp 10 30 100 300 1000, n = 10000)
       -> Sec. IV：独立的决策时刻（最后一次换扇区 t_sector、最后一次离开中心胞 t_cell），以及“到决策为止”的 Jacobi 拉伸
       -> Sec. V / VI：用冻结势能面（绝热能量 + 冻结 Lyapunov）预测 ln eps* 的斜率；解释 K=3 与 K=4 斜率差 2 倍

时间估计（未实测）：
  GH200 的双精度 FFT 很快：最重的常规任务 qsb_line_h0.0025_Tr100 估计约 0.5-1 h；
  2 张 GH200 跑完整个队列估计 3-6 h（不确定度约 2 倍）；CPU 部分（144 核）< 1 h。
  若时间不够，最后被跳过的是 tier 3（hbar=0.0025, Tr300），论文必需的 tier 1 最先完成。
  qsb_wave 每完成 10% 会在日志里打印已用时间，可以据此判断。

=====================================================================
早上看什么
=====================================================================
1. overnight\OVERNIGHT_STATUS.txt：每个任务 ok / FAILED / skipped、用时、日志位置。
2. overnight\qsb_all\qsb_report.txt：
   - resolved_q + left_norm 接近 1（否则概率漏到边界吸收层）；
   - vacuum hx=0 时 P_k 约 1/3（对称性检查）；
   - 收敛：qsb_conv_* 与对应原任务的 f_unc、f_allK、P_k 差别小；
   - hbar 标度斜率 vs alpha/2，f_allK vs W_verified。
3. overnight\adiabatic_K3\adiabatic_report.txt：mu_cross 中位数 vs mu_exit 慢泵浦极限（-0.39）；HH 检查。
4. overnight\decision_geometry\dg_report.txt：
   - RAMP：mu_exit / mu_sector / mu_cell 中位数，Lambda90 在三个时刻的值，sector==label 比例；
   - 斜率：Lambda90 的斜率是否 ~0.035（K3）、~0.016（K4）；
   - FROZEN：预测斜率 vs 实测；Omega 比值检查应在 1 附近（绝热能量数值正确）。
把这几个 txt（和 png）发给我，我来填 TBD。

=====================================================================
今晚不包括（需要先改其他脚本，或不是计算问题）
=====================================================================
  - TST 系统性偏高 0.03 的原因、m3 报告中的 split 列（需改 m3_quick.py）
  - 多自旋附录重跑（需改 ms_quick.py：决策判据、近简并实例）
  - 出版级作图、Fig.1 示意图（用现有数据，白天做）
  - 文献、量子平台与有效 hbar、致谢与数据声明
