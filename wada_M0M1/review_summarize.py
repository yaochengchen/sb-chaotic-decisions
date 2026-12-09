"""Build the human-readable validation record and scientific diagnostic plots."""
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps, ImageDraw


def read_csv(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    base=Path(__file__).resolve().parent
    root=base.parent;r=base/"review_validation"
    cross=read_csv(r/"A_complete_cross/jacobi_summary.csv")
    timed=[x for x in read_csv(r/"A_time_holdout/jacobi_summary.csv") if float(x["gamma"])==.5 and float(x["T_ramp"])>100]
    capture=read_csv(r/"B_capture_half/capture.csv")
    adaptive=json.loads((r/"B_adaptive/adaptive.json").read_text())
    channel=json.loads((r/"C_channel/channel.json").read_text())
    figures=r/"figures";figures.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    labels=[];err=[]
    for x in cross:
        if x["fit_role"]=="held_out" and (float(x["gamma"]) != .5 or int(x["K"])==4):
            labels.append(f"K{x['K']} g{float(x['gamma']):g}\nT{float(x['T_ramp']):g}")
            err.append(float(x["ln_pred_minus_meas"]))
    axes[0].bar(np.arange(len(err)),err,color=["#3674a4" if x>0 else "#b86835" for x in err])
    axes[0].axhline(0,color="black",lw=.6)
    axes[0].set_xticks(np.arange(len(err)),labels,fontsize=6)
    axes[0].set_ylabel("predicted minus measured ln(epsilon*)")
    axes[0].set_title("A: held-out configurations")
    t=[float(x["T_ramp"]) for x in capture]
    axes[1].plot(t,[float(x["below_saddle_count"])/2000 for x in capture],"o-",label="E(end ramp) below saddle")
    axes[1].plot(t,[1-float(x["first_final_disagreements"])/2000 for x in capture],"s--",label="first hole = final sector")
    axes[1].set_ylim(.88,1.008);axes[1].set_xlabel("ramp time");axes[1].set_ylabel("sample fraction")
    axes[1].set_title("B: capture and first readout differ");axes[1].legend(fontsize=7)
    h=np.array(channel["args"]["hbar"])
    obs=[x["observed_2d"] for x in channel["rows"] if x["recipe"]=="HH_harmonic"]
    axes[2].loglog(h,obs,"ko",label="observed delay")
    for name,label in [("HH_harmonic","HH: exponent 0.400"),("quartic_barrier_and_frequency","exact saddle: 0.423"),("quartic_phase_volume","full volume: 0.422")]:
        ds=[x["delta_mu"] for x in channel["rows"] if x["recipe"]==name]
        axes[2].loglog(h,ds,".-",label=label)
    axes[2].set_xlabel("effective hbar");axes[2].set_ylabel("quantum minus TWA pump")
    axes[2].set_title("C: full landscape leaves a discrepancy");axes[2].legend(fontsize=7)
    for ax in axes: ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(figures/"validation_summary.png",dpi=180);fig.savefig(figures/"validation_summary.pdf")
    plt.close(fig)

    # Plot an independently confirmed recrossing, rather than a numerically ambiguous one.
    z=np.load(r/"B_adaptive/counterexample_Tr200_i125.npz")
    t=z["t"];s=z["state"];entries=z["hole_entries"]
    model=json.loads((r/"B_capture_half/capture.json").read_text())["landscape"]
    fig,ax=plt.subplots(figsize=(5,5))
    ax.plot(s[0],s[1],lw=.6,alpha=.7,color="#435b77")
    for j,(m,rad) in enumerate(zip(model["minima"],model["hole_radii"])):
        ax.add_patch(plt.Circle((m["x"],m["y"]),rad,fill=False,color=f"C{j}"))
        ax.text(m["x"],m["y"],f"hole {j}",ha="center",fontsize=9)
    for tm,j in entries[:2]:
        q=np.array([np.interp(tm,t,s[0]),np.interp(tm,t,s[1])])
        ax.scatter(*q,c="red",s=25)
        ax.annotate(f"entry {int(j)} at t={tm:.2f}",q,xytext=(10,10),textcoords="offset points",fontsize=8)
    ax.set_aspect("equal");ax.set_xlabel("x");ax.set_ylabel("y")
    ax.set_title("DOP853 counterexample: first hole is not final\nTr=200, sample 125, rtol=1e-12")
    fig.tight_layout();fig.savefig(figures/"capture_counterexample.png",dpi=180);plt.close(fig)

    # Contact sheets are QA artifacts, not a substitute for the source PDF.
    pages=sorted((r/"render").glob("page-*.png"))
    for start in range(0,len(pages),6):
        sheet=Image.new("RGB",(1200,1100),"#d9dde2")
        draw=ImageDraw.Draw(sheet)
        for i,p in enumerate(pages[start:start+6]):
            thumb=ImageOps.contain(Image.open(p).convert("RGB"),(390,520))
            x=(i%3)*400+5;y=(i//3)*550+22
            sheet.paste(thumb,(x,y));draw.text((x,y-18),p.stem,fill="black")
        sheet.save(r/"render"/f"contact_{start//6+1}.png")

    user_record=root/"claude";user_record.mkdir(exist_ok=True)
    # Preserve the user-supplied review state separately from new calculations.
    response=user_record/"external_review_response_2026-10-31.md"
    if not response.exists():
        response.write_text("""# 对 ChatGPT 审稿意见的核对与修改（2026-10-31，草稿 v0.5）

以下记录由用户提供，描述 A/B/C 计算之前的版本；本轮新结果见 external_review_validation_2026-10-31.md。

原 main.tex SHA256：AD65D0407530BABC11301B2790FAF456727BEE9E1C0FA5BE50C4FA32D2761930。用户报告替身编译 24 页无错误。

1. 冻结景观预测用了实测决策点 μ=-0.457；已明确 λ(μ) 来自冻结切向动力学。绝热穿越点截断给出中位 0.013、90 分位 0.026。
2. 熵塌缩对象改为沿线相干波包；对称真空出口熵恒为 ln3。
3. Λ 改为四维相空间切向量 δ=(ξ,ξ̇) 的范数；OTOC 对应其位置投影。
4. 表中 f=0.1 留出标定给出 ln ℓ=0.97；其他耦合误差最大 2.3 倍；ℓ 随耦合变化。
5. 首次入阱与永久俘获尚需区分；能量判据当时未逐轨迹核对。
6. 多自旋结论改为九个小实例未观察到；三出口是 Wada 而非指数敏感性的必要条件。

量子延迟仅主张符号和量级；阶梯结论限定固定波包宽度与 Tr≥20。量子章节是否移至补充材料待编辑判断。

用户要求继续：A 为 fit_ell 添加训练子集、保存 Λ 并完成跨耦合/跨泵浦时间留出；B 关闭吸收，保持 2000 并记录最终景观能量裕量；C 用完整四次景观检验延迟指数是否可由四次项解释。
""",encoding="utf-8")

    lines=["# 审稿后计算验证 A/B/C（2026-10-31，v0.6）", "",
           "量子章节保留主文。本轮补算支持敏感度的近似留出预测和慢泵浦结束后的采样轨迹俘获，但否定首次入孔必然永久俘获，并未解释量子延迟指数的全部差异。", "",
           "## A：完整概率曲线留出", "",
           "n=2000/配置；K=3 扰动取 17 个对数间隔点 1e-9..0.1；K4P6 取 19 点 1e-10..0.1。沿用原 fit_ell 的全曲线对数概率损失。仅训练配置参与优化。",
           "", "- 训练 K=3, γ=0.5, Tr=10/30/100/300：ln ℓ=1.05。",
           "- 留出 γ=0.35/0.7：最大绝对对数误差 0.839，即 2.313 倍。",
           "- 不重新标定预测 K4P6, γ=0.375, Tr=100/300/1000：最大 0.398，即 1.489 倍。",
           "- 训练 K=3, γ=0.5, Tr=10/30/50/100：ln ℓ=0.95；预测 150/200/300 的有符号对数误差分别如下。", "",
           "| Tr | ln ε* 预测减实测 | 乘法误差 |", "|---|---:|---:|"]
    for x in timed:
        d=float(x["ln_pred_minus_meas"])
        lines.append(f"| {float(x['T_ramp']):g} | {d:+.4f} | {math.exp(abs(d)):.3f} |")
    lines += ["", "未直接测 K=3, Tr=1000；K4P6 的 Tr=1000 可测，不受同样的浮点分辨率限制。上述结果是新的 n=2000 计算，不能和旧 n=10000、仅用 f=0.1 的标定混写。", "",
              "代码新增 --fit-configs（支持 gamma:Tr[:dt] 或 K:P:gamma:Tr[:dt]，可用 *）、--load-results、--ln-ell 和 --no-plot。每个配置保存无 pickle 的 jacobi_config_*.npz，包括 Λ、扰动幅度、逐轨迹翻转指标、概率曲线和元数据。旧 CSV 没有个体 Λ，无法无损恢复，因此此次重新计算后保存。", "",
              "数据：wada_M0M1/review_validation/A_complete_cross/ 和 A_time_holdout/。缓存原始数据位于 A_cross_gamma/、A_K4_raw/。", "",
              "## B：无吸收孔的长时间演化", "",
              "K=3, P=4, γ=0.5, κ=1, μ:-1→0.5；同一组 2000 个方形均匀初始动量用于各泵浦时间。孔只用来记录首次进入，不删除轨迹。所有配置保持 2000，分别用 dt=0.004 和 0.002；Tr=200/300 另算 dt=0.001。", "",
              "以下为 dt=0.002。首次入孔与最终阱不符计数对精度敏感，不作为收敛的概率估计。", "",
              "| Tr | E(Tr)<Us 的样本数 | 首次孔≠最终阱 | 保持期间发生过扇区变化 | max(E-Us) |", "|---|---:|---:|---:|---:|"]
    for x in capture:
        lines.append(f"| {float(x['T_ramp']):g} | {x['below_saddle_count']}/2000 | {x['first_final_disagreements']} | {x['post_ramp_sector_switches']} | {float(x['energy_gap_max']):+.6f} |")
    lines += ["", "最终景观 Us=-0.0070875341。Tr≥50 的所有采样轨迹在泵浦结束时已低于 Us；最小能量裕量 0.126619，最大采样保持能量误差 4.864e-6。Tr=200/300 在 dt=0.001 时仍全部满足条件。", "",
              "能量论证：无偏三重对称的最终景观中，三个角扇区边界射线均满足 cos(3θ)=1，其沿射线最低势能就是 Us；原点势能为 0>Us。因此精确哈密顿能量 E<Us 的状态不能穿过这些射线或原点，永远留在原扇区。这里有解析的充分条件和裕量很大的数值验证；没有对整个连续初值集合或浮点误差做区间算术证明。", "",
              "对 dt=0.001 中 14 条首次孔与终态不同的候选，另用 DOP853、rtol=1e-10/1e-12、atol=rtol/100、max_step=0.1 计算整个泵浦段。所有自适应运行成功，三个反例在两种容差下均保留：Tr=200/index=125，Tr=300/index=1112、1722（零基索引）。其余候选在自适应结果中不再是反例，因此有限步长计数不应当宣称精确收敛。", "",
              "结论应写为：慢泵浦的采样状态在泵浦结束后满足永久俘获的能量充分条件；首次入孔仍可能在泵浦期间换阱。Tr=10/30 还有高于鞍点的尾部，长时间保持中会换阱。原 first-passage 吸收读出的敏感度结果依然有明确定义，但不自动等同于最终保守动力学结果。", "",
              "数据：B_capture/、B_capture_half/、B_capture_quarter/、B_adaptive/。", "",
              "## C：完整景观通道估计", "",
              "在相同 ħ=0.001/0.0025/0.005/0.01/0.02 范围，对原有现象学能量预算分别替换势垒、横向频率和中心相体积；没有用观测延迟拟合模型参数。", "",
              "| 模型 | 有效指数 |", "|---|---:|"]
    for name in ["HH_harmonic","quartic_barrier_only","quartic_barrier_and_frequency","quartic_phase_volume","observed_2d"]:
        lines.append(f"| {name} | {channel['fits'][name]['exponent']:.6f} |")
    lines += ["", "全景观相体积版本给出的延迟为 0.01836/0.02707/0.03639/0.04888/0.06489，对应论文观测 0.020/0.031/0.043/0.060/0.084，低估约 8%–23%。仅替换四次势垒甚至使指数降低；加入精确横向频率可将指数升至约 0.423，但仍未达到观测约 0.478。", "",
              "数值误差已单独核对：1024→2048 角向点改变延迟不足 1.2e-12；在 μ=-0.3，极坐标解析径向原函数与独立 801² 笛卡尔连通区域积分的相体积相差 0.0443%。因此剩余差异不是本次求根或积分离散化造成的，通道模型的能量预算、输运和读出时间仍未完整解决。不能加强‘四次项解释了 0.4→0.5’的机制论断。", "",
              "数据与图：C_channel/channel.json、channel.csv、channel_comparison.png；模型明确保留原通道能量预算，完整势能并不意味着量子输运已经被精确解出。", "",
              "## 论文与检查", "",
              "main.tex 已增补 A/B/C 结果，移除首次入孔即最终决定和四次项导致指数变化的无证据归因，量子部分仍留主文。OTOC 进一步明确为位置投影之和与相空间切向范数的关系，不把一个坐标分量等同于完整范数。原 Wada 阶梯宽表改为双栏，修正 REVTeX 期刊选项。", "",
              "test_review_validation.py 检查训练集隔离、缓存逐元素往返、捕获积分的力/能量和自适应参考、精确鞍点频率、HH 闭式极限、独立相体积积分；全部通过。复算依赖见 review_requirements.txt。", "",
              "![验证概览](../wada_M0M1/review_validation/figures/validation_summary.png)", "",
              "![自适应确认的换阱反例](../wada_M0M1/review_validation/figures/capture_counterexample.png)", ""]
    (user_record/"external_review_validation_2026-10-31.md").write_text("\n".join(lines),encoding="utf-8")
    paths=[root/"paper/main.tex",base/"jacobi_quick.py",base/"review_capture.py",base/"review_capture_adaptive.py",base/"review_channel.py",base/"test_review_validation.py"]
    paths+=sorted(r.glob("A*/jacobi_config_*.npz"))
    (r/"SHA256SUMS.txt").write_text("\n".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root).as_posix()}" for p in paths)+"\n",encoding="utf-8")
    print("Wrote validation record, hashes, diagnostic figures, and PDF QA contact sheets.")


if __name__=="__main__":
    main()
