# 夜间验证结果

完成 1278/1278 个任务。缺失对照不计为通过。

## 先读这些限制

- 本报告中的区间仅来自经典 TWA 独立分片或 Jacobi 初值重采样，不包含量子离散化、吸收读出或模型误差；区间是逐项区间，没有多重比较同时覆盖保证。
- 中心区半衰读出是瞬时概率第一次降到初值一半的时刻，允许之后回流；不等于量子首次穿越概率。
- hard TWA 与 soft TWA 是不同检测模型；soft 使用与波方程同一个 W(x)，不是把它当成严格量子测量等价。
- 横向控制保持径向势垒不变，但会改变经典角向输运；必须看 quantum-minus-matched-TWA 的差中差。
- 有限窗口横向能量/净流是描述性诊断，不是严格通道本征态占据或单独的因果证明。

## 波包结果

完成的量子任务：84；其中缺少全部经典分片的任务：0。

| hbar | Tr | eta | readout | labels | delta soft | delta hard |
|---|---:|---:|---|---|---:|---:|
| 0.0025 | 100 | 0 | holes | baseline | 0.03228440775418473 | 0.03346225439649442 |
| 0.0025 | 300 | 0 | holes | baseline | 0.03198798451462359 | 0.0324112420200906 |
| 0.005 | 100 | 0 | holes | baseline | 0.04453965130897264 | 0.0461031294544515 |
| 0.005 | 300 | 0 | holes | baseline | 0.04233846697199517 | 0.042903416238523784 |
| 0.01 | 100 | 0 | holes | baseline | 0.06025141763742936 | 0.062402049849603514 |
| 0.01 | 300 | 0 | holes | baseline | 0.055159239587112774 | 0.055996993324216704 |
| 0.02 | 100 | 0 | holes | baseline | 0.08147817042447747 | 0.08476221525256444 |
| 0.02 | 300 | 0 | holes | baseline | 0.07033747342007757 | 0.07363352342255536 |
| 0.0025 | 300 | 0 | holes | dt_half | 0.031988090719738516 | 0.032411348223258196 |
| 0.0025 | 300 | 0 | holes | dt_quarter | 0.031988117285656203 | 0.03241137478539846 |
| 0.0025 | 300 | 0 | holes | momentum_grid | 0.03198798317010332 | 0.032411240674831365 |
| 0.0025 | 300 | 0 | holes | box | 0.031987984514108225 | 0.03241124202010881 |
| 0.0025 | 300 | 0 | holes | weak_cap | 0.03198113810421521 | 0.03252553387386814 |
| 0.0025 | 300 | 0 | holes | strong_cap | 0.031990882643611385 | 0.0323222260230146 |
| 0.0025 | 300 | 0 | holes | small_hole | 0.03194453858587276 | 0.03226028006726045 |
| 0.0025 | 300 | 0 | holes | large_hole | 0.03204637893654594 | 0.03265935055564839 |
| 0.0025 | 300 | 0 | none | no_hole_cap;no_cap_hbar_series | None | None |
| 0.0025 | 300 | 0 | holes | record_dense | 0.03198798442481143 | 0.032411241905961896 |
| 0.005 | 300 | 0 | holes | dt_half | 0.042338519226517435 | 0.0429034684911207 |
| 0.005 | 300 | 0 | holes | dt_quarter | 0.0423385322976596 | 0.04290348155858403 |
| 0.005 | 300 | 0 | holes | momentum_grid | 0.04233847113393907 | 0.042903420399252434 |
| 0.005 | 300 | 0 | holes | box | 0.04233846697138821 | 0.04290341623854399 |
| 0.005 | 300 | 0 | holes | weak_cap | 0.04233319469852792 | 0.04305962216863557 |
| 0.005 | 300 | 0 | holes | strong_cap | 0.042341857732376864 | 0.042782173934165835 |
| 0.005 | 300 | 0 | holes | small_hole | 0.042263536683673664 | 0.04269457282920597 |
| 0.005 | 300 | 0 | holes | large_hole | 0.04244023537169794 | 0.04323986598820262 |
| 0.005 | 300 | 0 | none | no_hole_cap | None | None |
| 0.005 | 300 | 0 | holes | record_dense | 0.04233846553455811 | 0.04290341472585213 |
| 0.01 | 300 | 0 | holes | dt_half | 0.05515923274461487 | 0.055996986481355204 |
| 0.01 | 300 | 0 | holes | dt_quarter | 0.05515923103636988 | 0.055996984772188396 |
| 0.01 | 300 | 0 | holes | momentum_grid | 0.05515921710880045 | 0.05599697084295974 |
| 0.01 | 300 | 0 | holes | box | 0.05515925288737478 | 0.05599700662471485 |
| 0.01 | 300 | 0 | holes | weak_cap | 0.05514967713625385 | 0.056225201279409553 |
| 0.01 | 300 | 0 | holes | strong_cap | 0.055159129922013106 | 0.055815374440434384 |
| 0.01 | 300 | 0 | holes | small_hole | 0.0543720756375754 | 0.05534116288841873 |
| 0.01 | 300 | 0 | holes | large_hole | 0.05536895273525744 | 0.05651931833754653 |
| 0.01 | 300 | 0 | none | no_hole_cap;no_cap_hbar_series | None | None |
| 0.01 | 300 | 0 | holes | record_dense | 0.055159239160456064 | 0.0559969928205204 |
| 0.0025 | 100 | 0.05 | holes | transverse_control | 0.03445718299768319 | 0.03567653711322283 |
| 0.0025 | 300 | 0.05 | holes | transverse_control | 0.034839658165812804 | 0.03527425154847852 |
| 0.005 | 100 | 0.05 | holes | transverse_control | 0.049118979474740754 | 0.050697965060139794 |
| 0.005 | 300 | 0.05 | holes | transverse_control | 0.047130636299799855 | 0.047718642437507786 |
| 0.01 | 100 | 0.05 | holes | transverse_control | 0.06649148099830371 | 0.06867695312812094 |
| 0.01 | 300 | 0.05 | holes | transverse_control | 0.06290490356298639 | 0.06375491992538806 |
| 0.005 | 300 | 0.05 | none | control_no_cap | None | None |
| 0.005 | 300 | 0.05 | holes | control_dt_half | 0.04713067867742493 | 0.0477186848131772 |
| 0.005 | 300 | 0.05 | holes | control_strong_cap | 0.047136896503144454 | 0.04760025740172247 |
| 0.0025 | 100 | 0.1 | holes | transverse_control | 0.03668896905578323 | 0.03790788145644408 |
| 0.0025 | 300 | 0.1 | holes | transverse_control | 0.03757198095863523 | 0.03799416820557022 |
| 0.005 | 100 | 0.1 | holes | transverse_control | 0.05400735318037719 | 0.05558338371091165 |
| 0.005 | 300 | 0.1 | holes | transverse_control | 0.05232595740464996 | 0.05292289813097495 |
| 0.01 | 100 | 0.1 | holes | transverse_control | 0.07321073073485218 | 0.07536132303884668 |
| 0.01 | 300 | 0.1 | holes | transverse_control | 0.0694188498496714 | 0.07021670356463239 |
| 0.005 | 300 | 0.1 | none | control_no_cap | None | None |
| 0.005 | 300 | 0.1 | holes | control_dt_half | 0.05232598848985048 | 0.05292292921419173 |
| 0.005 | 300 | 0.1 | holes | control_strong_cap | 0.052336075613013344 | 0.05280476468292261 |
| 0.005 | 300 | 0 | holes | joint_refinement | 0.04233852338915678 | 0.0429034726518458 |
| 0.001 | 100 | 0 | holes | hbar_extension | 0.020711231956404008 | 0.02153259849623157 |
| 0.001 | 300 | 0 | holes | hbar_extension | 0.022436371874654415 | 0.02271482145816006 |
| 0.0016 | 100 | 0 | holes | hbar_extension | 0.02615208683641579 | 0.02714797743103592 |
| 0.0016 | 300 | 0 | holes | hbar_extension | 0.026729572610467378 | 0.027077808123608382 |
| 0.004 | 100 | 0 | holes | hbar_extension | 0.04012051491814672 | 0.04154426696923463 |
| 0.004 | 300 | 0 | holes | hbar_extension | 0.03891106806192135 | 0.03944621035575846 |
| 0.0063 | 100 | 0 | holes | hbar_extension | 0.04866945215298302 | 0.05040165301864885 |
| 0.0063 | 300 | 0 | holes | hbar_extension | 0.04600298891312771 | 0.04662911185676488 |
| 0.016 | 100 | 0 | holes | hbar_extension | 0.07411068955722833 | 0.07692657696346128 |
| 0.016 | 300 | 0 | holes | hbar_extension | 0.06716336792256505 | 0.06858442144345256 |
| 0.0016 | 300 | 0 | none | no_cap_hbar_series | None | None |
| 0.004 | 300 | 0 | none | no_cap_hbar_series | None | None |
| 0.0063 | 300 | 0 | none | no_cap_hbar_series | None | None |
| 0.016 | 300 | 0 | none | no_cap_hbar_series | None | None |
| 0.02 | 300 | 0 | none | no_cap_hbar_series | None | None |
| 0.001 | 30 | 0 | holes | ramp_dependence | 0.01586736861366722 | 0.018253322802397554 |
| 0.0016 | 30 | 0 | holes | ramp_dependence | 0.020794450670300613 | 0.02369811788668441 |
| 0.0025 | 30 | 0 | holes | ramp_dependence | 0.02531680283160309 | 0.02874681392277978 |
| 0.005 | 30 | 0 | holes | ramp_dependence | 0.03644055998228524 | 0.040901894250109816 |
| 0.01 | 30 | 0 | holes | ramp_dependence | 0.05569285761116216 | 0.06171122235619886 |
| 0.02 | 30 | 0 | holes | ramp_dependence | 0.08298524190534817 | 0.09148659144265792 |
| 0.0016 | 300 | 0.1 | holes | control_hbar_extension | 0.029858734588447566 | 0.030203996981279624 |
| 0.004 | 300 | 0.1 | holes | control_hbar_extension | 0.04739059970474768 | 0.04791734490633903 |
| 0.0063 | 300 | 0.1 | holes | control_hbar_extension | 0.0577908705810406 | 0.05843203255470719 |
| 0.016 | 300 | 0.1 | holes | control_hbar_extension | 0.08197338497947482 | 0.08335387227270541 |
| 0.02 | 300 | 0.1 | holes | control_hbar_extension | 0.08741849550424519 | 0.09044319547494284 |
| 0.0008 | 100 | 0 | holes | small_hbar | 0.018646022118330663 | 0.01939371397885048 |

## 数值与读出对照

预先设定的诊断容差为 max(0.002, 5% × 基准延迟绝对值)。这是实用诊断门槛，不是普适误差定理。
完成 36 个对照；超出容差：0；尚不可判定：0。

完整值见 convergence.csv 和 classical_dt_refinement.csv。吸收参数变化属于读出敏感性，不应全部叫作积分误差。

## 横向干预

完成匹配差中差 23 组。正号代表增加横向曲率后，量子相对经典参考的延迟增加；必须同时检查采样区间和不同读出/步长的结果。

| eta | hbar | Tr | readout | delta delta | 95% TWA sampling interval |
|---:|---:|---:|---|---:|---|
| 0.05 | 0.0025 | 100 | holes | 0.0021727752434984593 | [0.0019115142040057153, 0.002401984720593503] |
| 0.05 | 0.0025 | 300 | holes | 0.0028516736511892127 | [0.0025966911450238327, 0.00318823045930543] |
| 0.05 | 0.005 | 100 | holes | 0.004579328165768115 | [0.004087926915411358, 0.005117493715802774] |
| 0.05 | 0.005 | 300 | holes | 0.004792169327804685 | [0.00430765373437571, 0.005293307890343046] |
| 0.05 | 0.01 | 100 | holes | 0.006240063360874348 | [0.005512716094590644, 0.006983083002908924] |
| 0.05 | 0.01 | 300 | holes | 0.007745663975873618 | [0.007038315826264438, 0.008407250616329293] |
| 0.05 | 0.005 | 300 | none | 0.004916590577756286 | [0.004397019461465151, 0.00543828385017209] |
| 0.05 | 0.005 | 300 | holes | 0.004792159450907496 | [0.004307643857478521, 0.005293298013445857] |
| 0.05 | 0.005 | 300 | holes | 0.00479503877076759 | [0.004314391212683644, 0.005297300840718539] |
| 0.1 | 0.0025 | 100 | holes | 0.0044045613015984975 | [0.004060654377891712, 0.004689606573503153] |
| 0.1 | 0.0025 | 300 | holes | 0.005583996444011641 | [0.005200432771226315, 0.006016230438399639] |
| 0.1 | 0.005 | 100 | holes | 0.009467701871404555 | [0.008502292841332873, 0.01040126282812198] |
| 0.1 | 0.005 | 300 | holes | 0.009987490432654789 | [0.009244133961270837, 0.010594089216912345] |
| 0.1 | 0.01 | 100 | holes | 0.01295931309742282 | [0.012353563543719071, 0.013717379155376953] |
| 0.1 | 0.01 | 300 | holes | 0.01425961026255862 | [0.013673617682646206, 0.014777826594750923] |
| 0.1 | 0.005 | 300 | none | 0.010244557252536812 | [0.009516754667302337, 0.010926564078091755] |
| 0.1 | 0.005 | 300 | holes | 0.009987469263333049 | [0.009244112791949097, 0.010594068047590605] |
| 0.1 | 0.005 | 300 | holes | 0.00999421788063648 | [0.009253003691505973, 0.010592020987664283] |
| 0.1 | 0.0016 | 300 | holes | 0.0031291619779801882 | [0.0028203108912151055, 0.0035292559061839922] |
| 0.1 | 0.004 | 300 | holes | 0.008479531642826332 | [0.008025666202449586, 0.009148338608007628] |
| 0.1 | 0.0063 | 300 | holes | 0.011787881667912892 | [0.0112686935727003, 0.012410789912204215] |
| 0.1 | 0.016 | 300 | holes | 0.014810017056909763 | [0.014074635332603188, 0.01573211475924437] |
| 0.1 | 0.02 | 300 | holes | 0.01708102208416762 | [0.01619766793430015, 0.01803099952025606] |

## 指数拟合（可用的预定子集）

- Tr=30, holes: {'Tr': 30.0, 'readout': 'holes', 'metric': 'delta_soft', 'n_points': 6, 'hbar': [0.001, 0.0016, 0.0025, 0.005, 0.01, 0.02], 'state': 'positive_subset_available', 'note': 'Available preplanned subset; missing expensive hbar points are explicit in STATUS. Sampling CI excludes discretisation/readout/model error.', 'exponent': 0.5492194882910895, 'prefactor': 0.696058881260683, 'exponent_ci95_twa_sampling': [0.5303669317291057, 0.5654866820288225], 'bootstrap_positive_fraction': 1.0, 'all_probability_checks': True, 'all_readouts_complete_and_unclipped': True}
- Tr=30, none: {'Tr': 30.0, 'readout': 'none', 'metric': 'depletion_delta_R0.4', 'n_points': 0, 'hbar': [], 'state': 'insufficient_or_nonpositive', 'note': 'Available preplanned subset; missing expensive hbar points are explicit in STATUS. Sampling CI excludes discretisation/readout/model error.'}
- Tr=100, holes: {'Tr': 100.0, 'readout': 'holes', 'metric': 'delta_soft', 'n_points': 10, 'hbar': [0.0008, 0.001, 0.0016, 0.0025, 0.004, 0.005, 0.0063, 0.01, 0.016, 0.02], 'state': 'positive_subset_available', 'note': 'Available preplanned subset; missing expensive hbar points are explicit in STATUS. Sampling CI excludes discretisation/readout/model error.', 'exponent': 0.4580921878385856, 'prefactor': 0.49625691086444484, 'exponent_ci95_twa_sampling': [0.4524820968449355, 0.4640459280267985], 'bootstrap_positive_fraction': 1.0, 'all_probability_checks': True, 'all_readouts_complete_and_unclipped': True}
- Tr=100, none: {'Tr': 100.0, 'readout': 'none', 'metric': 'depletion_delta_R0.4', 'n_points': 0, 'hbar': [], 'state': 'insufficient_or_nonpositive', 'note': 'Available preplanned subset; missing expensive hbar points are explicit in STATUS. Sampling CI excludes discretisation/readout/model error.'}
- Tr=300, holes: {'Tr': 300.0, 'readout': 'holes', 'metric': 'delta_soft', 'n_points': 9, 'hbar': [0.001, 0.0016, 0.0025, 0.004, 0.005, 0.0063, 0.01, 0.016, 0.02], 'state': 'positive_subset_available', 'note': 'Available preplanned subset; missing expensive hbar points are explicit in STATUS. Sampling CI excludes discretisation/readout/model error.', 'exponent': 0.3890285831802347, 'prefactor': 0.3300577020607273, 'exponent_ci95_twa_sampling': [0.38585908085569753, 0.39307524492507034], 'bootstrap_positive_fraction': 1.0, 'all_probability_checks': True, 'all_readouts_complete_and_unclipped': True}
- Tr=300, none: {'Tr': 300.0, 'readout': 'none', 'metric': 'depletion_delta_R0.4', 'n_points': 8, 'hbar': [0.0016, 0.0025, 0.004, 0.005, 0.0063, 0.01, 0.016, 0.02], 'state': 'positive_subset_available', 'note': 'Available preplanned subset; missing expensive hbar points are explicit in STATUS. Sampling CI excludes discretisation/readout/model error.', 'exponent': 0.40569098413714644, 'prefactor': 0.36936294688277194, 'exponent_ci95_twa_sampling': [0.4006116475425852, 0.4099930151907935], 'bootstrap_positive_fraction': 1.0, 'all_probability_checks': True, 'all_depletion_times_unclipped': True}

## 经典留出检验

- {'rep': 0, 'test': 'cross_gamma', 'state': 'computed', 'ln_ell': 0.9500000000000011, 'training_loss': 0.024753301653215314, 'ln_ell_ci95': [0.9000000000000004, 1.0]}
- {'rep': 0, 'test': 'time_extrapolation', 'state': 'computed', 'ln_ell': 0.9500000000000011, 'training_loss': 0.014032268497396791, 'ln_ell_ci95': [0.9000000000000004, 0.9500000000000011]}
- {'rep': 1, 'test': 'cross_gamma', 'state': 'computed', 'ln_ell': 1.0, 'training_loss': 0.02465486460786628, 'ln_ell_ci95': [0.9500000000000011, 1.0500000000000007]}
- {'rep': 1, 'test': 'time_extrapolation', 'state': 'computed', 'ln_ell': 0.9500000000000011, 'training_loss': 0.013435329311235084, 'ln_ell_ci95': [0.9000000000000004, 0.9512500000000014]}
- {'rep': 2, 'test': 'cross_gamma', 'state': 'computed', 'ln_ell': 0.9500000000000011, 'training_loss': 0.029150250516545125, 'ln_ell_ci95': [0.9500000000000011, 1.0500000000000007]}
- {'rep': 2, 'test': 'time_extrapolation', 'state': 'computed', 'ln_ell': 0.9500000000000011, 'training_loss': 0.021286924531581024, 'ln_ell_ci95': [0.8000000000000007, 0.9500000000000011]}

原始逐轨迹缓存和波包记录均在 jobs/；STATUS.json 列出失败、未开始和断点暂停任务。
若任务不齐，使用原命令加 --resume。不要用完成较快的配置替代缺失的关键对照来宣布机制成立。
