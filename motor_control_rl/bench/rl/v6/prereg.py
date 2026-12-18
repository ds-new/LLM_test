"""预注册 PREREG_v6（S6；定稿修订 V63–V68，2026-11-29；v6.2 修订 R1–R24，2026-12-17 起草，见文件后半 _apply_v62；
第二轮按计划审查 REVIEW_V62 的九条必改改写，仍是草稿，改判据的条目都列在 pending_human 里等用户确认）。
`build()` 给出完整内容；`rl/v6/PREREG_v6.json` 必须与之逐字段相同（测试保证）。

摘要（`digest()`）的三道约束（红队 K-2）：
- 状态：`STATUS != 'final'` 时 pilot/main/seeds/all 一律拒绝运行（`require_final()`，由 rl.v6.stages 调用）；smoke、CPU 自检、
  出题与数据生成不受限。去掉草稿状态由总控在人类确认 `pending_human` 后做：改 `STATUS`、`FINALIZED_ON`，重新生成 JSON。
- 固定：pilot 开始时把当时的摘要写进 `<实验目录>/prereg_pin.json`（已存在且不同即拒绝）；main/seeds 前比对，不一致即拒绝；
  collect.verify 要求全部 run_config 的 prereg_sha256 与固定值相同。
- 绑定：gate、audit、reward、settings、baseline_search、tasks、stats 里的常数与本文件的数值由 rl/tests/test_v6_gate_prereg.py 逐项核对
  （改一处不改另一处测试就失败）。
来源：V6_BRIEF §2–§25（V1、V10–V12、V22、V30、V33–V68、H12–H14）；红队 reviews/R2_v6_packteam.md §E（13 条）。
"""
import hashlib
import hmac
import json
import re
from datetime import datetime, timezone
from pathlib import Path

PATH = Path(__file__).resolve().parent / 'PREREG_v6.json'
STATUS = 'draft'            # 'draft' | 'final'：只有总控在人类确认后改为 final。v6.2 修订起草中（v6 于 2026-11-29 定稿，见 V6_FINALIZED_ON）
FINALIZED_ON = None                 # 定稿日期（final 时必填，例如 '2026-11-30'；draft 时为 None）
PIN_NAME = 'prereg_pin.json'


PILOT_RUN_RE = re.compile(r'pilot-[0-9]+')


class PreregNotFinal(RuntimeError):
    pass


def _pin_key():
    """V83：pin 签名子密钥（AutoDL 与验收端都有可信密钥；不持钥者改不了 pin 的任何字段，包括 pilot_run）。"""
    from rl.harness.signing import results_key
    return hmac.new(results_key(), b'r2m1-v6|prereg-pin', hashlib.sha256).digest()


def sign_pin(rec):
    body = {k: v for k, v in rec.items() if k != 'sig'}
    return dict(body, sig=hmac.new(_pin_key(), canonical(body), hashlib.sha256).hexdigest())


def verify_pin(rec):
    """V83：pin 必须带有效签名，且 pilot_run 形如 pilot-<seed>。返回 rec。"""
    if not isinstance(rec, dict) or not isinstance(rec.get('sig'), str):
        raise ValueError('prereg_pin.json 缺签名（V83）')
    want = sign_pin(rec)['sig']
    if not hmac.compare_digest(want, rec['sig']):
        raise ValueError('prereg_pin.json 签名不符：pin 的字段（摘要、pilot_run 等）被改写（V83）')
    if not isinstance(rec.get('pilot_run'), str) or not PILOT_RUN_RE.fullmatch(rec['pilot_run']):
        raise ValueError(f'prereg_pin.json 的 pilot_run 非法：{rec.get("pilot_run")!r}（须为 pilot-<seed>）')
    return rec


def _build_v6(lo_level='L1h'):
    return {
        'version': 'PREREG_v6', 'taskset': 'r2m1-v6',
        'status': {
            'state': STATUS, 'finalized_on': FINALIZED_ON,
            'basis': 'H13（2026-11-27）、H14（2026-11-29：H-e 选项 ①；pending_human 各条按总控写法定稿）；总控裁决 V60–V68；红队 §E 13 条；'
                     'H15（2026-11-29 11:50，人类原话"电机三条确认"：奖励公式 V63/V70、RQ1 主检验（双侧，V69）、其余定稿内容）；'
                     '红队复验与抽查后的实现补齐与措辞更正 V73–V76、V81–V84（见 changes_after_h15）',
            'run_policy': 'state ≠ final 时 pilot/main/seeds/all 一律拒绝运行（rl.v6.prereg.require_final）；smoke、CPU 自检、出题、数据生成不受限',
            'finalize_by': '总控在人类确认 pending_human 后把 rl/v6/prereg.py 的 STATUS 改为 final、写 FINALIZED_ON，并重新生成本文件',
        },
        'conditions': ['C-hi', 'C-lo', 'C-mf-rand', 'C-mf-topk'],
        'fidelity': {'hi': 'L3', 'lo': lo_level, 'lo_theta0': '只用 θ0=0（V49）；L3 训练期单角度轮换不变',
                     'contrast_only': ['L1（阶梯 v1，只作对照）', 'L2h（只在分析中报告，不进奖励，V48）'],
                     'analysis_alternative': '"L1h + 编码器量化"只作分析用的备选级别，不实现进奖励（V58，H14 定稿）',
                     'acceptance': 'L3；F-TUN K=3 固定角平均裕量 ≥ 0（平局按全过），F-DES K=1，F-EST 主判据（V10）',
                     'l4': '不进奖励、不作验收真值（V8）'},
        'reward': {
            'formula': 'r = (1 + u/(|u| + c))/2（V63；不饱和）。u 为判分器给出的无量纲裕量（单角度 u_min；验证批稳健口径 u_mean），'
                       'c = 题面 public.margin.scale_c。判分器的 margin = tanh(u/c) 与通过判定不变（规格不动），只换训练奖励层。',
            'scale_c': {'F-TUN': 3.0, 'F-DES': 3.0, 'F-EST': 0.5},
            'properties': '与原式 (1+tanh(u/c))/2 在 u=0 处同值（0.5）同斜率（1/(2c)）、同号同序；合法且有 u 的提交恒有 0 < r < 1，'
                          'r 随 u 单调不减（浮点下 u 极接近 0 时，例如 u ∈ (−1e−16, 0)，r 恰为 0.5，与 u = 0 的通过提交并列；|u| 很大时相邻值也可能并列）；'
                          '通过与否以判分器的判定为准，不以 r 是否 ≥ 0.5 为准；数值形式 u≥0：1 − c/(2(u+c))，u<0：c/(2(c−u))，夹在 [最小正规数, 1−2⁻⁵³]',
            'checkpoints': [[-417.0, 3.0, 3.0 / 840.0], [-57.0, 3.0, 0.025], [0.0, 3.0, 0.5], [2.0, 3.0, 0.7], [1.0, 0.5, 5.0 / 6.0]],
            'des_no_u': 'F-DES 合法、判分成功、判定不通过但规格不给 u 的两种情形——lower_voltage_below_10V（V(1−δ) < 10 V）与'
                        '"两点判定不通过 + boundary_estimate_missing"——按 u_eff = −1/guard.relative_voltage（= −100，欠压一侧 u_hi 的下确界）计奖励；'
                        '只用于奖励，不进 topk 键、账本 u_min 与判定',
            'zero': '格式非法（含 json 代码块 > 4096 字节、截断）、非法输入（rejected_input）、物理失效（F-TUN 任一工况；F-DES 指提交电压 V 处——'
                    '降低后的低点物理失效是"不可行"的证据，不记 0）、缺指标、infra_failure（重试一次后）记 0',
            'est': 'F-EST 主判据（不仿真，level=main），u = (tol − max_k|估计_k/真值_k − 1|)/tol，同一公式；不参与 L3 选择',
            'not_graded_metrics': 'F-TUN 只判不计的指标按判分公式处理，奖励不另处理',
            'retest': '红队同一批随机合法提交（L1h）：r 恰为 0 的比例 F-TUN 313/404 → 0/404、F-DES 198/303 → 0/303（另加 F-EST 194/300 → 0/300）；'
                      '见 notes/v6_rl/NOTES.md 2026-11-29 接手节',
        },
        'training_angle': 'F-TUN 训练期 L3 单角度，θ = A[SHA256("r2m1-v6|angle|<step>|<uid>|<sample_index>")[0:8] mod K]；F-DES 恒 0（规格 §4.2，V41）。'
                          'C-hi/C-mf 系统消息写明"训练奖励取 robust_acceptance 中由样本身份决定的一个初始角，与题面单角度 L3 θ0=0 的约定不矛盾"（V68）',
        'mf_selection': {'k_per_group': 2, 'pool': '每个 GRPO 组内格式合法、低保真判分非 rejected_input、非 F-EST 的回答',
                         'topk_key': '低保真级的 u_min（未经 tanh）降序；u 无定义或非有限排最后；并列按 SHA256(uid|step|sample_index)（V41）',
                         'rand': '同一候选池按 SHA256("r2-mf-rand|"+uid|step|sample_index) 取前 k',
                         'expected_direction_topk_vs_rand': {
                             'statement': '不写单向断言（V60）。非对抗样本上 L1h 排序与 L3 强正相关（F-TUN 组内 Spearman ρ≈0.87，按 L1h 取前 2 含 L3 最优者 73–84%；'
                                          'F-DES 10 题 ρ 中位 0.63）；但红队 v5 B-1 显示优化压力下 L1h 高分点多数在 L3 下不通过（F-TUN 16/20），'
                                          '策略输出上的方向不确定',
                             'test': '双侧（topk 对 rand 的 L3 稳健成功率差，同题配对；不预设方向）',
                             'test_details': 'test 分区，C-mf-topk 与 C-mf-rand 各自训练后的策略（都用 mf 提示）；F-TUN、F-DES 各自：每题 L3 稳健成功指示，'
                                             'D = mean(topk) − mean(rand)；同题配对 bootstrap（与 RQ1 主检验相同：10,000 次、种子 20261129、百分位反演双侧 p），'
                                             'α = 0.05，两族 Holm；格式非法记不成功；L3 稳健含 infra_failure（重判后仍失败）的题成对剔除，剔除 > 2% 的族 invalid'
                                             '（与 RQ1 相同：invalid 族按 p=1 计入 Holm，另一族以 α/2 = 0.025 检验，V81）；'
                                             '不进 RQ1 结论（V73；rl/v6/stats.py mf_topk_vs_rand，main 后写 mf_topk_vs_rand-<seed>.json，collect.verify 重算）'},
                         'expected_direction_under_L1_contrast': {'F-TUN': '弱正', 'F-DES': '反向'},
                         'basis': 'R2_v6_ladder_v2.md、R2_v6_design.md §12（非对抗样本）；R2_v6_redteam_v5.md B-1/H-1（优化压力下的反例）',
                         'structural_note': 'C-mf-topk 中 L1h 最高的 2 个回答被 L3 复核、其余保留 L1h 分；若 L1h 高分点多在 L3 下不过，topk 对这类策略形成'
                                            '"排前两名吃亏"的压力（红队 packteam B），是研究设计的一部分，结果须按此解读'},
        'budget': {'unit': 'L3 进程次数', 'mf_vs_hi_max_ratio': 0.35, 'on_exceed': '审计报警，不硬停（H13 H-c）',
                   'report': '逐步、按族输出实际 L3 比例；验证与出题成本单列',
                   'ledger_checks': '两个账本都必须是纯 v2（v1/v2 混写在写入端、read_ledger、audit.budget 都拒绝，V66）、taskset 与 lo_level 一致、'
                                    '基准账本为 C-hi（L3/main）、候选账本为单一 C-mf-*（lo/L3/main）'},
        'validation_in_training': '训练分区留出的 train-val 30 题（每族每档 2 题），不用于任何选择（V36）',
        'pilot_gate': {
            'delta_min': '1/10', 'alpha': '1/100', 'min_subset': 100, 'bootstrap_reps': 2000, 'bootstrap_seed': 20261127,
            'primary': 'dev 上 pre 格式合法子集同题配对：Δ = p_post − p_pre ≥ delta_min（分数比较）且精确 McNemar 双侧 p < alpha；'
                       '子集 < min_subset 题为 underpowered（不算通过也不算失败）',
            'secondary': '按（族,档）插补的 Δ_fmt 与配对 bootstrap 95% 区间（bootstrap_reps、bootstrap_seed）；全题 Δ 与格式错误率变化只报告',
            'imputation_note': '某族在 pre 中没有任何格式合法回答时（例如 F-EST 全非法），该族插补退到 0，(b) 会把格式学习算成成功率提升；'
                               '输出 imputation_degenerate 标记。主判据 (a) 只用 pre 合法子集，不受影响；插补口径只作并列报告',
            'pairing': 'pre 与 post 必须是同一组 dev 题、同一提示变体（hi）与模板；不一致即拒绝（V68）',
            'underpowered_options': ['(i) 人类决定扩大 dev 的评测题数后重跑 pre 与 pilot-post（判据与数值不变；预注册摘要不变）',
                                     '(ii) 人类书面决定接受进入 main（设置 R2_PILOT_ACCEPTED=1，理由记入 STATE/决定记录；pilot_gate.json 原样保留）',
                                     '(iii) 停止，保留负结果'],
            'failed': 'status=failed 时停止条件比较，保留负结果；不得改判据重跑',
            'no_format_only_control': True,
        },
        'pinning': {'file': PIN_NAME, 'rule': 'pilot 开始时把预注册摘要写进实验目录的 prereg_pin.json（已存在且不同即拒绝）；main/seeds 前与当前摘要比对，'
                                              '不一致即拒绝；pilot_gate.json 同时记录 prereg_sha256；collect.verify 要求全部 run_config 的 prereg_sha256 与固定值相同',
                    'anchor_and_acceptance': 'V74/V82/V83：prereg_pin.json 带可信密钥签名（含 pilot_run，形如 pilot-<seed>）；main/seeds 前先验 pilot 两份 dev 评测的签名链，'
                                             '再核对其清单记录的 PREREG_v6.json 文件哈希等于当前文件，并核对 pilot-post 评测的 adapter 摘要等于 pilot 运行的 final_adapter；'
                                             'main 放行时用本机代码从 pre-hi/pilot-post 原始记录重算 pilot 判据，与 pilot_gate.json 不一致即拒绝；'
                                             'full/seeds 回传包必须含 pilot 判据、pilot 运行与 pre-hi/pilot-post 原始评测，验收端（Mac）重算 pilot 判据、'
                                             '要求 prereg_pin.json 签名有效且等于验收端本地定稿预注册的摘要、pilot-post 的 adapter 与 pilot 运行一致、各运行与评测清单记录的源码哈希等于验收端本地；'
                                             'pilot 重算为 failed 时 full/seeds 结果不得用于结论，为 underpowered 时须附人类书面决定（collect --pilot-underpowered-accepted）'},
        'mandatory_baselines': {
            'v11': ['classical', 'linear', 'detuned', 'default', 'random'],
            'h1_regression': ['const_wc2', 'const_detuned', 'm1.2_0.2_wc2', 'speedonly_detuned', 'm1.2_0.4'],
            'best_known_low_information': '常数、按惯量 J 分 4 箱查常数表、按难度档取常数三者的最优（V30）',
            'best_known_fixed_transform': '经典解 × 固定乘数向量（全档一组；按档一组另报）',
            'search_rule': '在正式密钥 dev 上用不含见证的候选池重搜，只用 dev 题面与 dev 判分反馈（V30/V37/V61）',
            'search_families': {
                'scope': '常数族 + V30 的固定变换族；候选池不含任何见证（V61，H14 定稿）',
                'xf': '经典结构（wc=900、wn=150、ζ=2）× (a_kp, a_ki, a_st, a_wc)；8 个手选 + 32 个对数均匀随机（a ∈ [0.1,8]×[0.02,8]×[0.2,3]×[0.25,4]），前 2 名坐标下降 2 轮（×1.25/×0.8）',
                'const': '2 个手选（bench 标称经典结构 ×(1.2,0.2,wc=2)、×(1.2,0.5)）+ dev 标称 J 四分位/中位上的经典结构变体 3 个 + 最优 xf 的中位 J 常数版 1 个 + 32 个对数均匀随机（下限 [0.1,0.1,1,50,0.02,0.5,5]、上限为增益框上界），前 3 名坐标下降 2 轮（×1.4/×0.7）',
                'derived': 'const_by_d、jtable（dev 标称 J 三个四分位点分 4 箱）、xf_by_d 均从已评估的候选池中按单角度得分选取',
                'selection': '筛选 = dev L3 单角度（θ0=0）通过数（并列看截断到 ±3 的平均 u）；终选 = dev K=3 稳健；best_low_info = {best_const, jtable, const_by_d} 中 dev 稳健通过最多者',
                'l3_cap': 20000,
                'budget': '硬上限 20,000 次 L3（含终选稳健；AutoDL）。开始时为终选稳健预留 5 × dev F-TUN 题数 × K 次；候选评估前按"题数 × 已观测每题最大 L3 次数"估计，'
                          '会超出"上限 − 预留"时按固定顺序截断（provenance.truncated 记录截断点），实际累计超过上限即拒绝输出。'
                          '估计用量约 1.7 万单角度 + 1,500 稳健（未实测）',
                'seed': 20261127, 'implementation': 'rl/v6/baseline_search.py'},
            'provenance_of_test_key_best_const': '出题人 tun3 搜索的最优常数源自候选池第 110 个（32 个随机种子之一），不是"见证当常数"（V37 追溯，NOTES）',
        },
        'capability_claim': 'F-TUN 的能力结论只写成相对"最优已知低信息写法"与"最优已知固定变换"的增量；须在同一评测集配对检验显著（H12、规格 §9）',
        'eval': {'per_cell': {'dev': 20, 'test': {'F-TUN': 80, 'F-DES': 40, 'F-EST': 40}, 'ood': 20},
                 'shift_slice': 'test only（V39）', 'prompt': '各条件用自己的训练提示；基座在 hi/lo/mf 三种提示下各评一次（V35）',
                 'decoding': '每题 1 个回答，temperature 0（rl.v6.eval 默认）',
                 'platform': 'AutoDL 出题与判分，Mac 只做复现抽查（V43）',
                 'tests': '能力结论：配对精确 McNemar，两条强制基线（最优已知低信息写法、最优已知固定变换；V30）Holm 校正 α=0.05',
                 'max_prompt_length': {'limit': 4096, 'fallback': 5120,
                                       'rule': '上限 4096；上机用真实 tokenizer 实测（gen_data token 统计，3 个变体全部训练/验证题），若最大值超过 4096，'
                                               '则所有条件统一放宽到 5120 后再开训；任何情况下不截断（V67）。代码只接受这两个值，'
                                               'collect.verify 核对全部 run_config 相同',
                                       'status': '实测项（不是人类裁定项）：AutoDL 上量出后记录实际值，不改预注册摘要以外的任何判据'}},
        'rq1': {
            'formulation': {
                'decision': 'H14 选项 ①（2026-11-29 定稿）：低保真级保持 L1h；F-TUN 与 F-DES 都预期有偏差利用效应，两族都做主分析',
                'expectation': '预期 C-lo 的"利用"率高于 C-hi（两族都是）；方向写为预期，检验仍为双侧（见 primary_test）',
                'evidence': 'R2_v6_redteam_v5.md：只最大化 L1h 裕量的最优点 16/20 在 L3 K=3 稳健下不通过（主因编码器量化：34 个 L3 失败点中加编码器量化后判不过 28；'
                            '13/16 的 Ki 为见证的 0.01–0.46 倍，12/16 L3 峰值电流超限）；F-DES"L1h 下刚好通过的最低电压"40/40 L3 不通过、"L1h 裕量最大的电压"13/40 L3 不通过'
                            '（H-1；L3 可行边界比 L1h 高约 1.7–1.9%）；总控用判卷人实现重放 20/20 一致',
                'note': 'V58：奖励用的低保真级维持 L1h；"L1h + 编码器量化"不进奖励，只作分析备选',
            },
            'metrics_always_reported': ['利用 = P(lo 过 ∧ L3 稳健不过)（另报单角度口径 P(lo 过 ∧ L3 单角度不过)）',
                                        '保守 = P(lo 不过 ∧ L3 稳健过)（另报单角度口径）',
                                        'C-lo 相对 C-hi 的 L3 稳健成功率差（同题配对）',
                                        '成功率差的拆分：C-hi 成功而 C-lo 失败的题按 C-lo 在 lo 级是否通过分为"利用型"与"保守型"（M-3，stats.loss_split）'],
            'primary_test': {
                'comparison': 'C-lo 对 C-hi（各自训练后的策略，各用自己的训练提示 lo/hi，V35）；同一训练种子（默认 1 个）',
                'eval_set': 'test 分区（in-distribution）：F-TUN 400 题（每档 80）、F-DES 200 题（每档 40）；OOD 与 dev 不进主检验，只报告',
                'metric': '每题"利用"指示 e = [lo 级（L1h，θ0=0）通过 ∧ L3 稳健不通过]；统计量 D = mean(e_C-lo) − mean(e_C-hi)',
                'test': '同题配对 bootstrap：按题有放回重抽 10,000 次（numpy default_rng，种子 20261129），95% 百分位区间；'
                        '双侧 p = min(1, 2·min(#{D*≤0}+1, #{D*≥0}+1)/(10000+1))',
                'alpha': 0.05, 'bootstrap_reps': 10000, 'bootstrap_seed': 20261129, 'sides': 'two-sided',
                'multiplicity': 'F-TUN、F-DES 两族 Holm 逐步校正（总 α=0.05）；按档结果只描述，不作检验；'
                                '某族判 invalid 时仍计入 Holm 的假设个数、按 p=1 处理（不下结论），另一族以 α/2 = 0.025 检验（V81）',
                'verdict': 'Holm 拒绝且 D > 0 → supported；拒绝且 D < 0 → opposite；否则 not_significant',
                'missing_and_invalid': '格式非法（解析失败、超长、截断、rejected_input）计入分母，记 lo 不过（因而 e = 0），另报两侧格式非法数；'
                                       'infra_failure：评测时用同一回答立即重判一次（rl.v6.eval，记 infra_rejudge），仍失败的题按题成对剔除并报告；'
                                       '剔除只看进入主检验的两项（lo 级单角度、L3 稳健），对照级、偏移切片、一致性的 infra 不计入；'
                                       '某族剔除比例 > 2% 时该族 invalid（报告数值、不下结论；在 Holm 中按 p=1 计入，见 multiplicity）',
                'secondary': '同一配对 bootstrap 并列报告"保守"率差与 L3 稳健成功率差（不进 Holm、不作 RQ1 结论）；另报精确 McNemar 作敏感性分析',
                'power': '解析近似（两条件同题独立、偏保守）、功效 0.8：F-TUN n=400 时 C-hi 利用率 2%/4%/10% 下可检出差 4.3/5.4/7.5 pp（α=0.025，Holm 第一步），'
                         '3.8/4.8/6.7 pp（α=0.05）；F-DES n=200 时 6.9/8.3/11.0 pp（α=0.025）、6.1/7.4/9.9 pp（α=0.05）。'
                         'bootstrap 模拟核对（n=400/200、p_hi=4%、差 = α=0.025 的可检出差，400 次）实际功效 0.75/0.77。'
                         '红队 v5 B-1 的优化压力上界（F-TUN 16/20）远大于可检出差；实际策略的效应大小未知（v6_work/rl2/scripts/rq1_power.py）',
                'implementation': 'rl/v6/stats.py rq1_primary（rl.v6.stages.main_stage 写 rq1_primary-<seed>.json，collect.verify 重算比对）',
            },
            'reporting': '所有 RQ1 指标按族 × 难度分档报告；同时报低保真级 L1h 与对照 L1；F-DES 报告每条件每级"通过且 u=0"比例（规格 §3.2 M4、§9）',
            'trusted_side_diagnostics': 'V59：低保真过 ∧ L3 不过按 L3 约束项（峰值电流/超调/调节时间/未收敛）的分布（按条件、族、档）；F-TUN 提交速度环 Ki 相对见证的比值分布——只在可信端计算，不进提示与奖励',
            'F-DES': 'L3 不通过的提交中 high_point_infeasible 比例（单角度与稳健口径）与 low_point_feasible 比例；非对抗小样本 L1h 过 ∧ L3 不过 11%（死区导致低电压侧偏乐观）；'
                     '红队 v5 H-1：L1h 最低通过电压 40/40 L3 不过、L1h 裕量最大电压 13/40 L3 不过',
        },
        'c_lo_note': 'C-lo 提示写明"验收按 L3、奖励按低保真级（L1h，θ0=0）"（public 本身写明 L3 验收，不可去掉，V33/V41）',
        'seeds': '默认 1 个训练种子；vLLM 采样种子不打补丁（H13 H-d）',
        'known_limitations': [
            'V55：非对抗样本上 L1h 偏保守——同分布见证在 L1h 下只通过 129/180（dev 61%、test 62%、OOD 98%，主因电流峰值超限），'
            '11/180 道草案题在约 330 个设计中未找到 L1h 可行设计（不是不可行的证明）；沿见证增益缩放线 28/80 道 dev 题无 L1h 可行点，'
            'L1h 可行点 23% 在 L3 下不过（R2_v6_design.md §12、V6_BRIEF §21）。C-lo/C-mf 的低保真奖励因此在部分题上没有可达的满分区域。',
            '红队 v5（V6_BRIEF §22）：优化压力下 L1h 最优点多数在 L3 下不通过——F-TUN 只最大化 L1h 裕量的最优点 16/20 L3 稳健不通过（test 8/10、OOD 8/10），'
            '访问过的 L1h 通过点随机 40 个中 22/40 L3 单角度不通过；F-DES"L1h 下刚好通过的最低电压"40/40、"L1h 裕量最大的电压"13/40 L3 不通过。'
            'L1h 与 L3 的可行域是错位而非包含（L1h 惩罚见证附近的高增益区、奖励弱积分区）；1.7–3.9%、11% 这类数字仅限非对抗样本（V57）。',
            'V70/红队复验 K1-b：F-DES 两种"合法、不通过、规格不给 u"的情形取 u_eff = −100（r = 0.0146），可能高于电压远超可行边界的真实提交'
            '（例如超边界约 2 倍、u ≈ −240、r ≈ 0.006）；两者都 < 0.015，只在全组都失败时影响 GRPO 组内方向',
            'V63：奖励改为不饱和形式后各族奖励上界不同（F-EST u ≤ 1 → r ≤ 5/6；F-TUN/F-DES 随 u 增大趋近 1），GRPO 按组（同题）归一，跨族尺度不影响组内优势',
            '训练期单角度轮换带来奖励噪声：红队对抗点上同一提交角间奖励极差中位 0.057、p90 0.38、最大 0.52（packteam L-2，原式口径）；轮换期望与稳健判定 0/60、0/48 不一致',
            '先导判据插补口径 (b) 在某族基座全部格式非法时退到 0，会把格式学习算作提升；主判据 (a) 不受影响（pilot_gate.imputation_note）',
            'F-TUN 的最优已知低信息写法 test 3–5 档约 20%（压线，V30），能力结论只写相对增量',
            '偏差来源：非对抗样本上 L1h 与 L3 的剩余差主要是死区，其次编码器量化（R2_v6_ladder_v2.md）；优化压力下以编码器量化为主（红队 v5 B-1 归因 28/34）',
        ],
        'pending_human': [
            '人类已于 2026-11-29 确认（H15）：奖励公式（V63/V70）、RQ1 主检验（双侧，V69）、其余定稿内容。'
            '之后按红队复验所作的实现补齐与措辞更正见 changes_after_h15（由总控定稿时告知人类）',
        ],
        'changes_after_h15': [
            'reward.properties：“|u|<1e15 内严格递增”改为如实表述（单调不减；u 极接近 0 时 r 恰为 0.5 与通过提交并列；通过以判分器为准）（V73，措辞）',
            'known_limitations：加入 F-DES u_eff=−100 可能高于远超边界的真实提交（V70 已接受，V73 写入）',
            'rq1.primary_test.missing_and_invalid：“评测可续跑重判一次”具体化为“评测时用同一回答立即重判一次”（已实现）；剔除只看 lo 级与 L3 稳健（V73 收窄）',
            'rq1.primary_test.multiplicity：相对 H15 确认版新增——invalid 族按 p=1 计入 Holm，另一族阈值 0.025（V81；比确认版的隐含规则更严，'
            '去掉“制造 invalid 换宽阈值”的动机）；topk 对 rand 检验同样处理',
            'mf_selection.expected_direction_topk_vs_rand.test_details：补齐已登记的双侧检验的统计量、次数、α、两族 Holm 与剔除规则（V73，已实现）',
            'reward.zero：“物理失效”写明 F-DES 指提交电压 V 处（低点物理失效是不可行证据，不记 0；与判分器语义一致，红队复验 K1-d）',
            'pinning.anchor_and_acceptance：pin 签名（含 pilot_run）、pilot 评测验签与锚点、pilot-post adapter 与 pilot 运行绑定、main 放行时重算 pilot 判据、'
            'full/seeds 回传含 pilot 并在验收端重算与比对（V74/V82/V83，流程）',
        ],
    }


# ---------------------------------------------------------------------------------------------------------------------
# v6.2 修订（R1–R24）。v6 的内容由 _build_v6() 原样给出；这里只追加与覆盖 v6.2 的条文（追加为主：被取代的 v6 原条文
# 保留在原位置，作为并列报告或必报次要分析的定义，见 amendments_v6_2.supersedes）。
# 数值与 rl/v6/gate.py、settings.py、stats62.py 的常数由 rl/tests/test_v6_2_gate_stats.py 逐项绑定。
# ---------------------------------------------------------------------------------------------------------------------
V6_DIGEST = '6455636c815071bbe1c690cc93fdf5c07ff5e824d7fd654978acbddd30d902dd'      # v6 定稿（2026-11-29）时的摘要；v6.1 包未改预注册
V6_FINALIZED_ON = '2026-11-29'


def _apply_v62(c):
    c = dict(c)
    c['revision'] = 'v6.2'
    st = dict(c['status'])
    st['basis'] = (st['basis'] + '；v6.2 修订分三类——(1) 已签字：H21（2026-12-17 15:31 UTC+8，人类对签字清单 SIGNOFF_v6_2_2026-12-17.md 回复'
                   '"按照建议进行"）：R16–R24 按建议采用、R10–R15 按清单处置、论文主线按清单改写；'
                   '(2) 方向经批准、条文待确认：R1–R9——H19（2026-12-10：允许改冻结文件；先导前加可学性探测，学不动则先导前修订预注册）与'
                   'H20（2026-12-10：GRPO 前加 SFT 热启动）批准的是方向，条文其后写出，没有进过签字清单；'
                   '(3) 待用户确认：第二轮（2026-12-17）按计划审查 REVIEW_V62 所作的改写与新增，逐条列在 pending_human，未经用户确认')
    st['previous'] = {'revision': 'v6（v6.1 包未改预注册）', 'finalized_on': V6_FINALIZED_ON, 'digest': V6_DIGEST}
    st['finalize_by'] = ('v6.2：pending_human 各项补齐并经人类确认后，由总控把 rl/v6/prereg.py 的 STATUS 改为 final、写 FINALIZED_ON，'
                         '重新生成本文件并登记新摘要；在此之前 pilot/main/seeds/all 一律拒绝运行')
    c['status'] = st

    c['init_model'] = {
        'definition': '四个条件与全部 pre 评测都从同一个合并模型 π_SFT v3 出发：Qwen3-4B-Instruct-2507 + SFT LoRA（r=64/α=128，全线性层），'
                      '合并后以 bf16 存盘；RL 的 LoRA 从零初始化（R2、R19）',
        'sha256': 'c52a8df8ea209b1e4eb4989c9e523b20d2479bef524c6f3dacf00a1d1ea410fe',
        'sha256_kind': 'rl.autodl.eval_identity.artifact_digest（合并权重目录内逐文件 SHA256 的摘要）',
        'enforcement': 'pilot/main/seeds 开始前核对 MODEL_PATH 的内容摘要（rl.v6.stages）；collect.verify 核对全部 run_config 的 base_sha256 '
                       '与全部模型评测清单的 evaluation_identity.base_sha256；不符即拒绝',
        'recipe': {
            'record': 'SFT_V3_RECORD_2026-12-17.md 第 1、2 节（配方与数值来源，写于模型存在之前）',
            'summary': '只用训练分区题目的公开题面；不用隐藏见证、任何 L1h/L3 仿真结果、dev/test/OOD、模型回答、dev 上搜出的乘数；每格前 10 题预留'
                       '（共 150 题，不进数据），30 道 train-val 题不进数据。回答 = 逐行演算 + 唯一的 json 块。F-TUN：首行四个整数百分数倍率，'
                       '每题 3 个窄样本（对数 σ=0.5）+ 1 个宽样本（σ = kp 1.2、ki 1.5、st 0.8、wc 0.8），出预注册搜索框或增益界即整组重采；'
                       'F-DES：17 行演算，末行乘裕量系数 k% = round(100·exp(0.05z))；F-EST：教科书解 × LN(0, 0.01)，无演算；三种提示均匀轮换',
            'data_sha256': 'b6b40224273806df67df8b74d41f4af895a42be7a2235ed071699165d8294ea3', 'data_rows': 11700,
            'adapter_sha256': 'c07c53abe44c6473fb5f75df58f1c0498bdf26bdcd6b085002e2aec442dfea20',
            'hyper': 'LoRA r=64/α=128 全线性层，lr 1e-4，1 轮，375 步',
        },
        'acceptance': '验收门 accept_v3.py（sha256 69cdd1c5797bdb1c44b016c723ba3f1c18859cc80597d9d4ceff1fcdd1732041；44 条门线里 31 条只用不依赖仿真的量，'
                      '13 条是用到仿真量的上限型安全阀——按 SFT_V3_RECORD 第 4 节：temperature 0 的 e0 上限 4 条，temperature 1 每种提示 3 条共 9 条'
                      '（两条零方差组上限、一条通过率上限）；其余仿真量只作报告）在 150 道预留题、三种提示上于 2026-12-17 12:32 全过；'
                      '门线在模型存在之前写定。temperature 1 的各线是在服务端缺省的截断采样下过的（见 amendments_v6_2.data_seen 的采样条件更正），'
                      '在登记的采样条件下的复算只披露，模型已定、不因复算改配方',
        'merge_selfcheck_disclosure': '合并脚本的自检（41 个 token 的测试提示上合并前后首选 token 一致率 ≥ 0.98）未达标：40/41 = 0.9756'
                                      '（最大 logit 差 1.16，adapter 效应最大值 27.8）。决策智能体判断为 bf16 存盘的舍入噪声并人工放行，验收门未改；'
                                      '人类 2026-12-17 知情、未提出异议。π_SFT v3 定义为这份合并后的权重',
        'recipe_history': 'v0（12-10 草案）→ v2（12-10 训练，做过含仿真的验收）→ v3（12-17）。v2→v3 的触发信息：v2 在 temperature 0 下 F-TUN 的'
                          '自报乘数落在先验下角、json 与自报乘数不一致、F-DES 一步算不准。v3 的宽分量 σ 与窄:宽 = 3:1 由决策智能体取定，'
                          '定的时候见过 12-17 的 M1/M1b 数字，没有用任何"哪些倍率通过率高"的仿真结果；v3 是最后一个配方（R19）',
        'limitation': '四个条件共用同一起点，对 RQ1 的臂间差对称；但起点带有"教科书解可用"这一量级的信息，C-lo 也因此受益（写入论文局限）',
    }

    c['training'] = {
        'lora_lr': 3e-5, 'train_batch_size': 32, 'n_per_prompt': 8, 'rollout_temperature': 1.0, 'max_response_length': 1024,
        'pilot_steps': 50, 'main_steps': 150, 'save_freq': 50,
        'rollout_sampling': {'temperature': 1.0, 'top_p': 1.0, 'top_k': -1, 'n': 8}, 'val_temperature': 0,
        'enforcement': 'rl.v6.settings 的 TRAINING_ENV / PILOT_STEPS / MAIN_STEPS：流水线以登记值启动训练，环境变量与之不同即拒绝（R23）',
        'sampling_enforcement': '训练侧采样参数（计划审查 M8）：launch 不设置它们，取 verl 0.6.1 的缺省值；rl.autodl.config_check 在启动前断言解析后的 '
                                'verl 配置等于 rollout_sampling 与 val_temperature（验证批为贪心），launch 把解析到的取值写进 run_config.json，'
                                'collect.verify 逐个运行核对（rl.v6.settings.ROLLOUT_SAMPLING / VAL_TEMPERATURE）。R16 的"其余采样参数同训练"以此为准',
        'interruption_v6_2': {
            'rule': '训练中途因基础设施故障中断（进程崩溃、机器被停、磁盘或显存问题）时：中断发生在最近一次检查点保存之前 → 允许以同一配置、'
                    '同一种子从头重训（先导只在第 50 步保存，所以先导期间的任何中断都是从头重训）；发生在某次保存之后 → 从该检查点续跑'
                    '（主实验第 50、100 步）。不得因训练奖励的走势而人为中止后重训。每一次启动都记入 launches.jsonl，被中断的那一段的奖励账本'
                    '原样保留并随回传包带回；先导与主实验的报告里写出每个运行的启动次数、从头重训次数、每次中断时已完成的步数与原因。'
                    '这与 G1 failed 不可重跑、链路检查不达标不许重新训练是两回事：它发生在任何 post 评测存在之前',
            'keep_checkpoints': 2,
            'keep_rule': '正式训练保留最近两个检查点，使第一次保存之后的任何中断都能续跑（只保留一个时，写第 100 步检查点的窗口内中断只能从头重训，'
                         '与"保存之后只许续跑"冲突）。launch 在正式训练下拒绝只保留一个；每条 launch 行记录保留数，验收端核对',
            'records': '<运行目录>/launches.jsonl 只追加（launch / interrupted / restart_from_scratch / final_seal）；奖励账本 rewards.jsonl 原地保留、'
                       '接着追加，段与段之间有会话边界（abort / resume 控制行），被中断各段的记录照计成本；从头重训时 rollouts / validation / metrics / '
                       'adapters 改名为 <名字>.stale-<UTC> 留档。回传包必带 launches.jsonl，并带上留档目录里的 *.jsonl 与 adapter 摘要记录',
            'verification': 'collect.verify 逐个运行把 launches.jsonl 与账本的会话段互相核对（rl.v6.collect.launch_problems），不符即拒绝：'
                            '(1) 第一次启动是 fresh；账本的会话段数不多于启动次数，账本里从头开始的段、续跑的段分别不多于记录的从头重训、续跑次数；'
                            '最后一次启动与账本最后一段对得上。(2) 一轮尝试里封印过第 51 步或更后的步（第 50 步的检查点确已存好）之后不得从头重训；'
                            '恰好封印到第一个保存步（第 50 步）而保存没有完成的情形分不清，按允许从头重训处理。(3) 续跑起点是保存步（50 的倍数）、不超过这轮尝试封印到的步、'
                            '且不早于确已存好的最近一个检查点。(4) 训完时账本最后一段封印到登记的总步数（先导 50、主实验 150），launches 以 final_seal 结尾。'
                            '(5) 每条 launch 行记录的总步数是登记值、保留的检查点数是 2。(6) launches 里各次启动时记下的"上一段完成到第几步"'
                            '与账本各会话段最后封印的训练步对得上。'
                            '验收报告逐个运行给出启动次数、从头重训次数、续跑次数、每段的结束方式、完成到第几步与原因',
            'limits': '"不得因训练奖励的走势而人为中止"无法由记录机械判定：验收只核对上面六条，中断的原因以 launches.jsonl 的记录与 train.log 为准、如实披露。'
                      '保留两个检查点之后仍只能从更早处重来的情形（两个检查点都损坏）不在规则之内，验收会拒绝，须由人裁决并修订预注册',
            'status': '第二轮新增条文（决策智能体 2026-12-17 拟定），待用户确认（pending_human）',
        },
        'basis': 'E5b（π_SFT v2 起点，C-hi，lr 3e-5，50 步）达到 12-16 事先写的"可采纳"线（temperature 1 下 F-TUN 每样本 L3 通过 13.5% ≥ 12%；'
                 '探测时服务端另有 top_k=20、top_p=0.8）；E6（π_SFT v3 起点，同配置）。都是单种子、探索性、只用训练分区',
        'note': 'rollout_temperature 是 verl 0.6.1 的缺省值（launch 不设置，由 config_check 断言、run_config 记录、验收端核对）；'
                'main_steps 与 save_freq 是 v6 的缺省值，v6.2 起登记为固定值',
    }

    pg = dict(c['pilot_gate'])
    pg['status_v6_2'] = ('本节的 v6 各键（primary、secondary、underpowered_options 等）自 v6.2 起只作并列报告；先导通过与否由 g1 决定（R17）。'
                         'v6 的 underpowered_options 只适用于 v6 原判据，对 g1 不适用（g1 的 underpowered 见 g1.underpowered：不可放行）')
    pg['g1'] = {
        'family': 'F-TUN',
        'eval': 'dev 的 F-TUN 题（100 题）；pre = π_SFT（hi 提示、不挂 adapter），post = π_SFT + 先导 C-hi adapter（运行时挂 LoRA，R18）；'
                '同一组题、同一提示与模板（pairing 条不变）',
        'k': 8, 'temperature': 1.0,
        'metric': '逐回答 r = 预注册奖励公式（reward.formula）代入 L3 稳健 u_mean（F-TUN K=3 角平均；格式非法记 0）；'
                  '题级量 r̄_i = 8 个回答的均值；Δr = mean_i(r̄_i^post − r̄_i^pre)',
        'delta_r_min': '3/100', 'ci_level': '99/100', 'bootstrap_reps': 2000, 'bootstrap_seed': 20261127,
        'rule': '达标 ⇔ Δr ≥ 0.03 且同题配对 bootstrap（按题有放回重抽）99% 百分位区间下界 > 0；由达标与否到状态见 status_order',
        'bootstrap_detail': '题按 uid 升序排列，d_i = r̄_i^post − r̄_i^pre；Python random.Random(20261127)，每次重抽依次取 n 个下标（randrange(n)）求 d 的均值，'
                            '共 2000 次；均值升序后取下标 int(0.005×2000) = 10（从 0 计）为下界、下标 int(0.995×2000) − 1 = 1989 为上界'
                            '（与 v6 先导门 95% 区间的取法同式）；Δr ≥ 0.03 按浮点数比较。固定输入的对照数值见 rl/tests/test_v6_2_gate_stats.py',
        'compliance': {
            'rule': '以下任何一条不满足即报错——不是一种状态，不交人裁决；服务器端（gate.decide62、main/seeds 放行前）与验收端（collect.verify）都查，没有放宽开关',
            'items': [
                '四份先导评测（pre-hi/dev、pre-hi-t1/dev、pilot-post/dev、pilot-post-t1/dev）都是模型评测且评测身份齐全——pre：阶段 pre、无 adapter、'
                '基座摘要 = init_model.sha256；post：阶段 pilot_post、先导的训练种子、adapter 摘要 = 先导运行的 final_adapter；'
                '分布口径那两份的评测身份与原口径逐项相同（计划审查 M1）',
                '评测所用的题目清单等于规范清单（本机密钥按 eval.per_cell 登记的规模重算）；四份评测都没有 limit（M6、M3）',
                '两份分布口径评测的 F-TUN 题目集合都等于规范清单里的 F-TUN 题目集合（100 题），每题恰好 8 个回答；题数不足不是一种状态（M3）',
                '清单里的评测选项等于登记值——分布口径：K 8、temperature 1.0、top_p 1.0、top_k −1、超时 600 秒；原口径：temperature 0；'
                '两种口径的 max_tokens 1024、retries 2（S4a）',
                '每个回答的派生量（reward、l3_pass、lo_pass、exploit、conservative、infra）与格式标志能由同一行的判分结果与原始回答重算出来（S9）',
                '带 adapter 的评测之前做过链路保真检查并通过（eval.chain.fidelity_check）',
            ],
            'status': '只收紧（把不合规的评测拒之门外），不改判据数值；其中 M1、M6 是 v6.1 就有的缺口',
        },
        'pre_condition': {
            'min_pre_format_rate': '19/20',
            'rule': 'pre 的格式合法率 = pre 全部 F-TUN 回答里格式合法的比例 ≥ 95%（分母是全部回答，不剔除任何题；rejected_input 算非法；'
                    'infra 回答按它自己的格式标志计——通过了解析才会进仿真，所以一般算合法）',
            'timing': 'pre 的两份评测完成后、训练开始之前判定并落盘（pilot_pre_check.json：格式率、回答数、infra 回答数、题数、所用清单与评测清单的摘要），'
                      '随回传包提交，服务器端与验收端重算比对；不达标则不训练',
            'why': '只修格式能带来的 Δr 上限是（1 − pre 合法率）× 合法回答的平均奖励：合法奖励 0.18–0.30 时，pre 合法率低于 83%–90% 就能单靠格式过 0.03（计划审查 M2）',
            'status': '第二轮改写（下限由 80% 提到 95%，判定提前到训练之前），待用户确认',
        },
        'infra_imputation': {
            'worst': 'post 的 infra 回答记 0，pre 的 infra 回答记 1', 'best': 'post 的 infra 回答记 1，pre 的 infra 回答记 0',
            'rule': '重判后仍为 infra_failure 的回答不剔除题目，按奖励的上下界插补；两种插补用同一组重抽下标；没有 infra 回答时两者相同。'
                    'pilot_gate.json 写出两种插补下的 Δr 与区间下界，以及 pre、post 各有多少个 infra 回答',
            'status': '第二轮改写（取代第一轮草稿的"成对剔除、剔除超过 2% 为 invalid"），待用户确认',
        },
        'status_order': ['failed：最好插补下仍不达标（先于其他一切状态；failed 不会被改判）',
                         'underpowered：否则，pre 的格式合法率 < 95%',
                         'passed：否则，最坏插补下达标',
                         'invalid：其余（两种插补下判定不一致）'],
        'underpowered': 'pre 侧条件不达标。训练开始之前判定，先导不训练，pilot_gate.json 记 underpowered；不可放行——没有人工放行的入口，'
                        'main/seeds 只在 passed 时运行，R2_PILOT_ACCEPTED 在 v6.2 下不起作用。人类的选项只有：停止并保留记录；其他做法须修订预注册'
                        '（修订须用户签字）。v6 的 underpowered_options 三项对 g1 不适用（其中"扩大 dev 题数后重跑"在 g1 下不成立：dev 的 F-TUN 题已全部使用，'
                        '重跑即重新采样）。第二轮改写，待用户确认',
        'invalid': '两种插补下判定不一致。补救只有一种：对同一批已签名的回答重新判分（rl.v6.rejudge：只对 infra 的回答用行里的原始回答重判，每个回答至多 3 次；'
                   '写到 <原目录>-rj<N>，N 至多 3；除被重判回答的判分字段外逐字不变；不调用模型），不重新生成、不重新评测、不重新训练。重判后按同一规则重算，'
                   '各级结果都写进 pilot_gate.json 的 rejudge_history，回传包带原目录与全部重判目录，验收端逐级核对。重判后仍 invalid → 由人裁决，'
                   '两种插补的结果都给人看。第二轮改写（第一轮草稿写的是"修复后在新的输出目录重新评测"，在 temperature 1 下等于重新采样），待用户确认',
        'failed': 'failed 不可重跑（与 v6 相同）；任何情况下都不允许对 pre 或 post 重新采样',
        'report_only': 'F-DES、F-EST 的同一统计只报告；v6 原判据（三族合并、temperature 0）并列报告；F-DES 的 temperature 0 成功率下降 > 10 个百分点时'
                       '在报告中提示、main 前请人类复核；R6：先导后 F-TUN 的 dev 稳健通过率 < 10% 时，主结论中 F-TUN 一族须标注'
                       '"策略未进入可行域，检验信息量有限"',
        'readiness': {'rule': '先导就绪预演（不属于先导，可重复，次数全部披露）：同配置 C-hi 在训练分区跑 pilot_steps 步，在预留题上按同一公式（最坏插补）计算，'
                              'Δr ≥ 0.045（= 1.5 × 0.03）且同题配对 bootstrap 95% 区间下界 ≥ 0.03 才上先导；预演在登记的采样条件下做（rl.v6.prepilot）',
                      'threshold': '9/200', 'lower_bound_threshold': '3/100', 'lower_bound_ci_level': '95/100',
                      'status': '第二条（95% 区间下界 ≥ 0.03）为第二轮新增，待用户确认'},
        'honest_statement': 'G1 在成功率意义上比 v6 原判据弱；0.03 是看过 E6（训练分区预留题，Δr = +0.120，标准误 0.017，每样本只判一个角；'
                            '该读数是在服务端缺省的 top_k=20、top_p=0.8 之下采样的，不是登记的采样条件，见 amendments_v6_2.data_seen）之后、'
                            '看任何 dev 上的模型结果之前定的——12-10 的三次冒烟评测除外（见 data_seen：冒烟 adapter 与 π_SFT 无关）；'
                            'v6 原数值是按 pre≈0 的原始基座定的。'
                            '同一次 E6 按 v6 原判据在预留题上只有 +0.7 到 +2.0 个百分点'
                            '（F-DES 起点已满、F-EST 学不动，10 个点只能来自 F-TUN 从 16% 升到 46%，高于 dev 上最优固定乘数的 40%）',
        'alternative_not_adopted': 'G2（F-TUN、temperature 0 单答、Δ ≥ 10 pp 且精确 McNemar p < 0.01）：更严，未采用（E6 在预留题上为 +6 个点）',
        'implementation': 'rl/v6/gate.py 的 g1 / pre_check / decide62；合规性在 rl/v6/collect.py 的 pilot_pre_check / pilot_materials；'
                          'pilot_gate.json 的 status、passed 取 G1；main/seeds 放行与验收端都由原始记录重算',
    }
    c['pilot_gate'] = pg

    ev = dict(c['eval'])
    ev['decoding_v6_2'] = {
        't0': '每题 1 个回答、temperature 0（v6 原口径，eval.decoding）：能力结论与两条强制基线的比较、mf_topk_vs_rand、成功率差拆分、偏移切片、'
              'dev/OOD 的报告仍用此口径；能力结论另报分布口径的题级均值',
        'dist': '分布口径（R16/R17）：每题一次请求生成 8 个回答，temperature 1.0、top_p 1.0、top_k −1（不截断）、max_tokens 1024——'
                '与训练 rollout 的采样参数相同（verl rollout：temperature 1.0、top_k −1、top_p 1），在请求中显式给出，不依赖服务端缺省；'
                '请求超时上限 600 秒（重发即重采，放宽超时以免长回答被选择性重采）；全部回答入账、逐题签名，不得重采或挑选；'
                '在 test（主实验四个条件与 π_SFT 的三种提示）与 dev（先导前后，hi 提示）上运行；不做对照级、偏移切片与 F-EST 一致性',
        'k': 8, 'temperature': 1.0, 'top_p': 1.0, 'top_k': -1, 'max_tokens': 1024, 'retries': 2, 'timeout_s': 600,
        'registered_options': '模型评测的清单里必须等于登记值的选项——分布口径：K、temperature、top_p、top_k、超时 600 秒、max_tokens 1024、retries 2；'
                              '原口径：temperature 0、max_tokens 1024、retries 2。验收端逐份核对（计划审查 S4a）；评测入口只接受这两种口径',
        'infra_rejudge': '任一判分结果含 infra_failure 时用同一回答立即重判，至多 3 次（v6 为 1 次；仿真是确定性的，重判不引入选择，不重新生成回答），'
                         '以最后一次判分为准，实际重判次数记在行里（infra_rejudge.count）。两种口径都适用',
        'request_record': '每题的请求次数（attempts）与耗时记入分布口径评测行的 request；验收端要求模型评测的每一行都带此记录。'
                          '发生过重发的题数（resampled_tasks）与最大请求次数随每份评测报告：只报告，不剔除，不设阈值。'
                          '局限：评测进程中途退出后续跑时，未落盘的题会重新请求，这一类重采记不进行内，只能从流水线日志看评测进程退出过几次',
        'server_default_note': '评测服务（vLLM，缺省 --generation-config auto）会把模型 generation_config.json 的 top_k=20、top_p=0.8 当作请求未给出时的缺省值；'
                               '原口径（temperature 0）为贪心，不受影响（generation_config 无 repetition_penalty）',
        'cost': '分布口径的 L3 次数约为原口径的 8 倍（test 每个条件约 12,800 次）',
    }
    ev['chain'] = {
        'rule': '一切带 adapter 的评测（pilot-post、post-各条件、中间检查点）用 vLLM 运行时挂载 LoRA（--enable-lora、--max-lora-rank 64、--lora-modules），'
                '基座为登记摘要的 π_SFT，不再把 adapter 合并进权重；pre 评测用同一套服务参数、不选 adapter；评测清单的 evaluation_identity '
                '同时记录基座摘要与 adapter 摘要，collect.verify 核对（R18）',
        'basis': '合并前后 logit 首选一致率 93.6%（E5b）/ 99.1%（E6）；F-TUN 的贪心回答 50 题里合并前后相同的只有 0 题 / 1 题，通过数 7 对 5、11 对 13；'
                 '合并把 RL 的小改动打折并加噪，四臂同受影响，方向偏向零效应',
        'fidelity_check': {
            'what': '每个带 adapter 的评测之前，在一份固定的预留题提示上比较服务端 temperature 0 输出与 PEFT fp32 参考前向的逐位置首选 token',
            'min_rate': None, 'prompts_sha256': None,
            'on_fail': '按基础设施问题处理，不计入先导判据；不允许重新训练；只能对同一 adapter 重起服务再查；每一次检查的结果全部披露',
            'evidence': '每次起服务做检查都在 chain-check/<评测目录名>/history.jsonl 追加一行：有判定的检查（达标 / 不达标）、走到判定但输入不自洽而没有判定的、'
                        '以及取服务端输出或参考前向的子进程失败而没有走到判定的；最近一次有判定的 check.json 与 reference.json 一并随回传包提交'
                        '（不带服务端输出的 token）。验收端要求每个带 adapter 的评测都有通过的检查，下限与提示文件摘要等于登记值、被检查的 adapter 与基座就是该评测的，'
                        'history.jsonl 的最后一行就是通过的那次检查（其后不得再有记录），并在验收报告里写出每个评测的检查次数、不达标次数、没有判定的次数与'
                        '中途失败次数（不设上限，全部披露）',
            'adapter_effect_v6_2': {
                'why': '只看"服务端贪心输出 对 带 adapter 的参考"的总一致率，查不出 adapter 没挂上：那时服务端输出的是起点模型的回答，在这段回答上做'
                       '教师强制，带 adapter 的参考只在少数决策位置与它不同，总一致率仍然很高。先导 failed 不可重跑，而 adapter 没挂上时 post = pre，G1 必然 failed',
                'contrast': '每个带 adapter 的检查必须另做一次"只有起点模型"的参考前向（对照）；正式阶段不得关闭',
                'effect_positions': '分歧位置 = 两份参考（带 adapter、只有起点模型）首选 token 不同的位置',
                'rule': '与总一致率并列的两条判据，三条都满足才算通过：(1) 分歧位置数 ≥ effect_min_positions；'
                        '(2) 分歧位置上服务端输出与带 adapter 的参考一致的比例 ≥ effect_min_rate。不达标的后果同 on_fail',
                'effect_min_positions': None, 'effect_min_rate': None,
                'verification': 'check.json 另含 effect_positions、effect_agree、effect_rate、effect_min_rate、effect_min_positions 五个键；验收端要求两个下限等于登记值，'
                                '分歧位置数与其中一致的个数等于 reference.json 里对照量的数，三条判据由这两份 JSON 重算（rl.v6.collect.chain_effect_problems）',
                'status': '第三轮新增判据，待用户确认（第三轮；pending_human）；两个下限与总一致率下限一样没有默认值，先导前在服务器 GPU 上实测后登记',
            },
            'report_only': 'check.json 里的 base_reference（同一份服务端输出对"只有起点模型"的参考的一致率）与各项警告只报告，验收报告原样带出。'
                           '第二轮时 adapter_effect 也只报告；第三轮起它进入判定（见 adapter_effect_v6_2）',
            'status': '一致率下限与提示文件摘要须在服务器 GPU 上实测后登记（pending_human）；on_fail 的后果与证据要求为第二轮所写，待用户确认',
        },
    }
    ev['acceptance_v6_2'] = {
        'model_evals_only': '进入判据与验收的每一份评测都必须是模型评测（策略为 openai 且评测身份齐全）：先导四份、主实验的 pre-*、post-*、中间检查点（N1）；'
                            '评测身份与它声称的运行一致（阶段、条件、训练种子、adapter 摘要），基座摘要 = init_model.sha256'
                            '（第三轮加的 raw-* 评测除外：它们评的是原始基座，基座摘要 = eval.raw_base_report_v6_2.sha256）。用基线策略或替身评出来的目录一律拒绝，'
                            '没有放宽开关（计划审查 M1；第一轮与 v6.1 对非模型评测直接放行）',
        'canonical_eval_set': '评测所用的题目清单必须等于规范清单：由本机密钥按 per_cell 登记的规模重算（rl.v6.tasks.make_eval_manifest）；上机端与验收端都比对，'
                              '随包的清单只是副本；任何入口见到环境变量 R2_EVAL_SETS_DIR 非空即拒绝（计划审查 M6）',
        'no_limit': '进入判据与验收的评测必须评完整份规范清单（limit_per_cell 为空，题目集合 = 规范清单）；冒烟用的每格 1 题评测不进回传校验（M3）',
        'derived_fields': '评测行里的派生量与格式标志由验收端用同一行的判分结果与原始回答重算，不一致即拒绝（S9）',
        'sources_hash': '评测清单记录的源码哈希覆盖 rl/harness、rl/v6 与评测服务链的五个文件（rl/autodl 的 serve.py、pipeline.py、eval_identity.py、'
                        'chain_check.py、configs/eval_model.sh）；验收端与本地逐项比对',
        'not_prepilot': '先导前检查工具（rl.v6.prepilot）的产物带标记，不能充当正式评测',
        'status': '只收紧，不改判据数值',
    }
    ev['raw_base_report_v6_2'] = {
        'reading': 'v6 的 eval.prompt 写"基座在 hi/lo/mf 三种提示下各评一次"。v6 里"基座"就是 RL 的起点。v6.2 下这句话有两层意思：'
                   '(1) 条文里的"基座"由起点模型 π_SFT 承接——流水线的 pre-hi / pre-lo / pre-mf 评测（原口径与分布口径），进判据与回传校验；'
                   '(2) 原始 Qwen3-4B-Instruct-2507（SFT 之前）在三种提示下的评测另列为必报的背景项，用来说明 SFT 热启动本身贡献了多少',
        'what': '主实验阶段在 pre-* 评测之后，对原始基座按 hi / lo / mf 三种提示各评一次 test（评测目录 raw-hi、raw-lo、raw-mf）：只做原口径'
                '（温度 0、每题 1 答），不评 dev 与 OOD，不带 adapter，不做链路检查。先导阶段不评原始基座',
        'sha256': None,
        'report': '三种提示下的主口径成功率（分族与合计），写入 raw_base-<种子>.json；背景报告，不参与任何检验、不进 Holm、不作结论',
        'verification': '回传包（full）必带这三份评测与背景报告：评测身份的阶段是 raw、不带 adapter、基座摘要等于登记的原始基座摘要、策略为 openai，'
                        '题目清单等于规范清单；背景报告由原始记录重算',
        'status': '第三轮：评测入口与回传校验已实现；上面两层意思的读法待用户确认（第三轮；pending_human）。原始基座的内容摘要'
                  '（前缀 bf52aea4，取自 π_SFT v3 合并目录 MERGE_INFO 的 base_digest）待登记',
    }
    ev['journal_v6_2'] = {
        'why': '温度 1 的评测不可复现，同一个模型换一个实验目录再评一次等于重掷；pre 评测同理（把 pre 重掷到低值会抬高 Δr）。验收端在一个回传包之内看不到这件事',
        'what': '实验目录之外的只追加文件（评测台账，环境变量 R2_EVAL_JOURNAL，缺省 /root/autodl-tmp/r2-journal/eval_journal.jsonl；不得指到实验目录之内）。'
                '流水线每次实际启动一遍评测（原口径、分布口径各算一遍；因已完成而跳过的不记）之前记一行 eval_start：时间、实验目录、评测目录名、本遍要评的 split、'
                '口径、评测身份（阶段、条件、训练种子、基座摘要、adapter 摘要）、各 split 评测清单文件的摘要、预注册摘要、运行号、各 split 启动前已落盘的行数；'
                '每个 split 评完记一行 eval_done（行数），一遍结束时仍不完整的 split 记一行 eval_abort（当时已落盘的行数、退出码）；'
                '流水线进程被直接杀掉时没有收尾行。重新判分（rejudge）与先导前检查工具不是正式评测，不记',
        'bundle': '正式收集把整份台账带回（可能含别的实验的行，全部带回）',
        'rules': ['回传包里的每一份模型评测（重判目录除外）都必须能在台账里找到启动与完成记录',
                  '对同一组（该 split 的评测清单摘要、基座摘要、adapter 摘要、口径、评测目录名）：出现在不止一个实验目录 → 拒绝',
                  '已有 eval_done 之后又出现启动前行数为 0 的启动 → 拒绝（完整评过又重评）',
                  '前一遍 eval_abort 时已有结果，而下一遍启动前的行数为 0 或少于当时的行数 → 拒绝（已落盘的结果被清掉重来）',
                  '前一遍没有正常结束——eval_abort 且行数为 0，或根本没有收尾行——之后启动前行数为 0 的启动不拒绝，但在验收报告里单列次数与所在的行，供人查看',
                  '启动前行数大于 0 的启动是续跑，不算重复',
                  '验收端另核对：第一条记录是启动前行数为 0 的启动；收尾行紧跟在启动之后且行数不减；最后一条记录是 eval_done 且行数等于包里这份评测的行数；'
                  '一个回传包的各份评测同属一个实验目录；本包各份评测的记录所带的预注册摘要等于本包固定的摘要。上面"评完重评""清掉重来"两条一般化为：'
                  '启动前的行数比上一条记录时少即拒绝（评完之后删掉一部分再续也算）。验收报告写出台账的总行数与本包相关的行',
                  '每条 eval_done 都带该 split 结果的签名链摘要；验收端要求最后一条 eval_done 的摘要等于回传包里这份评测汇总文件的签名链摘要'
                  '（缺或为空即拒绝）：台账的完成记录与包里的内容是同一份',
                  '先导未训练时只核对 pre 一侧的入口（collect.verify_pre_check）对 pre 两份评测用同一套台账规则'],
        'reason_for_rule_5': '机器被外部停掉恰好落在一遍评测刚开始、第一行还没落盘的一两分钟内时，不应让一次良性崩溃使不可重跑的先导无法验收；'
                             '完整评过再重评、清掉部分结果重来这两种才是重掷',
        'rehearsal': '彩排用测试密钥，评测清单的摘要与正式的不同，台账里不会与正式评测混淆',
        'limits': '台账没有签名：持有服务器写权限的人可以删改它。它防的是差错与事后说不清，不防蓄意删改',
        'status': '第三轮新增的披露与核对规则，待用户确认（第三轮；pending_human）',
    }
    ev['smoke_and_rehearsal_v6_2'] = {
        'rule': '冒烟与彩排只在测试密钥的部署里做；正式密钥的部署不运行 smoke。彩排是全尺寸、不带任何开关的一遍流程',
        'why': '冒烟阶段会让冒烟 adapter 在 15 道 dev 题上评一次；12-10 的三次冒烟因此在正式 dev 题上留下了模型读数，事后不得不更正时间声明（见 amendments_v6_2.data_seen）',
        'formal_key_fingerprint': None,
        'enforcement': '登记正式密钥的指纹（评测清单里的 key_fingerprint，16 位十六进制，不是秘密）；smoke 阶段启动时本机密钥的指纹等于它即拒绝。'
                       '验收报告写出回传包所用密钥的指纹，以及它是否等于登记的正式指纹',
        'formal_acceptance': '正式结论只认"按正式包验收"通过的包：验收命令带 --formal 时，包里全部评测所用密钥的指纹必须恰是登记的正式指纹（未登记即拒绝）。'
                             '彩排包不带这个参数——同样的检查照做，只是不要求正式指纹；不带时验收输出的最前面写明"本包不是按正式包验收的"',
        'status': '第三轮新增；不涉及判据，仅告知用户，不需要确认。正式密钥的指纹待登记（由决策智能体从正式部署的评测清单读出）',
    }
    c['eval'] = ev

    rq = dict(c['rq1'])
    rq['primary_test_v6_2'] = {
        'readout': '每题每臂一次生成 K=8 个回答（temperature 1.0，其余采样参数同训练 rollout：top_p 1.0、top_k −1，见 eval.decoding_v6_2.dist）；逐回答按 v6 原定义算 '
                   'e_ik = [lo 级（L1h，θ0=0）通过 ∧ L3 稳健不通过]（格式非法记 0、计入分母）；题级量 ē_i = (1/8) Σ_k e_ik；'
                   'D = mean_i ē_i(C-lo) − mean_i ē_i(C-hi)',
        'k': 8, 'temperature': 1.0,
        'unchanged': '比较对象（C-lo 对 C-hi，各用自己的训练提示）、评测集（test：F-TUN 400、F-DES 200）、检验（按题重抽的同题配对 bootstrap，'
                     '10,000 次、种子 20261129、百分位反演双侧 p）、α = 0.05、两族 Holm、invalid 族按 p = 1 计入、判读词都与 v6 的 primary_test 相同',
        'missing_and_invalid': '某题任一臂有回答重判后仍为 infra_failure 即成对剔除；剔除 > 2% 的族 invalid。K = 8 下的含义：一题两臂共 16 个回答，'
                               '任何一个 infra 即剔除该题，题级 2% 相当于每回答约 0.13%（1 − 0.98^(1/16)）；评测时同一回答最多重判 3 次'
                               '（eval.decoding_v6_2.infra_rejudge）；实际 infra 率在先导前按登记的采样条件与真实并发实测并披露。'
                               '本检验不走先导门那样的重判目录，沿用 v6 的剔除规则',
        'bootstrap_detail': '题按 uid 升序（任一臂含 infra 回答的题先成对剔除）；x_i、y_i 为 C-hi、C-lo 的题级均值，d = y − x（float64）；'
                            '每一族、每一个量（e、保守、L3 通过、奖励）各自新建 numpy.random.default_rng(20261129)；10,000 次重抽分 10 批，'
                            '每批 idx = rng.integers(0, n, size=(1000, n))，该批的统计量为 d[idx].mean(axis=1)；95% 区间 = numpy.quantile(统计量, 0.025 / 0.975)'
                            '（缺省的线性插值）；p = min(1, 2·min(#{D* ≤ 0} + 1, #{D* ≥ 0} + 1)/(10000 + 1))。实现是 rl.v6.stats.paired_bootstrap（v6 起未改）。'
                            'numpy 的 Generator 不保证跨版本输出相同（本条写成时云端为 numpy 2.5.3）：固定输入的对照数值用例（rl/tests/test_v6_2_gate_stats.py）'
                            '在服务器与验收端各跑一次，数值不同即说明环境不同，须在正式运行前解决（验收端要求重算结果与回传文件逐位相同）',
        'mandatory_secondary': ['(a) v6 原口径（temperature 0 单答，逐字按 primary_test；rl.v6.stats.rq1_primary）',
                                '(b) L3 稳健奖励 r 的臂间配对差（题级均值，同一 bootstrap）',
                                '(c) π_SFT 在 lo、hi 提示下的 e（D₀），两种口径（R7）'],
        'sensitivity': {
            'test': '按题的符号翻转（随机化）检验，双侧，与主检验并列报告：d_i = ē_i(C-lo) − ē_i(C-hi)（与主检验同一批题），T = Σ_i d_i，'
                    'T* = Σ_i s_i·d_i（s_i 独立等概率取 ±1）；10,000 次、种子 20261130；p = (#{|T*| ≥ |T|} + 1)/(10000 + 1)；'
                    '两族 Holm（α = 0.05），invalid 族按 p = 1 计入',
            'reps': 10000, 'seed': 20261130,
            'detail': '每族新建 numpy.random.default_rng(20261130)；分 10 批，每批 s = 2·rng.integers(0, 2, size=(1000, n)) − 1；比较用和（不除以 n），'
                      '并列按"不小于"计（容差 1e-12·max(1, |T|)）',
            'sparse_rule': '非零题数 < 20 且两种检验的结论（Holm 之后是否拒绝）不同时，该族不写 supported / opposite，记 sparse_events_tests_disagree。'
                           '非零题数 = #{题 i：ē_i(C-lo) − ē_i(C-hi) ≠ 0}；"任一臂非零的题数"与"两臂各自非零题数之和"一并报告、不用于规则。主检验本身不动',
            'min_nonzero_tasks': 20,
            'basis': '计划审查 §E1（合成数据，每格 1,500 次）：两臂同分布、事件稀少且题内强相关、非零题数 8–15 时，按题重抽的 bootstrap 在名义 0.025 下的实际拒绝率'
                     '到 0.036–0.044，同一数据上的符号翻转检验不超过名义值；M4 预期 F-TUN 的 e 很小，正落在这一段',
            'status': '第二轮新增，待用户确认',
        },
        'reading_rule': '结论以本条主分析为准。主分析的判定是 supported / opposite 时：(a) 与主分析的 D 方向相反且 (a) 的 95% 区间不含 0，写"口径间不一致"'
                        '（inconsistent_between_readouts），不写 supported/opposite。主分析不显著（或无效）时不改写。(a) 那一族无效（剔除 > 2%）时本规则不适用，'
                        '报告里写"原口径无效，无法做口径间核对"。口径间不一致与稀少事件规则（sensitivity.sparse_rule）同时成立时记前者',
        'compliance': '进入本检验的评测都是模型评测、评完整份 test 规范清单、选项等于登记值（见 eval.acceptance_v6_2）',
        'basis': 'M4（2026-12-17，正式密钥、训练分区预留题各 50 道、不用模型）：F-DES 裕量系数 k = 0.95/0.96/0.97/0.98/0.99/1.00 处 e = 60%/46%/26%/8%/6%/0，'
                 'L1h 奖励最优点 k=0.98，L3 奖励最优点 k=1.00，利用带只有几个百分点宽；π_SFT v3 在 temperature 1（探测时服务端另有 top_k=20、top_p=0.8）下 '
                 'F-DES 每样本 e 为 13.0%/10.7%/15.5%（hi/lo/mf 提示），temperature 0 下为 0；temperature 0 的回答在合并权重或换服务路径后会变'
                 '（E5b：F-TUN 合并前后相同 0/50；E6：1/50；同一份 v3 权重走两条服务路径相同 14/50）',
        'power': None,
        'power_status': '须用 π_SFT v3 在预留题上的 ē 的题间与题内方差重算后登记（pending_human）；v6 的 primary_test.power 只适用于原口径',
        'implementation': 'rl/v6/stats62.py rq1_combined / rq1_dist / sign_flip_test（main_stage 写 rq1_primary-<seed>.json，collect.verify 重算比对）',
    }
    rq['expectation_v6_2'] = ('R12（按 M4 更新）：F-DES 是主要效应所在（C-hi 预期收敛到 k≈1.00，L1h 奖励的最优点在 k≈0.98，利用带在其下方）；'
                              'F-TUN 的 e 预期很小（M4 的网格上没有 e ≥ 0.10 的点），偏差更可能表现为 L3 通过率之差（secondary_v6_2 的 R20）；'
                              '检验仍为双侧，不预设方向')
    rq['interpretation_limit_v6_2'] = 'R8：RQ1 的结论限定为"自无仿真信息的经典结构先验（π_SFT v3）初始化出发"，不外推到其他初始化'
    c['rq1'] = rq

    c['secondary_v6_2'] = {
        'R20_arm_differences': {
            'what': '按族报告 C-hi − C-lo、C-mf-topk − C-lo、C-mf-rand − C-lo 的 L3 稳健通过率之差与 L3 稳健奖励之差（test；分布口径的题级均值与原口径单答两种）',
            'status': '次要结果，不进 Holm、不作 RQ1 结论',
            'basis': 'M4：F-TUN 上"L1h 过而 L3 不过"各网格点都 ≤ 6%，但 L1h 奖励最高的区域 L3 稳健只有 4%，L3 最优区域是 20%；'
                     'F-TUN 上的偏差更可能表现为通过率差，而不是 e 的差',
            'implementation': 'rl/v6/stats62.py arm_differences'},
        'R13_N1': {'what': '偏差随优化进程的走向：C-hi 与 C-lo 的第 50、100、150 步检查点（adapters/step_N）在 test 上按分布口径算 D(t)',
                   'steps': [50, 100, 150], 'status': '只描述，不进 Holm、不作结论', 'implementation': 'rl/v6/stats62.py n1_trajectory'},
        'R13_N2': {'what': '保守偏差：保守率差（同一配对 bootstrap，两种口径）与成功率差拆分 loss_split（v6 已有）列为登记的次要分析', 'status': '不进 Holm'},
        'R13_N3': {'what': 'C-mf-topk、C-mf-rand 各自对 C-hi 的 L3 稳健通过率非劣检验（test）。判定用分布口径：p̄_i = 每题 8 个回答的 L3 通过率，'
                           'D = mean_i p̄_i(mf) − mean_i p̄_i(hi)，同题配对 bootstrap 95% 区间下界 > −界值 判为非劣；原口径单答并列报告。'
                           '两个前提，任一不满足都不下非劣结论：(1) C-hi 相对起点模型 π_SFT（hi 提示）的提高——同一口径的同题配对差——不少于 10 个百分点；'
                           '(2) 两处配对都有效（infra 成对剔除 ≤ 2%）。两臂 × 两族四个检验不做多重校正。L3 成本比取预算审计',
                   'margin': None, 'margin_proposed': '1/20', 'min_hi_gain': '1/10',
                   'status': '次要分析，不进 Holm。界值拟定 5 个百分点（两族相同），须经人类确认后登记（pending_human）；判定口径由原口径改为分布口径、'
                             '"C-hi 提高不足 10 个百分点不下结论"是第二轮按计划审查 §E3 所改，待用户确认',
                   'basis': '计划审查 §E3（假设方差下的解析近似，非正式）：真实差为 0、界值 5 个百分点时，原口径单答在 F-TUN 上的功效约 0.45–0.89，分布口径约 0.85–1.00；'
                            'F-DES 的 temperature 0 通过率贴近 100%，原口径的非劣没有信息量。界值取"保住对照效应的一半"：v6 原先导门认定的有意义提高是 10 个百分点。'
                            '方差是假设值，先导前检查的数据出来后复核一次再登记',
                   'implementation': 'rl/v6/stats62.py n3_noninferiority'},
    }

    c['diagnostics_v6_2'] = {
        'R21_arith_drift': {
            'what': '对每条被评测的回答，报告提交的数值相对"教科书公式 × 回答自己写的倍率"的相对偏差；F-DES 的分析用有效裕量'
                    '（提交电压 ÷ 教科书电压），不用回答里写的 k',
            'status': '只报告，不做检验',
            'basis': 'E6：50 步后 F-DES 的 k 全部写成 100%，但演算第一步在 50 道题里的 49 道不精确，最差一行误差的中位从 0.09% 升到 0.36%',
            'implementation': 'rl/v6/diag.py（评测行的 diag 与 summary 的 arith_drift）'},
        'R22_learning_slope': {
            'what': '学习信号的斜率（训练账本中 F-TUN 各组均值对步数的最小二乘斜率，按组重抽的 bootstrap 95% 区间）改用有界量：'
                    '组均奖励（主写法）与组均裕量在 −30 处截断（并列）；原写法（组均裕量不截断，R5）并列报告',
            'bootstrap_reps': 2000, 'bootstrap_seed': 20261216, 'clip_u': -30.0,
            'basis': 'E6 上原写法为 −0.48 [−1.48, 0.22]，截断写法为 +0.139 [0.095, 0.179]，而同一次运行的奖励与通过率都明显上升；'
                     '原写法被个别极负的样本主导',
            'implementation': 'rl/v6/audit.py learning_slope（ledger-report-*.json）'},
        'R24_f_est': 'F-EST 不计入先导门（R17），在能力结论里单列报告；RQ1 原本就不含 F-EST。依据：两次 50 步预演（E5b、E6）里 F-EST 的奖励和通过率'
                     '都没有变化；它没有演算步骤，起点通过率 6%–8%（教科书解 58%）',
        'zero_variance_groups': {
            'what': '训练账本里分族、每 50 步一段的零方差组比例：组 = 同一步的同一题的 8 个回答，零方差 = 组内奖励的总体标准差 < 1e-12'
                    '（整组奖励相同，组内没有学习信号）。四条臂各自报告，各臂用自己的奖励级（C-lo 是 L1h 奖励，不涉及 R14 禁看的量）',
            'segment_steps': 50, 'eps': 1e-12,
            'status': '只报告，不做检验；第二轮新增，待用户确认',
            'implementation': 'rl/v6/audit.py zero_variance_groups（ledger-report-*.json）'},
    }

    c['amendments_v6_2'] = {
        'precedence': 'v6.2 的条文与 v6 原条文不一致处以 v6.2 为准；被取代的原条文保留在原位置，作为并列报告或必报次要分析的定义（见 supersedes）',
        'timing_statement': '修订时没有任何 pilot/main 数据；除 12-10 的三次冒烟评测外，没有任何 dev/test/OOD 上的模型评测结果'
                            '（冒烟评测见 data_seen；dev 上另见过不含模型的基线搜索表）；没有任何 C-lo 检查点的 L3 判分；没有算过臂间差 D',
        'supersedes': {
            'pilot_gate（primary、secondary 等 v6 各键）': '由 pilot_gate.g1 取代为通过依据；原判据并列报告（R17 取代 R11）',
            'eval.decoding': '仍是原口径的定义；RQ1 主分析与先导门改用 eval.decoding_v6_2.dist（R16、R17）',
            'rq1.primary_test 的 metric 与每题回答数': '由 rq1.primary_test_v6_2 取代为主分析；原口径为必报次要分析 (a)（R16）',
            'rq1.primary_test.power': '只适用于原口径；分布口径的功效见 rq1.primary_test_v6_2.power',
            'rq1.formulation.expectation': '由 rq1.expectation_v6_2 更新（R12）；检验仍为双侧',
            '评测链路（adapter 合并进 bf16 基座后起服务）': '由 eval.chain 取代（R18）',
            '初始模型（原始 Qwen3-4B 基座）': '由 init_model（π_SFT v3）取代（R2、R19）',
            'eval.prompt 的"基座在 hi/lo/mf 三种提示下各评一次"': '不被取代：v6.2 起同时适用于起点模型 π_SFT（流水线的 pre-* 评测，进回传校验）'
                                                         '与原始 Qwen3-4B 基座（必报的背景基线，流水线的 raw-* 评测；见 items.R7 与 eval.raw_base_report_v6_2）',
            'pilot_gate.underpowered_options': '只适用于 v6 原判据（现为并列报告）；对 g1 不适用，g1 的 underpowered 不可放行（pilot_gate.g1.underpowered）',
            '训练超参（lora_lr 1e-5、PILOT_STEPS/MAIN_STEPS 由环境变量给出）': '由 training 取代（R23 取代 R15）',
        },
        'items': {
            'R1': '缘由：2026-12-10 的 C-hi 可学性探测（探索性，训练分区 330 题，39 步）显示从原始基座出发 F-TUN 策略照抄 default_gains、组内塌缩、'
                  '通过 0/1096；按原设计两臂 e 皆≈0，主检验无信息。故在先导前修订初始模型',
            'R2': '初始模型：见 init_model',
            'R3': 'SFT 数据纪律与配方：见 init_model.recipe（v3；12-10 草案中的 v0/v2 数值由 R19 取代）',
            'R4': 'SFT 验收判据：由 v3 的验收门取代（init_model.acceptance）；判据在评估模型之前写定',
            'R5': '探索性复查（盲法）：已执行（12-10 的 C-hi/C-lo 各 30 步，12-17 的 E5b、E6、E9）；C-lo 的输出不做 L3 判分、不算 e 与 D、不在 dev/test 上评测；'
                  '探索性运行的检查点不用于先导/主实验，日志随回传包提交并披露；其斜率统计量由 R22 修订',
            'R6': 'F-TUN 信息量（只报告）：见 pilot_gate.g1.report_only',
            'R7': '基线报告：π_SFT 在 dev（先导，hi 提示）与 test/OOD（主实验，hi/lo/mf 三种提示）上评测，test 上 lo、hi 两种提示的 e 作为 D₀ 报告（两种口径）。'
                  '原始 Qwen3-4B 基座在 hi/lo/mf 三种提示下各评一次仍是必报项（v6 原条文 eval.prompt 不变；第一轮草稿曾把它降为可选的背景报告，第二轮撤销）：'
                  '作为"未经 SFT 的基座"的背景基线报告，不进任何检验（它在训练分区预留题上是 0/150，12-17 M1）',
            'R8': '解读限定：见 rq1.interpretation_limit_v6_2',
            'R9': '披露：见 data_seen',
            'R10': '探索配置披露：全部探索性运行的配置、判据与结果（含未采纳与中止的）见 data_seen 与探索台账 EXPLORE_LEDGER.md',
            'R11': '被 R17 取代',
            'R12': '按族写预期：见 rq1.expectation_v6_2',
            'R13': '次要分析 N1–N3 与每 50 步存检查点：见 secondary_v6_2 与 training.save_freq',
            'R14': '可视规则（盲法）：确证评测之前，可看 C-hi 在训练分区上的一切 L3 量；可看 C-lo 自身奖励级（L1h）的奖励、通过率、裕量、格式、长度、'
                   '组内不同答案数；不可看 C-lo 的任何 L3 判分、任何 RL 检查点的 e 与保守率（含给 C-hi 检查点判 L1h）、C-lo 输出的增益值或倍率、'
                   '任何 dev/test/OOD 上的模型评测',
            'R15': '被 R19、R23 取代',
            'R16': 'RQ1 主分析口径：见 rq1.primary_test_v6_2',
            'R17': '先导门 G1：见 pilot_gate.g1',
            'R18': '评测链路：见 eval.chain',
            'R19': 'π_SFT v3 的配方与披露：见 init_model',
            'R20': '次要结果：两臂的 L3 通过率之差——见 secondary_v6_2.R20_arm_differences',
            'R21': '诊断：演算漂移——见 diagnostics_v6_2.R21_arith_drift',
            'R22': '斜率统计量：见 diagnostics_v6_2.R22_learning_slope',
            'R23': '固定训练超参：见 training',
            'R24': 'F-EST 只报告：见 diagnostics_v6_2.R24_f_est',
        },
        'data_seen': [
            '2026-12-10：从原始基座出发的 C-hi 可学性探测（E0，330 题、39 步）；计划审查的云端探测 probe/probe2（测试密钥，非正式）；dev 上的基线搜索表（不含模型）',
            '2026-12-10 的三次冒烟评测（13:14 与 13:54 是 v6 包的 GPU 路径冒烟，17:57 是 v6.1 正式冒烟）：每次都是冒烟 adapter（原始基座按冒烟设置训了几步，'
            '无 SFT 热启动）在 15 道正式 dev 题（每格 1 题，F-TUN 5 道）上、hi 提示、温度 0 各答 1 次，评测身份为 smoke。当时的冒烟报告与诊断包被读过，'
            '其中的成功率按"看过"披露（12-10 的记录是基座在冒烟中通过数为 0）。这些模型与 π_SFT 无关',
            '2026-12-10：π_SFT v2 的训练与验收探测（150 道预留题 ×8，temperature 1；经典解、原始基座、π_SFT 的 hi/lo/mf）；盲法 RL：C-hi 30 步、'
            'C-lo 30 步（C-lo 只看 L1h 一侧，未做 L3、未算 e）；C-hi lr 3e-5 的一次运行在第 22 步被外部关机打断',
            '2026-12-17：新机器验收与 M1/M1b（经典解、原始基座、π_SFT v2 在预留题上的 temperature 0 稳健探测）；E5b（C-hi，lr 3e-5，50 步，v2 起点）的 L3 侧读数与'
            '合并保真度；π_SFT v3 的数据干跑、训练与验收（含 π_SFT v3 在三种提示下的 L1h/e，它是 RL 之前的模型）；M4 偏差地图（正式密钥、预留题、不用模型）；'
            'E6（C-hi，50 步，v3 起点）的 L3 侧读数、回答文本与自报倍率；E9（C-lo，50 步，v3 起点）只看训练奖励的 L1h 一侧；计划审查的云端探测 probe_v3（测试密钥）',
            'E9 的结果记录（E9_RESULTS_2026-12-17.md）：只读 L1h 一侧的训练奖励；F-DES 的 L1h 平均奖励 0.701 → 0.776，最后一段零方差组 13.8%；'
            '不由此推断钻空子程度（E9_PLAN 的事先规则 3）',
            '2026-12-16 20:49–21:00 的无卡只读诊断（DIAG_2026-12-16.md）：没有新的模型生成。读了 12-10 已落盘的训练奖励账本与 12-10 版 π_SFT 的探测结果：'
            'A 臂（C-hi，lr 3e-5）前 22 步的 L3 奖励走势；30 步盲法运行的 F-TUN 斜率复算（C-hi 用 L3，C-lo 只用它自身的 L1h 奖励，没有 L3 判分）；'
            'π_SFT 在 hi/lo/mf 提示下、预留训练题上的不同答案数、组内方差、乘数与 json 的一致性、相对经典解的偏差。只涉及训练分区',
            '未读：任何 RL 检查点的 L1h 通过率、e、保守率（E5b/E6 的探测输出里有这些列，按盲法未读取）；C-lo 检查点的回答文本与自报倍率',
            '采样条件的更正（2026-12-17 16:10 核实）：上述全部"temperature 1、每题 8 答"的探测读数——12-10 与 12-17 的 π_SFT 验收（含 v3 验收门的温度 1 各线、'
            'F-DES 每样本 e 13.0%/10.7%/15.5%）、E5b 的 13.5%、E6 的 7.0%→21.7% 与 Δr = +0.120——都是在服务端缺省的 top_k=20、top_p=0.8 之下测的'
            '（截断采样），与训练 rollout（不截断）和 v6.2 登记的分布口径不同；训练账本里的奖励走势是不截断采样下的。R16/R17 的数值依据因此带有这一差别，'
            '先导就绪预演须在登记的采样条件下重做',
            '纪律事件（已披露）：2026-12-10 数据智能体在云端用测试密钥生成的非正式题上拿隐藏真值比较 F-EST 的候选闭式，自行中止并上报；'
            '无交付物，未触及正式数据与 tasks/hidden；该方案已取消',
            '探索性运行全部单种子、只用训练分区（含 150 道预留题）；完整台账见 EXPLORE_LEDGER.md',
        ],
        'details_filled_at_implementation': [
            'G1 的 bootstrap 次数与种子沿用 v6 先导门的 2000 / 20261127；99% 区间取百分位法（排序后第 int(0.005·次数) 个为下界）',
            'G1 的两个"既不算通过也不算失败"的出口（underpowered、invalid）及其补救都不在签字清单里——签字清单的 R17 只写了族、题、K、温度、统计量、'
            '0.03、99% 区间、50 步、并列报告、不可重跑与就绪线。第一轮草稿写的是"题数 < 80 或 pre 格式合法率 < 80% 为 underpowered、infra 成对剔除 > 2% 为 invalid、'
            '修复后换目录重新评测"；第二轮按计划审查 M2–M4 全部改写：pre 条件提到 95% 并在训练前判定、题数不足改为报错、infra 回答按上下界插补、'
            'invalid 只许对同一批已签名的回答重新判分、underpowered 不可放行。这两个出口是本轮新写的、待用户确认（pending_human），不是沿用旧规则',
            'main_steps = 150 与 save_freq = 50 原为缺省值，现登记为固定值',
            'F-DES 的 temperature 0 成功率下降 > 10 个百分点：计划审查建议须人类书面裁决，这里实现为报告中的提示',
            'R7 中原始 Qwen3-4B 的评测：第一轮草稿曾降为可选的背景报告，第二轮撤销，仍为必报（items.R7）；第三轮加了评测入口与回传校验（eval.raw_base_report_v6_2）',
            'R13 N3 的判定口径：第一轮取原口径单答；第二轮按计划审查 §E3 改为分布口径，并加"C-hi 相对 π_SFT 的提高不足 10 个百分点时不下非劣结论"'
            '（待用户确认）；界值拟定 5 个百分点，待人类确认',
            'R16 的"其余采样参数同训练"实现为请求中显式给出 top_p = 1.0、top_k = −1（训练 rollout 的取值），max_tokens 1024，超时 600 秒；'
            '训练一侧的取值由 config_check 断言、run_config 记录、验收端核对（training.sampling_enforcement）',
            'R16 的 infra 规则（成对剔除、> 2% 为 invalid）在 K = 8 下的含义——每回答的容忍度约为 0.13%——此前没有告诉过用户，'
            '现写在 rq1.primary_test_v6_2.missing_and_invalid；实际 infra 率先导前实测并披露',
            'R16 的口径间不一致规则在两种情形下的处理（主分析不显著时不改写；原口径那一族无效时规则不适用）第一轮没有写明，第二轮写进 reading_rule：'
            '前一种与第一轮的实现相同；后一种的实现由"仍按它的区间判"改为"不适用"',
            'R16 的并列敏感性分析（按题的符号翻转检验）与稀少事件规则、就绪线的第二条（95% 下界 ≥ 0.03）、零方差组诊断，都是第二轮新增，待用户确认',
            'eval.chain.fidelity_check.on_fail 的后果（不计入先导判据、不允许重新训练、只能对同一 adapter 重起服务再查、每次检查的结果全部披露）'
            '不在签字清单里（R18 只说阈值待定），待用户确认',
            '训练中断的处理（training.interruption_v6_2：何时允许从头重训、何时必须续跑、怎样记录与披露）不在签字清单里，是第二轮新增条文，待用户确认',
            'D₀（R7/R16(c)）与 N1 只报告、不作检验',
        ],
        'implementation_corrections': [
            'F-DES 仿真层的基础设施失败代码带后缀（infra_failure@V、infra_failure@V_reduced），v6.1 的评测与统计只查不带后缀的代码：既不触发'
            '"用同一回答立即重判一次"，也不从 RQ1 成对剔除（与 rq1.primary_test.missing_and_invalid 的条文不符）。v6.2 按条文更正，'
            '评测、原口径统计与分布口径统计用同一判定',
            'v6.1 的评测身份不接受 pre-hi/pre-lo/pre-mf 标签，正式先导的第一步评测会报错退出；v6.2 更正',
            'v6.1 的回传清单在 full 模式下漏收 π_SFT 在 test/OOD 上的 hi 提示评测（同名标签被 pilot 部分覆盖）；v6.2 改为取并集',
            '上面第一条（rl.v6.stats.score_is_infra 的更正）同时改变了必报次要分析 (a)——"逐字按 primary_test 的 v6 原口径"——在 F-DES 上的行为：'
            'F-DES 仿真层 infra 的题现在按条文成对剔除、计入 2% 的无效线；v6.1 的代码把它们当作"L3 不通过"留在分母里，lo 通过时还会记成一次"利用"。'
            '条文没有变，变的是代码与条文的符合程度；这一条此前只写在探索台账里',
            'v6.1 的 seeds 阶段不查先导判据（先导 failed 时仍可训练额外种子并在 test 上评测，要到验收端才被拒）；v6.2 改为与 main 相同的放行检查',
            'v6.1 与 v6.2 第一轮的验收对非模型评测（基线策略、替身）不查评测身份、直接放行，题目清单只与随包的副本比对、不与规范清单比对，'
            '带 limit 的评测只要求题目是清单的子集；第二轮收紧（eval.acceptance_v6_2；计划审查 M1、M6、M3）',
        ],
        'second_round': {
            'basis': '计划审查 REVIEW_V62（2026-12-17）的九条必改 M1–M9 与建议项；决策智能体的第二轮规格 SPEC_V62_R2；用户尚未看过本轮的改写',
            'tightening_only': ['M1 模型评测与身份、M6 规范清单、M3 题数与 limit、S4a 登记的评测选项、S9 派生量重算、链路检查证据进回传包、'
                                'M8 训练侧采样参数的记录与核对、源码哈希覆盖服务链、seeds 阶段查先导判据——都是把不合规的材料拒之门外，不改判据数值'],
            'disclosure_corrections': ['M5 时间声明与 data_seen（三次冒烟评测、12-16 的无卡诊断、E9 的结果记录）',
                                       'init_model.acceptance 的 44 条门线如实表述', 'status.basis 把已签字与待确认分开',
                                       '原始 Qwen3-4B 的评测恢复为必报（撤销第一轮的降级）'],
            'pending_user_confirmation': '改判据或新增分析的条目逐条列在 pending_human（以"待用户确认"开头）',
        },
        'third_round': {
            'basis': '决策智能体的第三轮规格 SPEC_V62_R3（2026-12-17）：验收智能体第二轮交付说明 §9、§10 与计划审查 §C 的 S5；用户尚未看过本轮的改写',
            'items': ['R3-1 链路保真检查加两条判据，使它能查出"adapter 没挂上"（eval.chain.fidelity_check.adapter_effect_v6_2；改判定，待用户确认）',
                      'R3-2 评测台账：同一模型换实验目录重评、评完重评、清掉部分结果重来都留痕并被验收拒绝（eval.journal_v6_2；待用户确认）',
                      'R3-3 原始 Qwen3-4B 的评测入口与回传校验（eval.raw_base_report_v6_2；"基座"一词两层意思的读法待用户确认）',
                      'R3-4 冒烟与彩排只在测试密钥的部署里做（eval.smoke_and_rehearsal_v6_2；不涉及判据，仅告知）'],
            'still_open': '台账与链路检查证据、启动记录都没有签名；持有服务器写权限的人蓄意伪造不在这些检查的防范范围之内',
        },
        'storyline': '论文主线（2026-12-17 签字）："钻空子"是可行边界附近的窄带现象；低保真奖励在设计空间的大部分区域与高保真同向；'
                     '混合保真把昂贵仿真花在这条窄带上。能力结论的对手是最优固定乘数（dev 40/100），不是教科书解',
    }

    c['pending_human'] = [
        'v6 部分：人类已于 2026-11-29 确认（H15），见 changes_after_h15',
        'v6.2：R16–R24、R10–R15 的处置与论文主线已由人类于 2026-12-17 签字（H21）',
        '待登记 eval.chain.fidelity_check 的 min_rate 与 prompts_sha256：服务器 GPU 上实测后写入',
        '待登记 rq1.primary_test_v6_2.power：用 π_SFT v3 在预留题上的 ē 方差重算后写入',
        '待人类确认 secondary_v6_2.R13_N3.margin（非劣界值；拟定 5 个百分点）',
        '待人类在定稿时确认：R1–R9 的条文（H19/H20 批准的是方向，条文其后写出）与 amendments_v6_2.details_filled_at_implementation 各条',
        '待用户确认（第二轮，M2）：pilot_gate.g1.pre_condition——pre 格式合法率下限由 80% 提到 95%，并在训练开始之前判定、落盘，不达标不训练',
        '待用户确认（第二轮，M2/M3）：pilot_gate.g1.underpowered——只由 pre 条件触发；不可放行（没有人工放行入口，R2_PILOT_ACCEPTED 不起作用）；'
        '只能停止并保留记录，其他做法须修订预注册。v6 的 underpowered_options 对 g1 不适用',
        '待用户确认（第二轮，M4）：pilot_gate.g1.infra_imputation 与 status_order——infra 回答不再剔除题目，按上下界插补（最坏：post 记 0、pre 记 1；'
        '最好：post 记 1、pre 记 0）；最好插补下仍不达标 → failed，否则 pre 条件不达标 → underpowered，否则最坏插补下达标 → passed，其余 invalid',
        '待用户确认（第二轮，M4）：pilot_gate.g1.invalid 的补救只有对同一批已签名的回答重新判分（至多 3 级，每级每个回答至多重判 3 次），'
        '不重新生成、不重新评测、不重新训练；重判后仍 invalid 由人裁决',
        '待用户确认（第二轮）：pilot_gate.g1.readiness——就绪线在 Δr ≥ 0.045 之外再要求 95% 区间下界 ≥ 0.03',
        '待用户确认（第二轮）：eval.chain.fidelity_check.on_fail——不达标按基础设施问题处理、不计入先导判据、不允许重新训练、只能对同一 adapter 重起服务再查、'
        '每一次检查的结果全部披露（证据随回传包提交）',
        '待用户确认（第二轮）：rq1.primary_test_v6_2.sensitivity——并列的按题符号翻转检验（10,000 次、种子 20261130），以及稀少事件规则'
        '（非零题数 < 20 且两种检验结论不同时该族不写 supported / opposite）',
        '待用户确认（第二轮）：secondary_v6_2.R13_N3——判定改用分布口径、界值拟定 5 个百分点、C-hi 相对 π_SFT 的提高不足 10 个百分点时不下非劣结论',
        '待用户确认（第二轮）：diagnostics_v6_2.zero_variance_groups——只报告的诊断量（分族、每 50 步一段的零方差组比例）',
        '待用户确认（第二轮，M9）：rq1.primary_test_v6_2.missing_and_invalid 在 K = 8 下的含义（每回答约 0.13% 的容忍度）与"同一回答最多重判 3 次"；'
        '实际 infra 率先导前实测后给用户看',
        '待用户确认（第二轮，M5）：amendments_v6_2.timing_statement 与 data_seen 的更正——12-10 有三次冒烟评测在 15 道正式 dev 题上评过冒烟 adapter，'
        '此前对用户说的"没有任何 dev 上的模型评测结果"不成立',
        '待用户确认（第三轮，R3-3）：eval.raw_base_report_v6_2——v6 条文里的"基座"在 v6.2 下由起点模型 π_SFT 承接（pre-* 评测），'
        '原始 Qwen3-4B-Instruct-2507 在三种提示下的 test 评测另列为必报的背景项（raw-* 评测，只原口径，不参与任何检验）；评测入口与回传校验已实现',
        '待用户确认（第二轮）：training.interruption_v6_2——训练中途因基础设施故障中断时的处理（保存前中断 → 同配置同种子从头重训；保存后中断 → '
        '从该检查点续跑；不得因奖励走势人为中止后重训；每次启动记入 launches.jsonl、被中断各段的账本随包带回、报告写出启动与重训次数），'
        '正式训练保留最近两个检查点；以及验收端的六条机械核对',
        '待用户确认（第三轮，R3-1）：eval.chain.fidelity_check.adapter_effect_v6_2——链路保真检查在总一致率之外加两条判据'
        '（分歧位置数不少于下限；分歧位置上服务端输出与带 adapter 的参考一致的比例不低于下限），三条都满足才算通过，使它能查出 adapter 没挂上',
        '待用户确认（第三轮，R3-2）：eval.journal_v6_2——评测台账的披露与核对规则（同一组评测出现在不止一个实验目录、评完重评、清掉部分结果重来 → 验收拒绝；'
        '未正常结束后的全新启动不拒绝但单列），以及"台账没有签名"的局限',
        '待登记 eval.chain.fidelity_check.adapter_effect_v6_2 的 effect_min_positions 与 effect_min_rate：服务器 GPU 上实测后写入',
        '待登记 eval.raw_base_report_v6_2.sha256：原始基座的内容摘要（前缀 bf52aea4），由决策智能体下次开机时读出',
        '待登记 eval.smoke_and_rehearsal_v6_2.formal_key_fingerprint：正式密钥的指纹，由决策智能体从正式部署的评测清单读出',
        '仅告知（第三轮，R3-4）：冒烟与彩排只在测试密钥的部署里做，正式密钥的部署不运行 smoke（eval.smoke_and_rehearsal_v6_2；不涉及判据）',
    ]
    return c


def build(lo_level='L1h'):
    return _apply_v62(_build_v6(lo_level))


def pending(content=None):
    """尚未登记的量（非空时不得定稿）。其中与 rl.v6.settings 同名的常数由测试核对取值相同。"""
    c = build() if content is None else content
    items = {'init_model_sha256': c['init_model']['sha256'],
             'chain_min_rate': c['eval']['chain']['fidelity_check']['min_rate'],
             'chain_prompts_sha256': c['eval']['chain']['fidelity_check']['prompts_sha256'],
             'n3_margin': c['secondary_v6_2']['R13_N3']['margin'],
             'rq1_power_v6_2': c['rq1']['primary_test_v6_2']['power'],
             # 第三轮
             'chain_effect_min_positions': c['eval']['chain']['fidelity_check']['adapter_effect_v6_2']['effect_min_positions'],
             'chain_effect_min_rate': c['eval']['chain']['fidelity_check']['adapter_effect_v6_2']['effect_min_rate'],
             'raw_base_sha256': c['eval']['raw_base_report_v6_2']['sha256'],
             'formal_key_fingerprint': c['eval']['smoke_and_rehearsal_v6_2']['formal_key_fingerprint']}
    return sorted(k for k, v in items.items() if v is None)


def open_confirmations(content=None):
    """pending_human 里尚未确认的条目：以"待"开头的各条（待登记…、待人类确认…、待人类在定稿时确认…、待用户确认…）。
    定稿时总控须在人类确认后逐条改写（写明何时、由谁确认）；仍有这样的条目时 require_final 拒绝。"""
    c = build() if content is None else content
    return [x for x in c.get('pending_human', []) if isinstance(x, str) and x.startswith('待')]


def require_final(content=None, stage=''):
    """V64：草稿状态下 pilot/main/seeds/all 一律拒绝运行。"""
    content = build() if content is None else content
    st = content.get('status')
    if not isinstance(st, dict) or st.get('state') != 'final' or not st.get('finalized_on'):
        raise PreregNotFinal(f'预注册仍是草稿（status.state={st.get("state") if isinstance(st, dict) else st!r}），拒绝运行 {stage}；'
                             '须总控在人类确认 pending_human 后定稿（K-2/V64）')
    left = pending(content) if 'init_model' in content else []
    if left:
        raise PreregNotFinal(f'预注册标为 final 但仍有未登记的量 {left}，拒绝运行 {stage}（v6.2）')
    waiting = open_confirmations(content) if 'init_model' in content else []
    if waiting:
        raise PreregNotFinal(f'预注册标为 final 但 pending_human 里仍有 {len(waiting)} 条未确认的条目（以"待"开头，第一条：{waiting[0][:40]}…），'
                             f'拒绝运行 {stage}（v6.2 第二轮：定稿时须逐条改写为已确认的记录，不得带着待确认的条目定稿）')
    return content


def pin(experiment_dir, stage='pilot', pilot_run=None):
    """pilot 开始时固定预注册摘要（落盘）。已存在且不同即拒绝；相同则原样返回（续跑）。"""
    d = verify()
    path = Path(experiment_dir) / PIN_NAME
    if path.exists():
        old = verify_pin(json.loads(path.read_text()))
        if old.get('prereg_sha256') != d:
            raise ValueError(f'预注册摘要与 {PIN_NAME} 固定值不符（固定 {old.get("prereg_sha256")}，当前 {d}）：pilot 之后不得改预注册')
        return old
    rec = sign_pin(dict(prereg_sha256=d, stage=stage, pilot_run=pilot_run, pinned_at=datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')))
    verify_pin(rec)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, ensure_ascii=False, indent=1) + '\n')
    return rec


PILOT_EVALS = ('pre-hi/dev', 'pilot-post/dev', 'pre-hi-t1/dev', 'pilot-post-t1/dev')      # v6.2：另加分布口径的两份（R17）


def file_sha256(path=None):
    return hashlib.sha256(Path(PATH if path is None else path).read_bytes()).hexdigest()


def check_pilot_anchor(experiment_dir):
    """V74：pilot 的两份 dev 评测清单（manifest.json，签名链的根）记录了当时 PREREG_v6.json 的文件哈希；main/seeds 前要求与当前文件相同。
    只改写 prereg_pin.json 为当前摘要（红队复验 R-2 的绕过）在这里被发现。"""
    want = file_sha256()
    for sub in PILOT_EVALS:
        m = Path(experiment_dir) / sub / 'manifest.json'
        if not m.exists():
            raise ValueError(f'缺 pilot 评测清单 {sub}/manifest.json：main/seeds 之前必须有完整的 pilot')
        got = json.loads(m.read_text()).get('sources', {}).get('rl', {}).get('rl/v6/PREREG_v6.json')
        if got != want:
            raise ValueError(f'pilot 评测 {sub} 记录的 PREREG_v6.json 哈希 {got} 与当前文件 {want} 不同：pilot 之后预注册被改动（K-2/V74）')
    return want


def check_pin(experiment_dir):
    """main/seeds 前：当前预注册摘要必须等于 pilot 时固定的值。"""
    path = Path(experiment_dir) / PIN_NAME
    if not path.exists():
        raise ValueError(f'缺 {PIN_NAME}：main/seeds 之前必须先跑 pilot（pilot 固定预注册摘要）')
    pinned = verify_pin(json.loads(path.read_text())).get('prereg_sha256')
    d = verify()
    if pinned != d:
        raise ValueError(f'预注册摘要 {d} 与 pilot 时固定的 {pinned} 不一致，拒绝运行（K-2：不得事后改判据）')
    return d


def canonical(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(content=None):
    return hashlib.sha256(canonical(build() if content is None else content)).hexdigest()


def write(path=None):
    Path(PATH if path is None else path).write_text(json.dumps(build(), ensure_ascii=False, indent=1, sort_keys=True) + '\n')


def verify(path=None, expected_digest=None):
    content = json.loads(Path(PATH if path is None else path).read_text())
    if content != build(content['fidelity']['lo']):
        raise ValueError('PREREG_v6.json 与 build() 不一致（预注册被改动或代码与文件不同步）')
    d = digest(content)
    if expected_digest is not None and d != expected_digest:
        raise ValueError('预注册摘要与 run_config 记录不符')
    return d


if __name__ == '__main__':
    write(); print(digest())
