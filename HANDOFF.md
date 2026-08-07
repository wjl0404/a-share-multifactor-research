# A-Share Multi-Factor Research Handoff

更新日期：2026-08-07

## 当前状态

本项目是从 `us-equity-multifactor-research` 派生思路后新建的 A 股策略研究原型。它保留了原项目的配置驱动、因子计算、市场覆盖、组合构建、回测输出和 walk-forward 评估结构，同时加入 A 股更重要的交易约束：

- 涨停日不作为买入候选。
- 跌停日不作为新买入候选。
- 若 CSV 没有真实 `LimitUp` / `LimitDown`，交易可行性会用配置里的板块/日期涨跌停规则估算：默认主板 10%，科创板 2019-07-22 后 20%，创业板 2020-08-24 后 20%，北交所 2021-11-15 后 30%。真实字段优先。
- `data.daily_status_file` 可接入单独的逐日交易状态长表，覆盖 `LimitUp`、`LimitDown`、`IsST`、`Paused`，优先级高于估算规则。样例见 `data/status/daily_status_sample.csv`。
- 次日执行时如果股票不可买或不可卖，回测会保留原仓位，并记录 blocked buy/sell turnover。
- 成交量为 0 的日期视为不可交易。
- 多股票 CSV 对齐到公共交易日历时，如果个股缺少某个交易日，加载器会把该日视为停牌/缺交易：价格沿用上一成交价、成交量和成交额置 0、`Paused=True`，复牌日收益从上一成交价继续计算。
- 使用下一交易日执行。
- 交易成本拆分为买入佣金、卖出佣金和卖出印花税。
- 支持行业上限和板块上限。
- `universe.pit_file` 可接入 point-in-time 股票池，支持完整快照长表 `Date,symbol` 和区间长表 `symbol,StartDate,EndDate`。快照格式按完整成分替换并前向延续；区间格式支持空 `EndDate` 表示保留到回测结束。eligibility mask 会把 PIT 股票池与价格/流动性/交易可行性过滤取交集。

当前只有研究骨架和示例数据格式，未接入真实行情。

`scripts/normalize_daily_status.py` 可把供应商交易状态 CSV 转成标准 `daily_status_file`。支持标准长表，也支持宽表列名如 `000001_LimitUp`、`Paused_300750`。宽表样例见 `data/status/vendor_daily_status_wide_sample.csv`。

`scripts/download_daily_status.py` 是新的状态数据生成入口。默认会从本地价格 CSV 的缺失交易日、零成交量和已有 `Paused` 字段派生 `Paused=True` 行；加 `--limit-pools` 后会调用 AkShare 涨停池/跌停池接口，把池内股票的 `最新价` 映射为当日 `LimitUp`/`LimitDown`；加 `--current-st` 或 `--spot` 可以叠加当前 ST 列表/实时行情快照。`--current-st` 和 `--spot` 都只是当前快照，不是历史 point-in-time 序列，长期回测仍需优先用供应商逐日历史状态文件。

新增 AkShare 下载入口：

- `scripts/download_universe.py`
- `scripts/download_benchmark_weights.py`
- `scripts/download_metadata.py`
- `scripts/download_data.py`
- `scripts/download_daily_status.py`
- `scripts/download_fundamentals.py`
- `scripts/download_valuation.py`
- `scripts/merge_fundamentals_and_valuation.py`
- `scripts/normalize_daily_status.py`
- `scripts/normalize_fundamentals.py`
- `scripts/normalize_universe_pit.py`
- `scripts/run_data_audit.py`
- `scripts/run_eligibility_audit.py`
- `scripts/run_fundamentals_audit.py`
- `scripts/run_factor_coverage_audit.py`
- `scripts/run_research_audit.py`
- `scripts/summarize_experiments.py`
- `scripts/run_universe_comparison.py`

真实沪深 300 配置模板：

- `configs/a_share_multifactor.csi300.yml`
- `configs/a_share_multifactor.csi300_fundamental.yml`

优化权重配置：

- `configs/a_share_multifactor.optimized.yml`：小型样例池/synthetic smoke 配置，`top_n=10`、单票上限 10%、行业上限 40%，避免示例池可投股票少于目标持仓数时触发审计失败。

基本面因子配置：

- `configs/a_share_multifactor.fundamental.yml`

`strategy.weighting` 当前支持：

- `equal`
- `score`
- `optimized`

`optimized` 使用 `src/cn_multifactor/optimizer.py`，按因子分数做线性权重分配，并检查单票、行业、板块和最大持仓数约束。如果 `top_n * max_weight`、可打分股票数或分组上限容量不足，它会保留现金暴露。`strategy.turnover_buffer` 会给上一期已有持仓一个分数加成，用于降低小幅分数变化带来的换手。`strategy.max_turnover` 是每次再平衡的单边目标换手硬预算，例如 `0.40` 表示目标组合最多买入/卖出 40%；它作用在市场仓位 overlay 之前的原始组合上。

`portfolio_constraints.industry_active_weight_limit` 和 `board_active_weight_limit` 是相对参考暴露的超配约束。若配置 `attribution.benchmark_weights_file`，组合优化器会优先用这份权重在当日对应的行业/板块暴露作为参考；若未配置，或当日没有有效权重，则继续使用当期可投候选池的等权行业/板块分布作为 fallback。

`portfolio_constraints.style_exposure_limits` 是风格暴露偏离约束，使用 `build_factor_score` 返回的横截面标准化因子作为暴露输入，并限制组合相对当期候选池均值的加权偏离。optimized / csi300 模板当前限制 `mom_12_1`、`low_vol_60`、`liquidity_amount`。

`run_exposure_diagnostics.py` 会额外输出 `historical_style_exposure.csv`，用于检查组合在标准化风格因子上的历史暴露。

`run_attribution.py` 会额外输出风格截面回归归因文件：`daily_style_factor_returns.csv`、`daily_style_contribution.csv`、`cumulative_style_contribution.csv`、`style_contribution_summary.csv`、`daily_style_residual_contribution.csv`、`style_residual_contribution_summary.csv` 和 `daily_style_model_attribution.csv`。当前模型每天用股票收益对标准化风格暴露做 OLS，然后把组合收益拆成 intercept、style 和 residual/selection；`daily_style_residual_contribution.csv` 可下钻到单票 residual/selection 贡献，summary 会附带 metadata 中的 `name`、`industry`、`board`；`uncovered_contribution` 单独记录缺少完整风格暴露、未进入当日截面回归的持仓收益贡献；`attributed_gross_return` 和 `attribution_gap` 用来检查模型归因、未覆盖贡献和实际组合收益是否闭合，CLI 会额外打印 `Model attribution reconciliation` 摘要，并保存 `model_reconciliation_summary.csv` 便于后续实验汇总和复盘留痕。

`run_attribution.py` 支持两种相对归因基准来源。若设置 `attribution.benchmark_weights_file` 或 CLI `--benchmark-weights-file`，会读取外部基准权重 CSV；支持长表 `date/symbol/weight` 和宽表 `Date + 股票代码列` 两种格式，并默认按日归一。稀疏快照可设置 `attribution.benchmark_fill_method: ffill` 或 CLI `--benchmark-fill-method ffill`，将最近一次已知权重延续到后续交易日。若没有权重文件，则默认用滞后一日可投股票池构造等权 benchmark proxy；也可用 `--no-benchmark-fallback` 关闭代理基准，只输出绝对行业/板块/风格归因。相对归因输出为 `relative_industry_*` 与 `relative_board_*` 文件，把 active return 拆成 allocation、selection 和 interaction；同时会输出 `relative_style_*` 文件，用同一套风格截面回归把组合相对基准的 active return 拆成 active style exposure、style contribution、residual/selection 和 uncovered active return，并输出 `relative_style_daily_residual_contribution.csv` / `relative_style_residual_contribution_summary.csv` 下钻单票 active residual/selection 贡献，summary 附带 `name`、`industry`、`board`，在 `relative_style_daily_model_attribution.csv` 中提供 `attributed_active_return` 与 `attribution_gap` 闭合检查列。

`scripts/download_benchmark_weights.py` 会调用 AkShare 的中证指数成分权重接口，保存为 `Date,symbol,weight` 长表，其中 `weight` 已从百分比转成小数并默认归一。该脚本只下载当前/最新权重快照，不解决历史 point-in-time 权重问题。

股票池加载已经支持 point-in-time 成分。静态 `universe.file` 和 `universe.tickers` 仍可作为基础加载列表；如果配置了 `universe.pit_file`，加载器也会把 PIT 文件中出现过的历史成员加入待加载列表，避免当前成分表遗漏已剔除股票。真实数据模板里默认保留 `pit_file: null`，接入供应商历史成分后可改成实际路径。

`scripts/run_universe_comparison.py` 可用于量化股票池偏差。它会对比 `current_static`、`union_static` 和 `pit_aware`：第一组只用当前静态股票池；第二组加载当前成分和历史 PIT 成员全集但不按日期过滤；第三组加载全集并按 PIT membership 过滤每日 eligibility。输出 `summary.csv` 包含 train / validation / full 三段指标和相对 `current_static` 的 delta 列，适合接入真实历史成分后直接检查幸存者偏差、历史成员行情覆盖和候选池规模。

`scripts/normalize_universe_pit.py` 可以把供应商原始历史成分股 CSV 标准化成项目使用的 PIT 长表。它支持快照和区间两种格式；快照输出 `Date,symbol`，区间输出 `symbol,StartDate,EndDate`，并自动标准化股票代码。

`scripts/run_data_audit.py` 用来做数据覆盖审计。它会统计价格 CSV 是否缺失、每只股票相对参考日期集合的覆盖率、零成交量天数、停牌天数，并在配置了 `daily_status_file` 时补充状态文件的行数、日期/股票覆盖和交集比例。它适合在正式回测前先确认数据底盘是否完整。

`scripts/run_eligibility_audit.py` 用来审计 eligibility 过滤漏斗。它复用 `build_eligibility_components()`，按日输出 `price_ok`、`history_ok`、`amount_ok`、`active`、`buyable`、`sellable`、`pit_member`、`excluded` 和 `eligible` 等计数，并汇总平均值、最新值和各过滤项平均阻断数量。它适合在真实数据覆盖正常后判断候选池过小到底来自数据、交易状态、PIT 股票池还是策略参数。

`scripts/run_fundamentals_audit.py` 用来审计基本面/估值因子 CSV 本身。它按配置解析报告期、股票代码和公告日列，输出总体、逐因子、逐股票三张表，重点检查 `AnnounceDate` 是否存在、公告日缺失比例、使用报告期回退的行数、公告日早于报告期的异常行、重复日期/股票/公告日行、股票池覆盖率、配置中的基本面因子是否缺失，以及每个因子的非空覆盖率和首尾报告期/公告日。它适合在 `run_factor_coverage_audit.py` 前先确认原始因子文件没有明显未来函数或字段缺失问题。

`scripts/run_factor_coverage_audit.py` 用来审计组合构建前的因子覆盖。它会读取配置中的非零 `factor_weights`，合并价格因子和基本面/估值因子，按 eligibility mask 统计每个因子的候选池覆盖率、最新覆盖率、首尾有效日期，并按日输出 `eligible_symbols`、`scored_symbols`、`complete_factor_symbols`、`zero_usable_factor_symbols` 和平均可用因子数量。它适合在真实数据上跑 `run_factor_diagnostics.py` 或回测前，先确认缺因子、公告日滞后、估值日期范围等问题没有把候选池实际打分能力压垮。

`scripts/run_factor_diagnostics.py` 已升级为输出全样本和分段稳定性诊断。除了 `factor_observations.csv` 与全样本 `factor_summary.csv`，现在还会输出 `factor_period_summary.csv`，按 `train`、`validation`、`full` 三段比较每个因子的 rank IC、top-bottom spread、t-stat、命中率、观察期数和平均截面样本量。它还会输出 `top_train.csv`、`top_validation.csv`、`top_full.csv`，用于快速查看各阶段排名靠前的因子；`unstable_factors.csv` 会标记训练/验证方向翻转、验证期 IC 或命中率明显衰减、验证样本不足等稳定性风险，并给出 `risk_score`。默认训练段 `2016-01-01` 到 `2021-12-31`，验证段 `2022-01-01` 之后，可用 `--train-start`、`--train-end`、`--test-start`、`--test-end` 调整；排名和风险阈值可用 `--top-k`、`--min-ic-drop`、`--min-hit-rate-drop`、`--min-validation-observations` 调整。

`scripts/run_research_audit.py` 是一键研究审计入口，会串联 `run_data_audit.py`、`run_eligibility_audit.py`、`run_fundamentals_audit.py`、`run_factor_coverage_audit.py` 和 `run_factor_diagnostics.py`，并在输出目录写 `manifest.csv` / `manifest.json`，记录每一步的状态、命令、耗时、stdout/stderr 文件和输出目录。它还会生成 `research_audit_summary.csv` 和 `research_audit_report.md`，把价格覆盖、候选池规模、公告日质量、因子覆盖率、验证期不稳定因子等关键项整理成 `pass` / `warn` / `fail` / `info`，并带 `severity` 排序。报告会优先列出 fail/warn 项，再给出真实数据接入 checklist。审计阈值可通过 `research_audit.thresholds` 配置覆盖；`min_latest_eligible_names`、`min_average_eligible_names` 和 `min_latest_scored_names` 默认使用 `strategy.top_n`。`--synthetic` 模式会自动跳过没有 CSV 覆盖意义的 data audit；如果配置没有非价格因子，或基本面文件不存在，也会把 fundamentals audit 记为 skipped。这个入口适合作为真实数据接入后的第一道总检查。

`scripts/summarize_experiments.py` 是实验结果汇总入口，读取已有输出目录，不重新跑回测。它能识别普通 backtest 的 `metrics.csv`、walk-forward 的 `summary.csv`、factor diagnostics 的 `factor_summary.csv` / `top_validation.csv` / `unstable_factors.csv`、factor-set comparison、parameter grid 和 universe comparison 的 `summary.csv`、research audit 的 `research_audit_summary.csv` / `manifest.csv`，以及 attribution 输出里的 `style_contribution_summary.csv` / `relative_style_summary.csv` / residual summary / `*_model_attribution.csv` / `model_reconciliation_summary.csv`。输出 `experiment_summary.csv`、`top_experiments.csv` 和 `experiment_report.md`；排序优先使用验证期 relative information ratio，再看 Sharpe、全样本信息比率等指标。factor-set comparison 会按 `factor_set + period` 展开成多行，parameter grid 和 universe comparison 会按 `variant + period` 展开成多行，并读取 parameter grid `manifest.json` 中的 variant 数、row 数、period、top-k、synthetic 标记和基准权重来源；`run_parameter_grid.py` 会保存 `manifest.json` 记录配置路径、synthetic 标记、训练/验证区间、variant 数量、period、输出文件和 variant 名称。research audit 目录会提取 fail/warn/pass/info 数、最高严重度、首个行动项、步骤状态和运行耗时，attribution 目录会提取 top style、top relative style、top residual/selection 股票的名称/行业/板块和归因闭合误差，便于比较 train / validation / full、参数配置、股票池差异、数据健康度与归因结果是否一致。

基本面因子加载已经支持公告日口径。`data.fundamentals_file` 可读取 `Date,Ticker,AnnounceDate,...` 长表，也支持常见中文列名如 `报告期`、`股票代码`、`公告日期`。加载器会用 `AnnounceDate` 映射到交易日历，再按 `data.fundamentals_lag_days` 滞后若干交易日后才前向填充；默认滞后 1 个交易日。若没有公告日列，会退回使用 `Date` 作为可用日锚点，但如果 `Date` 是报告期，这仍会产生未来函数偏差。样例文件见 `data/fundamentals/fundamentals_sample.csv`。

`scripts/normalize_fundamentals.py` 可把供应商基本面 CSV 转成标准 `Date,Ticker,AnnounceDate,...` 格式。默认会自动识别中英文日期/代码/公告日列，保留可数值化的因子列，忽略股票简称等非数值列；也支持 `--factor-columns` 显式指定保留字段。供应商风格样例见 `data/fundamentals/vendor_fundamentals_sample.csv`。

`scripts/download_fundamentals.py` 是新的 AkShare 基本面入口。它会下载财务指标表，把常见中文指标列映射为英文因子名，例如 `净资产收益率(%) -> roe_ttm`、`销售毛利率(%) -> gross_margin_ttm`、`总资产增长率(%) -> asset_growth`，百分比会转成小数。默认还会查询巨潮公告披露表，通过 `2024年第一季度报告`、`2024年半年度报告`、`2024年第三季度报告`、`2024年年度报告` 这类标题解析报告期，并填充 `AnnounceDate`。这个入口仍需真实 AkShare 环境验证；公告标题解析和 AkShare 财务指标口径只是研究辅助，不等于已经获得完整 point-in-time 财务数据库。`bp`、`earnings_yield` 仍需要历史估值/市值数据。

`scripts/download_valuation.py` 是新的历史估值入口。它会尝试调用 AkShare/乐咕乐股个股估值接口，标准化 `pe_ttm`、`pb`、`dv_ttm`、`total_mv` 等字段，并派生 `earnings_yield = 1 / pe_ttm`、`bp = 1 / pb`。估值数据输出同样是 `Date,Ticker,AnnounceDate,...` 格式，其中 `AnnounceDate=Date`，配合 `fundamentals_lag_days: 1` 可让日度估值因子滞后一交易日使用。`scripts/merge_fundamentals_and_valuation.py` 可把季度财务因子文件和日度估值文件纵向追加成同一个 `fundamentals_file`。

`configs/a_share_multifactor.fundamental.yml` 已把 `roe_ttm`、`gross_margin_ttm`、`earnings_yield`、`bp`、`asset_growth`、`accruals` 加入 `factor_weights`。其中 `asset_growth` 与 `accruals` 使用负权重，表达低资产扩张、低应计的质量/稳健偏好。`scripts/run_factor_set_comparison.py` 可对比 `price`、`quality`、`value`、`growth`、`fundamental`、`all` 六组因子，并输出 `summary.csv`、`top_validation.csv`、`top_full.csv` 和 `top_train.csv`。`summary.csv` 是按 `factor_set + period` 组织的长表，每组包含 `train`、`validation`、`full` 三个阶段；默认训练段 `2016-01-01` 到 `2021-12-31`，验证段 `2022-01-01` 之后，可用 CLI 参数调整。

## 最短复跑路径

```powershell
python -m compileall scripts src
python scripts/run_backtest.py --config configs/a_share_multifactor.example.yml --synthetic
python scripts/run_walk_forward.py --config configs/a_share_multifactor.example.yml --synthetic
python scripts/run_factor_diagnostics.py --config configs/a_share_multifactor.example.yml --synthetic
python scripts/run_exposure_diagnostics.py --config configs/a_share_multifactor.example.yml --synthetic
python scripts/run_attribution.py --config configs/a_share_multifactor.example.yml --synthetic
python scripts/run_attribution.py --config configs/a_share_multifactor.example.yml --synthetic --benchmark-weights-file data/benchmarks/benchmark_weights_sample.csv --out-dir outputs/attribution_benchmark_csv_smoke
python scripts/normalize_universe_pit.py --input data/universes/csi300_pit_sample.csv --out outputs/universe_pit_normalized_smoke.csv --format auto
python scripts/run_data_audit.py --config configs/a_share_multifactor.example.yml --synthetic --out-dir outputs/data_audit_smoke
python scripts/run_eligibility_audit.py --config configs/a_share_multifactor.example.yml --synthetic --out-dir outputs/eligibility_audit_smoke
python scripts/run_fundamentals_audit.py --config configs/a_share_multifactor.fundamental.yml --out-dir outputs/fundamentals_audit_smoke
python scripts/run_factor_coverage_audit.py --config configs/a_share_multifactor.example.yml --synthetic --out-dir outputs/factor_coverage_audit_smoke
python scripts/run_research_audit.py --config configs/a_share_multifactor.example.yml --synthetic --out-dir outputs/research_audit_smoke --top-k 5
python scripts/run_universe_comparison.py --config configs/a_share_multifactor.example.yml --synthetic --pit-file data/universes/csi300_pit_sample.csv --out-dir outputs/universe_comparison_smoke
python scripts/run_backtest.py --config configs/a_share_multifactor.optimized.yml --synthetic --out-dir outputs/optimized_smoke
python scripts/run_backtest.py --config configs/a_share_multifactor.fundamental.yml --synthetic --out-dir outputs/fundamental_smoke
python scripts/run_factor_set_comparison.py --config configs/a_share_multifactor.fundamental.yml --synthetic --sets price,all --out-dir outputs/factor_set_comparison_smoke
python scripts/summarize_experiments.py --experiment baseline=outputs/latest --experiment optimized=outputs/latest_optimized --experiment walk=outputs/walk_forward --experiment factors=outputs/factor_diagnostics_ranked_smoke --experiment factor_sets=outputs/factor_set_comparison_smoke --experiment grid=outputs/parameter_grid --experiment universe=outputs/universe_comparison_smoke --experiment audit=outputs/research_audit_smoke --out-dir outputs/experiment_summary_smoke
python scripts/run_parameter_grid.py --config configs/a_share_multifactor.example.yml --synthetic --weightings equal,optimized --turnover-buffers 0.0,0.15 --max-turnovers none,0.40 --top-n 10,15 --max-weight 0.08 --industry-caps 0.30 --board-caps 0.60 --industry-active-limits none,0.15 --style-limit-sets "none;mom_12_1=0.80,low_vol_60=0.80,liquidity_amount=0.80"
python -m unittest discover tests
```

真实数据下载示例：

```powershell
pip install -r requirements.txt
python scripts/download_universe.py --source csi300 --out data/universes/csi300_current.csv
python scripts/download_benchmark_weights.py --source csi300 --out data/benchmarks/csi300_current_weights.csv
python scripts/download_metadata.py --config configs/a_share_multifactor.csi300.yml --out data/metadata/a_share_metadata.csv --sleep 0.2
python scripts/download_data.py --config configs/a_share_multifactor.csi300.yml --start 2016-01-01 --end 2026-08-05 --sleep 0.2
python scripts/download_daily_status.py --config configs/a_share_multifactor.csi300.yml --start 2016-01-01 --end 2026-08-05 --out data/status/daily_status.csv
python scripts/download_fundamentals.py --config configs/a_share_multifactor.csi300.yml --start 2016-01-01 --end 2026-08-05 --out data/fundamentals/fundamentals.csv --sleep 0.2
python scripts/download_valuation.py --config configs/a_share_multifactor.csi300.yml --start 2016-01-01 --end 2026-08-05 --out data/fundamentals/valuation.csv --factor-columns pe_ttm,pb,earnings_yield,bp,total_market_cap --sleep 0.2
python scripts/merge_fundamentals_and_valuation.py --fundamentals data/fundamentals/fundamentals.csv --valuation data/fundamentals/valuation.csv --out data/fundamentals/fundamentals.csv
python scripts/run_backtest.py --config configs/a_share_multifactor.csi300.yml
python scripts/run_backtest.py --config configs/a_share_multifactor.csi300_fundamental.yml
```

## 下一步

优先接入真实数据，再讨论因子有效性。没有真实 point-in-time universe、复权行情、停牌、ST、涨跌停和财报公告日数据之前，任何漂亮回测都只能当作流程验证。

下一轮建议继续做：

1. 用真实供应商逐日历史文件替换 `download_daily_status.py` 的当前快照/价格派生结果，补齐 point-in-time `LimitUp`/`LimitDown`、ST 和停复牌字段。
2. 用真实行情文件先跑 `run_data_audit.py`，确认价格/状态覆盖完整；再跑 `run_eligibility_audit.py`，确认候选池收缩原因；若使用基本面/估值因子，先跑 `run_fundamentals_audit.py` 检查公告日和字段质量；再跑 `run_factor_coverage_audit.py`，确认配置因子在候选池里确实可用；最后用 `normalize_universe_pit.py` + `run_universe_comparison.py` 比较历史已剔除股票的行情覆盖和幸存者偏差。
3. 在安装 AkShare 或接入供应商数据后验证 `download_fundamentals.py` 与 `download_valuation.py` 的真实字段映射，再用 `run_factor_set_comparison.py` 与 `run_factor_diagnostics.py` 系统比较 ROE、盈利质量、成长、估值等因子的边际贡献。
4. 将当前风格约束升级为真实 point-in-time 风格模型约束。
5. 用真实 point-in-time 基准权重验证 `relative_industry_*`、`relative_board_*` 和 `relative_style_*` 归因输出，并继续扩展到行业内个股残差/选择贡献。
