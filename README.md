# A-Share Multi-Factor Research Prototype

这个工作区用于研究 A 股交易策略，结构参考相邻的 `us-equity-multifactor-research`，但策略假设改成更贴近 A 股市场：

- A 股 long-only 股票组合研究。
- 月度调仓，下一交易日执行。
- 考虑交易佣金、卖出印花税和换手成本。
- 加入停牌、涨跌停、最低价格、历史长度、流动性过滤；回测执行层会模拟次日买卖受限导致的成交失败。
- 支持可选 point-in-time 股票池过滤，避免长期回测误用当前指数成分。
- 支持行业/板块约束，避免组合过度集中。
- 支持本地 CSV 数据，也提供合成数据用于无行情环境下 smoke test。

当前版本仍然是研究原型，不是生产交易系统，也不是实盘建议。它的目标是先搭建一个可迭代框架，之后逐步接入真实 A 股行情、成分股、行业、财务和风格数据。

## 目录

- `configs/a_share_multifactor.example.yml`：示例策略配置。
- `configs/a_share_multifactor.optimized.yml`：使用权重优化器的小型样例池配置，`top_n=10`，用于 smoke test 和研究流程演示。
- `configs/a_share_multifactor.fundamental.yml`：价格因子 + 公告日基本面因子的示例配置。
- `configs/a_share_multifactor.csi300.yml`：真实沪深 300 数据配置模板。
- `configs/a_share_multifactor.csi300_fundamental.yml`：真实沪深 300 + 公告日基本面因子的配置模板。
- `data/README.md`：本地数据格式说明。
- `data/universes/csi300_sample.csv`：小型示例股票池。
- `data/universes/csi300_pit_sample.csv`：point-in-time 股票池快照格式样例。
- `data/metadata/a_share_sample_metadata.csv`：示例行业/板块 metadata。
- `data/fundamentals/fundamentals_sample.csv`：带公告日的基本面因子格式样例。
- `data/status/daily_status_sample.csv`：逐日涨跌停、ST、停牌状态样例。
- `research/a_share_strategy_notes.md`：A 股策略研究笔记。
- `scripts/run_backtest.py`：运行回测入口。
- `scripts/download_universe.py`：用 AkShare 下载指数成分股。
- `scripts/download_benchmark_weights.py`：用 AkShare 下载中证指数最新成分权重。
- `scripts/download_metadata.py`：用 AkShare 下载股票简称、行业和板块 metadata。
- `scripts/download_data.py`：用 AkShare 下载日线行情和基准指数。
- `scripts/download_daily_status.py`：从本地价格 CSV 派生停牌状态，并可叠加 AkShare 涨跌停池、当前 ST 和实时快照。
- `scripts/download_fundamentals.py`：用 AkShare 下载财务指标，并尝试用巨潮公告标题匹配 `AnnounceDate`。
- `scripts/download_valuation.py`：用 AkShare/乐咕乐股估值接口下载历史 PE、PB、市值等，并派生 `earnings_yield`、`bp`。
- `scripts/merge_fundamentals_and_valuation.py`：把季度财务因子和日度估值因子合并成同一个 `fundamentals_file`。
- `scripts/normalize_daily_status.py`：把供应商交易状态 CSV 转成项目标准 `daily_status_file` 格式。
- `scripts/normalize_fundamentals.py`：把供应商基本面 CSV 转成 `Date,Ticker,AnnounceDate,...` 因子格式。
- `scripts/run_walk_forward.py`：训练/验证/全样本分段评估。
- `scripts/run_factor_diagnostics.py`：单因子 rank IC、top-bottom spread 和训练/验证/全样本稳定性诊断。
- `scripts/run_exposure_diagnostics.py`：行业、板块、风格暴露、集中度和最新持仓诊断。
- `scripts/run_attribution.py`：行业、板块和风格收益贡献归因。
- `scripts/run_parameter_grid.py`：对选股数量、单票上限、行业上限、板块上限做参数网格，并保存运行 manifest。
- `scripts/run_factor_set_comparison.py`：对比 price、quality、value、growth、fundamental、all 等因子组。
- `scripts/summarize_experiments.py`：汇总已有 backtest、walk-forward、factor diagnostics、factor-set/parameter-grid/universe comparison、research audit、attribution 输出，生成实验对比表和报告。
- `scripts/run_universe_comparison.py`：对比当前静态股票池、历史成员全集和 PIT 股票池过滤的回测差异。
- `scripts/normalize_universe_pit.py`：把供应商历史成分股 CSV 标准化成项目使用的 PIT 格式。
- `scripts/run_data_audit.py`：审计价格 CSV、交易状态文件和股票池覆盖情况。
- `scripts/run_eligibility_audit.py`：审计最低价格、历史长度、流动性、交易可行性、PIT 股票池和排除标的过滤漏斗。
- `scripts/run_fundamentals_audit.py`：审计基本面/估值 CSV 的公告日、报告期、股票覆盖和因子列质量。
- `scripts/run_factor_coverage_audit.py`：审计已配置因子在可投候选池中的覆盖率和每日可打分股票数。
- `scripts/run_research_audit.py`：一键串联数据覆盖、eligibility、基本面、因子覆盖和因子诊断审计，并输出运行 manifest。
- `src/cn_multifactor/`：数据、因子、策略、回测、报告代码。

## 快速运行

先用合成数据验证流程：

```powershell
python scripts/run_backtest.py --config configs/a_share_multifactor.example.yml --synthetic
```

分段评估：

```powershell
python scripts/run_walk_forward.py --config configs/a_share_multifactor.example.yml --synthetic
```

因子和暴露诊断：

```powershell
python scripts/run_factor_diagnostics.py --config configs/a_share_multifactor.example.yml --synthetic
python scripts/run_exposure_diagnostics.py --config configs/a_share_multifactor.example.yml --synthetic
python scripts/run_attribution.py --config configs/a_share_multifactor.example.yml --synthetic
```

`run_factor_diagnostics.py` 会输出 `factor_observations.csv`、`factor_summary.csv`、`factor_period_summary.csv`、`top_train.csv`、`top_validation.csv`、`top_full.csv` 和 `unstable_factors.csv`。其中 `factor_summary.csv` 是全样本逐因子 IC / spread 摘要；`factor_period_summary.csv` 会按 `train`、`validation`、`full` 三段输出同样指标，默认训练段为 `2016-01-01` 到 `2021-12-31`，验证段为 `2022-01-01` 之后，可通过 `--train-start`、`--train-end`、`--test-start`、`--test-end` 调整。`top_*` 文件按 period 给出因子排名，`unstable_factors.csv` 会标记训练强但验证弱、IC 方向翻转、top-bottom spread 方向翻转、验证期 IC 或命中率明显下滑、验证期观察数过低等稳定性警讯。可用 `--top-k`、`--min-ic-drop`、`--min-hit-rate-drop`、`--min-validation-observations` 调整输出和标记阈值。

也可以用一键研究审计入口串联最重要的前置检查：

```powershell
python scripts/run_research_audit.py --config configs/a_share_multifactor.example.yml --synthetic --out-dir outputs/research_audit_smoke --top-k 5
```

该入口会按顺序运行可用的审计脚本，并在 `manifest.csv` / `manifest.json` 中记录每一步的状态、命令、耗时、stdout/stderr 文件和输出目录。同时会生成 `research_audit_summary.csv` 和 `research_audit_report.md`：前者把关键检查项整理成 `pass` / `warn` / `fail` / `info` 状态并附带 `severity`，后者按严重程度优先展示问题、给出真实数据接入 checklist 和下一步建议。`--synthetic` 模式会自动跳过 `run_data_audit.py`，因为合成数据没有本地 CSV 覆盖率可审计；如果配置没有非价格因子，或基本面文件不存在，也会把 `fundamentals_audit` 明确记为 skipped。真实数据接入后，建议先跑这个入口，再根据 report 中的 fail/warn 项逐项补数据或调参数。

审计阈值可在配置中覆盖：

```yaml
research_audit:
  thresholds:
    price_coverage_warn: 0.95
    price_coverage_fail: 0.90
    factor_coverage_avg_warn: 0.80
    factor_coverage_avg_fail: 0.60
    unstable_factor_high_risk_score: 3
    max_high_risk_unstable_factors: 0
    min_latest_eligible_names: null
    min_average_eligible_names: null
    min_latest_scored_names: null
```

`min_latest_eligible_names`、`min_average_eligible_names` 和 `min_latest_scored_names` 默认使用 `strategy.top_n`；如果研究宽基指数增强或小股票池策略，可以显式调低或调高这些门槛。

`run_exposure_diagnostics.py` 会输出 `historical_style_exposure.csv`，用组合持仓和标准化因子计算各风格的历史加权暴露。
`run_attribution.py` 会输出 `daily_style_factor_returns.csv`、`daily_style_contribution.csv`、`cumulative_style_contribution.csv`、`style_contribution_summary.csv`、`daily_style_residual_contribution.csv`、`style_residual_contribution_summary.csv` 和 `daily_style_model_attribution.csv`，用于检查组合收益中有多少来自风格暴露，多少来自截面模型残差，并下钻到单票 residual/selection 贡献。单票 residual summary 会附带 metadata 中的 `name`、`industry`、`board` 字段，便于继续按行业/板块复盘。`daily_style_model_attribution.csv` 里的 `uncovered_contribution` 表示缺少完整风格暴露、未进入当日截面回归的持仓收益贡献；`attributed_gross_return` 和 `attribution_gap` 用来检查模型归因、未覆盖贡献和实际组合收益是否闭合，CLI 会额外打印 `Model attribution reconciliation` 摘要，并保存 `model_reconciliation_summary.csv` 便于后续实验汇总和复盘留痕。

在没有 point-in-time 指数成分权重文件时，`run_attribution.py` 还会用滞后一日可投股票池构造等权 benchmark proxy，并输出 `relative_industry_*`、`relative_board_*` 和 `relative_style_*` 文件。行业/板块相对归因会把组合相对该代理基准的日 active return 拆成 allocation、selection 和 interaction；相对风格归因会复用同一套风格截面回归，把组合相对基准的 active return 拆成 active style exposure、style contribution、residual/selection 和 uncovered active return，并输出 `relative_style_daily_residual_contribution.csv` / `relative_style_residual_contribution_summary.csv` 用于查看单票 active residual/selection 贡献，summary 同样会附带 `name`、`industry`、`board`，在 `relative_style_daily_model_attribution.csv` 中输出 `attributed_active_return` 与 `attribution_gap` 作为闭合检查。

如果已有外部指数/基准成分权重 CSV，可以通过配置或 CLI 接入：

```yaml
attribution:
  benchmark_weights_file: data/benchmarks/benchmark_weights_sample.csv
  benchmark_fallback: equal_weight_eligible
  benchmark_lag_days: 1
  benchmark_normalize: true
  benchmark_fill_method: none
```

```powershell
python scripts/run_attribution.py --config configs/a_share_multifactor.example.yml --synthetic --benchmark-weights-file data/benchmarks/benchmark_weights_sample.csv
```

若基准权重文件是调仓日/月度快照，可以显式加 `--benchmark-fill-method ffill`，把最近一次已知权重延续到后续交易日。也可以用 `--no-benchmark-fallback` 关闭代理基准；此时没有权重文件就只输出绝对行业/板块/风格归因，不输出 `relative_*` 文件。基准权重 CSV 的长表/宽表格式见 `data/README.md`。

接入真实数据前，建议先做覆盖审计：

```powershell
python scripts/run_data_audit.py --config configs/a_share_multifactor.csi300.yml --out-dir outputs/data_audit_csi300
```

该脚本会输出 `summary.csv` 和 `symbols.csv`，检查价格文件缺失、每只股票相对参考日期集合的覆盖率、零成交量天数、停牌天数，以及可选 `daily_status_file` 的日期/股票覆盖。它是进入正式回测前的体检，不代表策略表现。

价格和状态覆盖没有明显问题后，可以再看资格过滤漏斗：

```powershell
python scripts/run_eligibility_audit.py --config configs/a_share_multifactor.csi300.yml --out-dir outputs/eligibility_audit_csi300
```

它会输出 `daily.csv` 和 `summary.csv`，按日统计有多少股票通过最低价格、历史长度、流动性、active/buyable/sellable、PIT membership 和 benchmark/exclusion 过滤。若真实数据下 `eligible` 数量明显偏低，通常应优先检查 `min_history_days`、`min_amount_percentile`、PIT 文件日期覆盖和 `daily_status_file`。

候选池规模正常后，再检查因子覆盖率：

```powershell
python scripts/run_factor_coverage_audit.py --config configs/a_share_multifactor.csi300.yml --out-dir outputs/factor_coverage_audit_csi300
```

该脚本会输出 `summary.csv`、`factors.csv` 和 `daily.csv`。`factors.csv` 按已配置且非零权重的因子列出是否存在、候选池观察数、可用观察数、整体覆盖率、每日平均覆盖率、最新覆盖率和首尾有效日期；`daily.csv` 按日统计 `eligible_symbols`、`scored_symbols`、`complete_factor_symbols`、`zero_usable_factor_symbols` 和平均可用因子数量。若基本面或估值因子覆盖率明显偏低，优先检查 `fundamentals_file`、`AnnounceDate`、`fundamentals_lag_days`、股票代码标准化和历史日期范围。

如果配置里启用了基本面/估值因子，建议在因子覆盖审计前先检查原始因子文件本身：

```powershell
python scripts/run_fundamentals_audit.py --config configs/a_share_multifactor.csi300_fundamental.yml --out-dir outputs/fundamentals_audit_csi300
```

它会输出 `summary.csv`、`factors.csv` 和 `symbols.csv`。`summary.csv` 会标记 `AnnounceDate` 列是否存在、公告日缺失比例、公告日早于报告期的异常行、重复日期/股票/公告日行、配置中的基本面因子缺失情况，以及和股票池的代码覆盖率。`factors.csv` 按因子列出非空行数、覆盖率、股票覆盖率、首尾报告期/公告日和取值范围；`symbols.csv` 按股票列出报告期范围、公告日缺失行数和因子单元格覆盖率。

如果要使用真实数据，把每只股票的日线 CSV 放到 `data/prices/`，文件名例如：

```text
600519.SH.csv
000001.SZ.csv
300750.SZ.csv
000300.SH.csv
```

然后运行：

```powershell
python scripts/run_backtest.py --config configs/a_share_multifactor.example.yml
```

如果有历史指数成分或自定义股票池文件，可以在配置里开启 point-in-time 过滤。`universe.file` 仍用于定义需要加载哪些价格 CSV；`universe.pit_file` 会在每日 eligibility 阶段限制“当日是否属于可投资股票池”。为了避免漏加载历史已剔除成分，加载器也会把 `pit_file` 里出现过的股票加入待加载列表。

```yaml
universe:
  file: data/universes/csi300_current.csv
  symbol_column: symbol
  pit_file: data/universes/csi300_pit.csv
  pit_format: auto
```

`pit_file` 支持两种格式：完整快照长表 `Date,symbol`，以及区间长表 `symbol,StartDate,EndDate`。快照格式的每个 `Date` 都被视为完整股票池，下一次快照缺席的股票会从该快照日起退出；区间格式中空 `EndDate` 表示一直保留到回测结束。详细字段见 `data/README.md`。

如果原始 PIT 文件列名不标准，可以先标准化：

```powershell
python scripts/normalize_universe_pit.py --input data/universes/vendor_pit.csv --out data/universes/csi300_pit.csv --format auto
```

接入 PIT 文件后，可以用 `run_universe_comparison.py` 做对照回测：

```powershell
python scripts/run_universe_comparison.py --config configs/a_share_multifactor.csi300.yml --pit-file data/universes/csi300_pit.csv --out-dir outputs/universe_comparison_csi300
```

它会默认跑三组：

- `current_static`：只用当前 `universe.file` / `tickers`，不启用 PIT 过滤。
- `union_static`：加载当前成分和历史 PIT 成员的并集，但不按日期过滤。
- `pit_aware`：加载并集，并按每日 PIT membership 过滤 eligibility。

输出的 `summary.csv` 会包含 train / validation / full 三段指标，并额外给出相对 `current_static` 的 `*_delta_vs_current_static` 列，用来直接观察幸存者偏差对 CAGR、Sharpe、回撤、候选数量、持仓数量和换手的影响。

也可以用 AkShare 直接下载当前沪深 300 样本和行情：

```powershell
pip install -r requirements.txt
python scripts/download_universe.py --source csi300 --out data/universes/csi300_current.csv
python scripts/download_benchmark_weights.py --source csi300 --out data/benchmarks/csi300_current_weights.csv
python scripts/download_metadata.py --config configs/a_share_multifactor.csi300.yml --out data/metadata/a_share_metadata.csv --sleep 0.2
python scripts/download_data.py --config configs/a_share_multifactor.csi300.yml --start 2016-01-01 --end 2026-08-05 --sleep 0.2
python scripts/download_daily_status.py --config configs/a_share_multifactor.csi300.yml --start 2016-01-01 --end 2026-08-05 --out data/status/daily_status.csv
python scripts/download_fundamentals.py --config configs/a_share_multifactor.csi300.yml --start 2016-01-01 --end 2026-08-05 --out data/fundamentals/fundamentals.csv --sleep 0.2
python scripts/download_valuation.py --config configs/a_share_multifactor.csi300.yml --start 2016-01-01 --end 2026-08-05 --out data/fundamentals/valuation.csv --factor-columns pe_ttm,pb,earnings_yield,bp,total_market_cap --sleep 0.2
python scripts/merge_fundamentals_and_valuation.py --fundamentals data/fundamentals/fundamentals.csv --valuation data/fundamentals/valuation.csv --out data/fundamentals/fundamentals_with_valuation.csv
python scripts/run_backtest.py --config configs/a_share_multifactor.csi300.yml
python scripts/run_backtest.py --config configs/a_share_multifactor.csi300_fundamental.yml
python scripts/run_attribution.py --config configs/a_share_multifactor.csi300.yml --benchmark-weights-file data/benchmarks/csi300_current_weights.csv
```

参数网格：

```powershell
python scripts/run_parameter_grid.py --config configs/a_share_multifactor.csi300.yml --out-dir outputs/parameter_grid_csi300
```

参数网格摘要会同时输出收益、回撤、相对基准指标、平均买卖换手、blocked turnover、有效持仓数和行业/板块集中度，并保存 `manifest.json` 记录配置路径、synthetic 标记、训练/验证区间、variant 数量、period、输出文件和 variant 名称，便于后续复现实验。

比较等权和优化权重：

```powershell
python scripts/run_parameter_grid.py --config configs/a_share_multifactor.example.yml --synthetic --weightings equal,optimized --turnover-buffers 0.0,0.15 --max-turnovers none,0.40 --style-limit-sets "none;mom_12_1=0.80,low_vol_60=0.80,liquidity_amount=0.80" --top-n 10,15,20 --max-weight 0.05,0.08
```

运行轻量测试：

```powershell
python -m unittest discover tests
```

输出默认写到 `outputs/latest/`：

- `metrics.csv`
- `daily_backtest.csv`
- `latest_weights.csv`
- `latest_scores.csv`
- `equity_curve.png`

`daily_backtest.csv` 里包含 `blocked_buy_turnover` 和 `blocked_sell_turnover`，用于观察涨跌停、停牌等交易约束导致的买入/卖出失败规模。

可以用 `--out-dir` 临时覆盖输出目录，方便隔离不同实验：

```powershell
python scripts/run_backtest.py --config configs/a_share_multifactor.optimized.yml --synthetic --out-dir outputs/experiment_001
```

如果想先把基本面因子纳入实验，可以使用 fundamental 模板：

```powershell
python scripts/run_backtest.py --config configs/a_share_multifactor.fundamental.yml --synthetic --out-dir outputs/latest_fundamental
python scripts/run_factor_diagnostics.py --config configs/a_share_multifactor.fundamental.yml --synthetic --out-dir outputs/factor_diagnostics_fundamental
```

也可以直接比较多个因子组：

```powershell
python scripts/run_factor_set_comparison.py --config configs/a_share_multifactor.fundamental.yml --synthetic --out-dir outputs/factor_set_comparison
```

该脚本内置 `price`、`quality`、`value`、`growth`、`fundamental`、`all` 六组因子，并输出 `summary.csv`、`top_validation.csv`、`top_full.csv` 和 `top_train.csv`。`summary.csv` 是长表，每个因子组包含 `train`、`validation`、`full` 三行；默认训练段为 `2016-01-01` 到 `2021-12-31`，验证段为 `2022-01-01` 之后，可通过 `--train-start`、`--train-end`、`--test-start`、`--test-end` 调整。其中 `all` 会把价格因子作为主干，再加入较小权重的基本面因子；`accruals` 和 `asset_growth` 默认使用负权重。

已有多个实验输出后，可以统一汇总：

```powershell
python scripts/summarize_experiments.py --experiment baseline=outputs/latest --experiment optimized=outputs/latest_optimized --experiment walk=outputs/walk_forward --experiment factors=outputs/factor_diagnostics_ranked_smoke --experiment factor_sets=outputs/factor_set_comparison_smoke --experiment grid=outputs/parameter_grid --experiment universe=outputs/universe_comparison_smoke --experiment audit=outputs/research_audit_smoke --out-dir outputs/experiment_summary_smoke
```

该脚本会读取已有目录，不重新跑回测。它能识别普通回测的 `metrics.csv`、walk-forward 的 `summary.csv`、因子诊断的 `factor_summary.csv` / `top_validation.csv` / `unstable_factors.csv`、因子组比较、参数网格和 universe comparison 的 `summary.csv`、research audit 的 `research_audit_summary.csv` / `manifest.csv`，以及 attribution 输出中的 `style_contribution_summary.csv` / `relative_style_summary.csv` / residual summary / `*_model_attribution.csv` / `model_reconciliation_summary.csv`。输出包括 `experiment_summary.csv`、`top_experiments.csv` 和 `experiment_report.md`。排序优先使用验证期 `relative_information_ratio`，再看 Sharpe、全样本信息比率等指标；参数网格和 universe comparison 都会按 `variant + period` 展开成多行，避免多个配置互相覆盖，并从 parameter grid 的 `manifest.json` 提取 variant 数、row 数、period、top-k、synthetic 标记和基准权重来源；报告也会提示不要只看收益，还要同时比较换手、blocked turnover、gross exposure、不稳定因子数量、股票池差异、审计 fail/warn 数、审计步骤状态/耗时、风格归因闭合误差，以及 top residual/selection 股票的名称、行业和板块。

如果价格 CSV 没有提供真实 `LimitUp` / `LimitDown` 字段，框架会用配置中的涨跌停规则估算：

```yaml
strategy:
  limit_up_pct: 0.10
  limit_down_pct: 0.10
  limit_pct_by_board:
    STAR: 0.20
    ChiNext: 0.20
    BSE: 0.30
  limit_pct_effective_dates:
    STAR: "2019-07-22"
    ChiNext: "2020-08-24"
    BSE: "2021-11-15"
```

真实字段优先级最高；估算规则只是 fallback，用于没有逐日涨跌停价的数据源。新股上市前几日不设涨跌幅、ST 5% 等更细制度还需要依赖更完整的真实字段或后续扩展。

如果你的行情供应商把涨跌停价、ST、停牌状态放在单独文件里，可以设置：

```yaml
data:
  daily_status_file: data/status/daily_status_sample.csv
```

该文件会在价格 CSV 加载后覆盖 `LimitUp`、`LimitDown`、`IsST` 和 `Paused`，优先级高于板块制度估算。

如果已经先用 `download_data.py` 下载了本地价格 CSV，可以先派生缺失交易日和零成交日的 `Paused=True` 状态：

```powershell
python scripts/download_daily_status.py --config configs/a_share_multifactor.csi300.yml --out data/status/daily_status.csv
```

若要把 AkShare 涨跌停池也叠加进同一个标准文件，可以加 `--limit-pools`。该模式会把涨停池/跌停池中的 `最新价` 作为当日真实 `LimitUp` / `LimitDown` 候选值写入；AkShare 当前 ST 列表和实时行情快照也可分别用 `--current-st`、`--spot` 叠加：

```powershell
python scripts/download_daily_status.py --config configs/a_share_multifactor.csi300.yml --start 2026-08-01 --end 2026-08-05 --limit-pools --current-st --out data/status/daily_status.csv --sleep 0.2
```

这里的 `--current-st` 和 `--spot` 是当前快照，不是历史 point-in-time 数据；长期回测仍然应优先使用供应商提供的逐日 ST、停复牌和涨跌停价历史。

供应商文件列名不一致时，可先转换：

```powershell
python scripts/normalize_daily_status.py --input data/status/vendor_daily_status_wide_sample.csv --out data/status/daily_status.csv
```

基本面因子文件可以放在 `data/fundamentals/`。加载器支持 `Date,Ticker,AnnounceDate,...` 长表，其中 `Date` 是报告期或财务截止日，`AnnounceDate` 是公告/披露日。框架会用公告日映射到交易日历，并按 `data.fundamentals_lag_days` 额外滞后若干交易日后才开始前向填充，默认滞后 1 个交易日：

```yaml
data:
  fundamentals_file: data/fundamentals/fundamentals.csv
  fundamentals_date_column: Date
  fundamentals_ticker_column: Ticker
  fundamentals_announce_date_column: AnnounceDate
  fundamentals_lag_days: 1
```

若供应商文件没有 `AnnounceDate`，加载器会退回使用 `Date` 作为可用日锚点；这只适合 `Date` 已经是可用日的数据。如果 `Date` 是报告期，必须补公告日，否则财务因子会有未来函数偏差。把基本面列名加入 `factor_weights` 后，它们会和价格因子一样进入横截面 z-score 打分。

供应商基本面文件列名不一致时，可以先转换成项目标准格式：

```powershell
python scripts/normalize_fundamentals.py --input data/fundamentals/vendor_fundamentals_sample.csv --out data/fundamentals/fundamentals.csv
```

如果只想保留部分因子列，可以使用 `--factor-columns`：

```powershell
python scripts/normalize_fundamentals.py --input data/fundamentals/vendor_fundamentals_sample.csv --out data/fundamentals/fundamentals.csv --factor-columns roe_ttm,bp,earnings_yield
```

也可以先用 AkShare 生成一个基础财务指标文件：

```powershell
python scripts/download_fundamentals.py --config configs/a_share_multifactor.csi300.yml --start 2016-01-01 --end 2026-08-05 --out data/fundamentals/fundamentals.csv --factor-columns roe_ttm,gross_margin_ttm,asset_growth,revenue_growth,net_profit_growth,debt_to_assets --sleep 0.2
```

该脚本会读取 AkShare 财务指标表，把常见中文列映射成英文因子名，例如 `净资产收益率(%) -> roe_ttm`、`销售毛利率(%) -> gross_margin_ttm`、`总资产增长率(%) -> asset_growth`，百分比列会转成小数。默认还会查询巨潮公告披露表，并从 `2024年第一季度报告`、`2024年半年度报告`、`2024年年度报告` 这类标题解析报告期，用公告日期填充 `AnnounceDate`。

注意：这个下载器是研究入口，不是完备财务数据库。AkShare 财务指标口径未必是真正 TTM，`bp` 和 `earnings_yield` 这类估值因子通常还需要历史市净率/市盈率或市值数据；如果公告标题匹配不到，`AnnounceDate` 会留空，加载器会退回使用报告期，长期回测前应优先用供应商提供的 point-in-time 财务因子和公告日字段校验。

估值/价值因子可以用单独入口下载：

```powershell
python scripts/download_valuation.py --config configs/a_share_multifactor.csi300.yml --start 2016-01-01 --end 2026-08-05 --out data/fundamentals/valuation.csv --factor-columns pe_ttm,pb,earnings_yield,bp,dividend_yield_ttm,total_market_cap --sleep 0.2
```

该脚本会标准化 AkShare/乐咕乐股常见估值字段，例如 `pe_ttm`、`pb`、`dv_ttm`、`total_mv`，并派生 `earnings_yield = 1 / pe_ttm`、`bp = 1 / pb`。估值行会写成和基本面一致的 `Date,Ticker,AnnounceDate,...` 格式，其中 `AnnounceDate=Date`；在 `fundamentals_lag_days: 1` 下，回测会把这些日度估值因子滞后一交易日使用，避免当日收盘后数据被当日盘中使用。

如果已经有季度财务文件和日度估值文件，可以合成一个文件供 `csi300_fundamental` 模板读取：

```powershell
python scripts/merge_fundamentals_and_valuation.py --fundamentals data/fundamentals/fundamentals.csv --valuation data/fundamentals/valuation.csv --out data/fundamentals/fundamentals.csv
```

为了避免覆盖原始文件，也可以输出到 `fundamentals_with_valuation.csv`，然后把 `configs/a_share_multifactor.csi300_fundamental.yml` 里的 `data.fundamentals_file` 改成该路径。

## 策略结构

当前原型采用三层逻辑：

1. 横截面 alpha 分数：中期动量、短期反转、趋势、低波、流动性、换手热度降权。
2. 市场风险覆盖：基准指数长期趋势、指数波动 z-score、北向资金和融资余额指标预留。
3. 组合约束：单票上限、行业上限、板块上限、相对参考行业/板块超配上限、风格暴露偏离上限、流动性过滤、涨跌停过滤、交易成本。

回测里同时保留两类权重：

- `target_weights`：策略希望持有的目标权重。
- `weights`：考虑次日可买/可卖约束后的实际成交权重。

组合构建支持三种 `strategy.weighting`：

- `equal`：先选 top N，再等权，适合做稳健基线。
- `score`：先选 top N，再按非负分数倾斜。
- `optimized`：按因子分数排序，在单票、行业、板块和最大持仓数约束下分配权重；它会把资金优先分给边际分数最高的股票，直到预算或约束耗尽。

使用 `optimized` 时要保证 `top_n * max_weight`、实际可打分股票数和分组上限合计有足够容量；否则优化器会主动保留现金，而不是违反约束强行满仓。默认 `a_share_multifactor.optimized.yml` 是面向示例股票池的 smoke 配置，使用 `top_n=10`；真实沪深 300 模板仍用更宽的 `top_n=30`。

`turnover_buffer` 只对 `optimized` 有实际意义。它会给上一期已有持仓一个额外分数加成，用来减少边际分数差很小的换仓；例如 `turnover_buffer: 0.15` 表示新股票需要比已有持仓多约 0.15 个综合分数单位，才更容易替换它。

`max_turnover` 也是 `optimized` 模式下的调仓控制，但它是硬预算。它约束每次再平衡的目标组合单边换手，例如 `max_turnover: 0.40` 表示本次目标权重最多只能买入 40% 组合、卖出 40% 组合。该约束作用在市场仓位 overlay 之前的原始组合上；如果约束阻止一次性完成换仓，组合会按比例从上一期目标向本期优化目标移动，并可能暂时保留部分不再入选的旧持仓。

`industry_active_weight_limit` / `board_active_weight_limit` 是 `optimized` 模式下的相对暴露控制。若配置了 `attribution.benchmark_weights_file`，组合优化器会优先读取这份基准权重，并用当日基准行业/板块权重作为 active cap 的参考暴露；例如基准中某行业权重为 20%，`industry_active_weight_limit: 0.15` 会把该行业目标权重上限压到 35%。若没有配置基准权重，或当天没有有效权重，框架会退回使用当期可投候选池的等权行业/板块分布作为参考暴露。

`style_exposure_limits` 是 `optimized` 模式下的风格暴露控制。它使用 `build_factor_score` 产出的横截面标准化因子作为风格暴露输入，并约束组合相对当期候选池平均风格暴露的加权偏离。例如：

```yaml
portfolio_constraints:
  style_exposure_limits:
    mom_12_1: 0.80
    low_vol_60: 0.80
    liquidity_amount: 0.80
```

含义是组合的中期动量、低波和流动性风格暴露不能离候选池均值太远，减少策略把收益来源退化成单一风格押注的风险。参数网格可用 `--style-limit-sets "none;mom_12_1=0.80,low_vol_60=0.80"` 比较无风格约束和一组风格约束。

与美股原型不同，A 股研究尤其需要重视：

- 涨跌停导致的不可交易问题。
- 停牌、ST、退市风险警示过滤。
- T+1、佣金、卖出印花税。
- 沪深主板、创业板、科创板差异。
- 指数成分股必须尽量使用 point-in-time 数据，否则会有幸存者偏差。
- 财报数据必须使用公告日/披露日并做交易日滞后，不能用报告期数据直接回填。

## 下一步优先级

1. 接入真实行情和基准指数，例如沪深 300、中证 500、中证 1000。
2. 用供应商或自建历史文件替换当前成分股快照，并在真实数据上验证 point-in-time 股票池。
3. 接入行业分类、ST 状态、停复牌、涨跌停价格。
4. 接入带公告日的真实财务因子：ROE、毛利率、资产负债率、盈利质量、应计、成长、估值。
5. 将当前风格参考暴露升级为更完整的 point-in-time 风格模型约束。
6. 用真实 point-in-time 基准权重验证相对行业/板块/风格归因，并继续扩展行业内个股选择贡献。
