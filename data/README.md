# Data Format

真实数据默认不提交到仓库。请把行情、指标和基本面文件放入 `data/` 下。

也可以使用项目内的 AkShare 下载脚本生成这些 CSV：

```powershell
python scripts/download_universe.py --source csi300 --out data/universes/csi300_current.csv
python scripts/download_benchmark_weights.py --source csi300 --out data/benchmarks/csi300_current_weights.csv
python scripts/download_metadata.py --config configs/a_share_multifactor.csi300.yml --out data/metadata/a_share_metadata.csv --sleep 0.2
python scripts/download_data.py --config configs/a_share_multifactor.csi300.yml --start 2016-01-01 --end 2026-08-05 --sleep 0.2
python scripts/download_daily_status.py --config configs/a_share_multifactor.csi300.yml --start 2016-01-01 --end 2026-08-05 --out data/status/daily_status.csv
python scripts/download_fundamentals.py --config configs/a_share_multifactor.csi300.yml --start 2016-01-01 --end 2026-08-05 --out data/fundamentals/fundamentals.csv --sleep 0.2
python scripts/download_valuation.py --config configs/a_share_multifactor.csi300.yml --start 2016-01-01 --end 2026-08-05 --out data/fundamentals/valuation.csv --factor-columns pe_ttm,pb,earnings_yield,bp,total_market_cap --sleep 0.2
python scripts/merge_fundamentals_and_valuation.py --fundamentals data/fundamentals/fundamentals.csv --valuation data/fundamentals/valuation.csv --out data/fundamentals/fundamentals.csv
```

注意：这些脚本下载的是当前指数成分股，不是 point-in-time 历史成分股。长期历史回测请优先使用供应商或自建的历史成分股文件，并在配置里设置 `universe.pit_file`。

下载或整理完行情后，建议先跑覆盖审计：

```powershell
python scripts/run_data_audit.py --config configs/a_share_multifactor.csi300.yml --out-dir outputs/data_audit_csi300
```

`summary.csv` 给出整体覆盖情况；`symbols.csv` 按股票列出价格文件是否存在、首尾日期、相对参考交易日的覆盖率、缺失日期数、零成交量天数和停牌天数。若配置了 `data.daily_status_file`，summary 还会补充状态文件行数、日期数、股票数，以及和预期股票/参考日期的交集比例。

覆盖审计通过后，可以检查可投资股票池被哪道策略门槛压缩：

```powershell
python scripts/run_eligibility_audit.py --config configs/a_share_multifactor.csi300.yml --out-dir outputs/eligibility_audit_csi300
```

`daily.csv` 会按日输出 `price_ok`、`history_ok`、`amount_ok`、`active`、`buyable`、`sellable`、`pit_member`、`excluded`、`eligible` 等计数；`summary.csv` 汇总平均值和最新值。这个检查能帮助区分数据覆盖问题、交易状态问题和策略参数过严造成的候选池不足。

候选池规模合理后，可以进一步检查已配置因子在候选池中的覆盖率：

```powershell
python scripts/run_factor_coverage_audit.py --config configs/a_share_multifactor.csi300.yml --out-dir outputs/factor_coverage_audit_csi300
```

`summary.csv` 汇总配置因子数、缺失因子数、平均可打分股票数、完整因子股票数和覆盖率下限；`factors.csv` 按因子列出候选池观察数、可用观察数、覆盖率、最新覆盖率和首尾有效日期；`daily.csv` 按日列出 eligible 股票数、至少有一个因子可打分的股票数、所有已加载因子都完整的股票数，以及没有任何可用因子的股票数。这个检查适合在正式跑 `run_factor_diagnostics.py` 前确认因子缺失不是主要瓶颈。

覆盖率没有明显问题后，`run_factor_diagnostics.py` 会进一步输出 `factor_period_summary.csv`，按训练期、验证期和全样本比较每个因子的 rank IC、top-bottom spread、t-stat、命中率和观察期数。它还会输出 `top_train.csv`、`top_validation.csv`、`top_full.csv` 和 `unstable_factors.csv`，后者会标记训练强但验证弱、IC 方向翻转、spread 方向翻转、验证期 IC 或命中率明显下滑、验证期观察数过低等问题。若 `unstable_factors.csv` 中某个因子的 `risk_score` 较高，应优先检查分段样本、因子覆盖和经济含义，而不是直接用全样本均值调参。

如果使用基本面或估值因子，先审计 `fundamentals_file` 本身：

```powershell
python scripts/run_fundamentals_audit.py --config configs/a_share_multifactor.csi300_fundamental.yml --out-dir outputs/fundamentals_audit_csi300
```

`summary.csv` 会显示行数、有效行数、坏日期/坏代码行、`AnnounceDate` 是否存在、公告日缺失比例、使用报告期回退的行数、公告日早于报告期的异常行、重复日期/股票/公告日行、股票池覆盖率和配置中缺失的基本面因子名。`factors.csv` 按因子列出非空行数、行覆盖率、股票覆盖率、首尾报告期/公告日和取值范围；`symbols.csv` 按股票列出报告期范围、公告日缺失行数和因子单元格覆盖率。长期回测中，只要 `rows_using_report_date_fallback` 明显大于 0，就应优先确认 `Date` 是否真的是可用日；如果它只是报告期，缺少公告日会引入未来函数偏差。

## Point-in-Time 股票池

可选文件：`data/universes/csi300_pit_sample.csv`

配置示例：

```yaml
universe:
  file: data/universes/csi300_current.csv
  symbol_column: symbol
  pit_file: data/universes/csi300_pit.csv
  pit_format: auto
  pit_date_column: Date
  pit_start_column: StartDate
  pit_end_column: EndDate
```

说明：

- `universe.file` 和 `universe.tickers` 仍可用作静态股票池，主要决定要加载哪些价格 CSV。
- 如果设置了 `universe.pit_file`，加载器也会把该文件中出现过的股票加入待加载列表，避免历史已剔除成分因为不在当前成分表里而缺少行情。
- `universe.max_symbols` 会在静态股票池和 PIT 文件股票合并后截断，适合做小样本 smoke test；正式研究请保持为 `null`。
- 回测构造 eligibility mask 时，会把日常交易可行性、价格、历史长度、流动性过滤与 PIT 股票池取交集；不在当日 PIT 股票池中的股票不会进入选股候选。
- `pit_format: auto` 会优先识别 `StartDate` / `EndDate` 区间格式；否则按 `Date,symbol` 快照格式处理。

快照长表格式：

```text
Date,symbol
2020-01-02,000001.SZ
2020-01-02,600000.SH
2020-02-03,000001.SZ
2020-02-03,300750.SZ
```

每个 `Date` 被视为完整股票池快照。上例中 `600000.SH` 在 `2020-02-03` 快照缺席，所以从 `2020-02-03` 起退出；`300750.SZ` 从该快照日起进入。若快照日期不是交易日，会映射到下一个可用交易日。

区间长表格式：

```text
symbol,StartDate,EndDate
000001.SZ,2016-01-01,
600000.SH,2016-01-01,2020-01-31
300750.SZ,2020-02-03,
```

区间格式表示 `StartDate <= trade_date <= EndDate` 时属于股票池。空 `EndDate` 表示一直保留到回测结束；非交易日 `StartDate` 会映射到下一个交易日，非交易日 `EndDate` 会映射到上一个交易日。

准备好 PIT 文件后，建议先跑股票池对照：

```powershell
python scripts/run_universe_comparison.py --config configs/a_share_multifactor.csi300.yml --pit-file data/universes/csi300_pit.csv --out-dir outputs/universe_comparison_csi300
```

脚本会比较 `current_static`、`union_static`、`pit_aware` 三组，并在 `summary.csv` 中输出相对当前静态股票池的收益、候选数量、持仓数量和换手差异。若 `union_static` 加载失败，通常说明历史已剔除成分缺少价格 CSV；若 `pit_aware` 平均候选数量异常偏低，通常应检查 PIT 文件日期覆盖和股票代码标准化。

如果供应商原始文件列名比较杂，可以先标准化成项目使用的 PIT 长表：

```powershell
python scripts/normalize_universe_pit.py --input data/universes/vendor_pit.csv --out data/universes/csi300_pit.csv --format auto
```

`--format auto` 会优先识别 `StartDate` / `EndDate` 之类的区间列；否则按 `Date,symbol` 快照格式处理。输出文件可以直接填到 `universe.pit_file`。

## 日线价格

目录：`data/prices/`

每只股票一个 CSV，文件名建议使用标准代码：

```text
600519.SH.csv
000001.SZ.csv
300750.SZ.csv
000300.SH.csv
```

必需字段：

```text
Date,Open,High,Low,Close,Volume,Amount
```

可选字段：

```text
AdjClose,PreClose,LimitUp,LimitDown,IsST,Paused
```

说明：

- `Amount` 是成交额，单位可以是元或万元，但同一数据集内必须一致。
- 如果同时有 `AdjClose` 和 `Close`，代码会用 `AdjClose / Close` 对 OHLC 做复权处理。
- 如果没有 `PreClose`，代码会用前一日 `Close` 推导涨跌停。
- 如果没有 `LimitUp`/`LimitDown`，代码会根据配置里的 `limit_up_pct` 和 `limit_down_pct` 近似判断。
- 对缺少 `LimitUp`/`LimitDown` 的数据，估算会优先应用 `strategy.limit_pct_by_board` 和 `strategy.limit_pct_effective_dates` 中的板块/日期规则。例如创业板自 `2020-08-24` 起可配置为 20%，科创板可配置为 20%，北交所可配置为 30%。真实 `LimitUp`/`LimitDown` 字段仍然优先于估算。
- `IsST`、`Paused` 可以是 0/1、true/false。
- 回测执行层会用次日可买/可卖状态修正实际成交权重，并输出 blocked turnover。
- 如果某只股票在公共交易日历上缺少一行价格，加载器会把该日视为缺交易/停牌：价格沿用上一成交价、`Volume` 和 `Amount` 置为 0、`Paused=True`。这样停牌日收益为 0，复牌日会从上一成交价计算跳变收益，不会把复牌涨跌漏掉。

## 逐日交易状态

可选文件：`data/status/daily_status_sample.csv`

如果行情 CSV 没有包含完整的 `LimitUp`、`LimitDown`、`IsST`、`Paused`，可以在配置里设置：

```yaml
data:
  daily_status_file: data/status/daily_status_sample.csv
```

格式为长表：

```text
Date,code,LimitUp,LimitDown,IsST,Paused
2024-01-02,000001,12.10,9.90,0,0
2024-01-03,000001,12.43,10.17,0,1
```

说明：

- 日期列可命名为 `Date`、`date`、`trade_date`、`TradeDate` 或 `日期`。
- 股票列可命名为 `symbol`、`ticker`、`code`、`股票代码` 或 `证券代码`。
- 可只提供部分字段；加载器只覆盖文件里存在且非空的列。
- `IsST`、`Paused` 支持 0/1、true/false、是/否、停牌/正常。
- 该文件的优先级高于板块涨跌停估算，适合接入供应商提供的真实逐日涨跌停价和停复牌状态。

如果供应商文件不是标准列名，可以先用标准化脚本转换：

```powershell
python scripts/normalize_daily_status.py --input data/status/vendor_daily_status_wide_sample.csv --out data/status/daily_status.csv
```

脚本支持上述长表格式，也支持常见宽表列名，例如：

```text
Date,000001_LimitUp,000001_LimitDown,000001_Paused,300750_LimitUp,300750_IsST
2024-01-02,12.10,9.90,0,132.00,0
```

也可以用 `download_daily_status.py` 生成标准长表：

```powershell
python scripts/download_daily_status.py --config configs/a_share_multifactor.csi300.yml --out data/status/daily_status.csv
```

默认模式会读取配置中的 `data.csv_dir`，从每只股票价格 CSV 的缺失交易日、零成交量行和已有 `Paused` 字段派生 `Paused=True`。如果希望保留正常交易日的显式 `Paused=False` 行，可以加 `--include-normal-days`；默认只写异常行，文件更小。

如果需要叠加 AkShare 的涨停/跌停池，可以指定较短日期范围并加 `--limit-pools`：

```powershell
python scripts/download_daily_status.py --config configs/a_share_multifactor.csi300.yml --start 2026-08-01 --end 2026-08-05 --limit-pools --out data/status/daily_status.csv --sleep 0.2
```

该模式会调用 AkShare 涨停池和跌停池接口，把池内股票的 `最新价` 作为当日 `LimitUp` 或 `LimitDown` 写入标准文件。`--current-st` 会叠加 AkShare 当前 ST 列表，`--spot` 会用实时行情快照中的名称和成交量派生当前 `IsST`/`Paused` 提示。注意这两个选项是当前快照，不是历史 point-in-time ST/停牌序列，不能替代长期历史供应商数据。

## 指标数据

目录：`data/indicators/`

当前预留：

- `northbound_flow.csv`：北向资金净流入。
- `margin_balance.csv`：融资余额或融资买入相关指标。

格式：

```text
Date,value
```

## 基本面数据

目录：`data/fundamentals/`

示例：

```text
Date,Ticker,AnnounceDate,roe_ttm,gross_margin_ttm,earnings_yield,bp,asset_growth,accruals
2020-03-31,600519.SH,2020-04-28,0.30,0.91,0.03,0.07,0.12,-0.02
```

说明：

- `Date` 表示报告期或财务截止日，常见为季报/年报截止日。
- `AnnounceDate` 表示公告日或披露日。加载器会优先用该列计算因子可用日，而不是用报告期直接回填。
- `data.fundamentals_lag_days` 控制公告日之后额外滞后的交易日数，默认 `1`。例如周六公告、`lag_days=1` 时，会先映射到下一个交易日，再顺延一个交易日后才可用。
- 如果没有 `AnnounceDate`，加载器会退回使用 `Date` 作为可用日锚点，并同样应用 `fundamentals_lag_days`。这只适合数据源的 `Date` 已经是可用日的情况；如果 `Date` 是报告期，缺少公告日会引入未来函数偏差。
- 日期列可通过 `data.fundamentals_date_column`、`data.fundamentals_ticker_column`、`data.fundamentals_announce_date_column` 指定。默认也支持常见英文别名和中文列名，例如 `报告期`、`股票代码`、`公告日期`。
- `data/fundamentals/fundamentals_sample.csv` 只是格式样例。若要让基本面因子进入组合打分，需要在 `factor_weights` 中加入对应字段名和权重。

如果供应商文件不是标准列名，可以先用标准化脚本转换：

```powershell
python scripts/normalize_fundamentals.py --input data/fundamentals/vendor_fundamentals_sample.csv --out data/fundamentals/fundamentals.csv
```

脚本会自动识别 `Date`/`报告期`、`Ticker`/`股票代码`、`AnnounceDate`/`公告日期` 等列，股票代码会标准化为 `000001.SZ`、`600000.SH`。除日期和代码列外，脚本默认保留所有可转换成数值的字段；`股票简称`、报表类型等非数值说明列会被忽略。也可以用 `--factor-columns roe_ttm,bp,earnings_yield` 显式指定保留哪些因子列。

AkShare 下载入口：

```powershell
python scripts/download_fundamentals.py --config configs/a_share_multifactor.csi300.yml --start 2016-01-01 --end 2026-08-05 --out data/fundamentals/fundamentals.csv --factor-columns roe_ttm,gross_margin_ttm,asset_growth,revenue_growth,net_profit_growth,debt_to_assets --sleep 0.2
```

脚本会调用 AkShare 财务指标接口，并把常见中文字段映射为英文因子名：

```text
净资产收益率(%) -> roe_ttm
销售毛利率(%) -> gross_margin_ttm
销售净利率(%) -> net_margin
主营业务收入增长率(%) / 营业收入增长率(%) -> revenue_growth
净利润增长率(%) -> net_profit_growth
总资产增长率(%) -> asset_growth
资产负债率(%) -> debt_to_assets
摊薄每股收益(元) -> eps
每股净资产_调整后(元) -> book_value_per_share
每股经营性现金流(元) -> operating_cash_flow_ps
```

百分比字段会转成小数，例如 `12.5` 会写成 `0.125`。默认还会调用巨潮公告披露接口，用公告标题解析报告期并匹配 `AnnounceDate`；支持常见标题如 `2024年第一季度报告`、`2024年半年度报告`、`2024年第三季度报告`、`2024年年度报告`。如果不想下载公告，可加 `--no-announcements`，但这样 `AnnounceDate` 会留空，加载器会退回使用报告期作为可用日锚点，容易产生未来函数偏差。

局限：

- AkShare 财务指标表的口径不一定是真正 TTM；请用供应商字段说明校验 `roe_ttm`、`gross_margin_ttm` 等命名是否符合你的研究定义。
- `bp`、`earnings_yield` 需要历史估值或市值数据，不能只靠普通财务指标表稳定生成。
- 巨潮公告标题解析是辅助匹配，长期回测仍建议使用供应商提供的 point-in-time 公告日字段。

## 估值数据

目录：`data/fundamentals/`

估值数据也复用基本面因子的标准长表格式：

```text
Date,Ticker,AnnounceDate,pe_ttm,pb,earnings_yield,bp,dividend_yield_ttm,total_market_cap
2024-01-02,000001.SZ,2024-01-02,7.5,0.80,0.133333,1.250000,0.025,310000000000
```

说明：

- `Date` 是估值交易日。
- `AnnounceDate` 默认等于 `Date`。如果配置 `fundamentals_lag_days: 1`，加载器会把估值因子滞后一交易日后使用。
- `earnings_yield = 1 / pe_ttm`，只在 `pe_ttm > 0` 时计算。
- `bp = 1 / pb`，只在 `pb > 0` 时计算。
- `dividend_yield` 和 `dividend_yield_ttm` 如果原始值大于 1，会按百分比除以 100。

AkShare 下载入口：

```powershell
python scripts/download_valuation.py --config configs/a_share_multifactor.csi300.yml --start 2016-01-01 --end 2026-08-05 --out data/fundamentals/valuation.csv --factor-columns pe_ttm,pb,earnings_yield,bp,dividend_yield_ttm,total_market_cap --sleep 0.2
```

该脚本会尝试调用 AkShare/乐咕乐股个股估值接口，并识别常见列名：

```text
pe -> pe
pe_ttm -> pe_ttm
pb -> pb
ps -> ps
ps_ttm -> ps_ttm
dv_ratio -> dividend_yield
dv_ttm -> dividend_yield_ttm
total_mv -> total_market_cap
```

如果估值文件和季度财务文件是分开的，可以合并成一个 `fundamentals_file`：

```powershell
python scripts/merge_fundamentals_and_valuation.py --fundamentals data/fundamentals/fundamentals.csv --valuation data/fundamentals/valuation.csv --out data/fundamentals/fundamentals_with_valuation.csv
```

合并方式是纵向追加，而不是按行覆盖：季度财务行继续提供 ROE、毛利率等慢频因子，估值行提供 PE/PB/收益率等日频因子。加载器会按每个因子自身的可用日做前向填充。

## 基准权重数据

目录建议：`data/benchmarks/`

`run_attribution.py` 支持通过 `--benchmark-weights-file` 或配置项 `attribution.benchmark_weights_file` 读取指数/基准成分权重 CSV，用于生成 `relative_industry_*` 和 `relative_board_*` 相对归因。没有提供该文件时，默认会使用滞后一日可投股票池的等权代理基准；如果不想输出相对归因，可以使用 `--no-benchmark-fallback`。

可以用 AkShare 下载中证指数官网的最新成分权重：

```powershell
python scripts/download_benchmark_weights.py --source csi300 --out data/benchmarks/csi300_current_weights.csv
python scripts/run_attribution.py --config configs/a_share_multifactor.csi300.yml --benchmark-weights-file data/benchmarks/csi300_current_weights.csv
```

注意：这个接口返回的是当前/最新权重快照，不是完整 point-in-time 历史权重序列。长期历史归因仍需要供应商或自建的历史权重文件。

支持长表格式：

```text
trade_date,code,index_weight
2024-01-02,000001,0.04
2024-01-02,600000,0.03
```

支持宽表格式：

```text
Date,000001,600000,300750
2024-01-02,0.04,0.03,0.02
2024-01-03,0.05,0.02,0.02
```

说明：

- 日期列可命名为 `Date`、`date`、`trade_date` 或 `TradeDate`，也可以放在第一列。
- 长表股票列可命名为 `symbol`、`ticker`、`code` 等；权重列可命名为 `weight`、`index_weight` 或 `w`。
- 股票代码会标准化为 `000001.SZ`、`600000.SH` 这类格式。
- 默认会把同一日非负权重归一到 1；可在配置里设置 `attribution.benchmark_normalize: false` 保留原始权重。
- 如果权重文件是调仓日或月度快照，可在配置里设置 `attribution.benchmark_fill_method: ffill`，或在 CLI 使用 `--benchmark-fill-method ffill`，把最近一次已知权重延续到后续交易日。默认 `none` 不做填充。
- `data/benchmarks/benchmark_weights_sample.csv` 只是格式样例，不代表真实 point-in-time 指数权重。
