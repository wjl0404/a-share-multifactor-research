# A 股多因子策略研究笔记

## 研究目标

先复刻一个可迭代研究框架，再逐步验证 A 股市场中哪些信号有稳定性。第一阶段不追求复杂模型，优先保证：

- 数据处理不前视。
- 交易约束贴近 A 股。
- 输出结果可复跑、可诊断。
- 回测结果能拆分为选股、行业、风格和市场暴露。

## 当前策略假设

- 股票池：示例为少量大盘股，后续应替换为 point-in-time 沪深 300、中证 500、中证 1000 或全 A。
- 基准：默认 `000300.SH`。
- 调仓：月度。
- 执行：下一交易日。
- 成本：买卖佣金加卖出印花税。
- 过滤：最低价格、历史长度、流动性分位、涨跌停、成交量、ST/停牌字段。
- 执行失败：如果次日涨停、跌停或停牌导致无法按目标权重买卖，回测保留原仓位并记录受阻换手。
- 组合构建：默认保留等权基线；优化版使用线性权重分配器，在约束内优先持有因子分数更高的股票，并可用 `turnover_buffer` 给已有持仓一点留任优势，用 `max_turnover` 控制每次再平衡的单边目标换手预算，用 `industry_active_weight_limit` / `board_active_weight_limit` 控制相对参考暴露的超配幅度。配置 `attribution.benchmark_weights_file` 后，行业/板块 active cap 会优先参考真实基准权重；未配置时使用候选池等权分布作为 fallback。`style_exposure_limits` 控制组合相对候选池均值的风格暴露偏离。

## 2026-08-07 synthetic smoke 迭代

默认优化示例从 `top_n=20`、单票上限 8%、行业上限 30% 调整为 `top_n=10`、单票上限 10%、行业上限 40%。本轮依据是 synthetic 审计显示示例股票池最新可投/可打分股票只有 16 只，`top_n=20` 会让 smoke audit 在 `latest eligible names` 和 `latest scored names` 上失败；缩小目标持仓后更适合作为小池流程验证配置。真实沪深 300 模板 `configs/a_share_multifactor.csi300.yml` 仍保留 `top_n=30`。

## 初始因子

价格量能类：

- 中期动量：`mom_12_1`、`mom_3_1`。
- 趋势：`trend_120`、`trend_250`。
- 短期反转：`short_reversal_20`。
- 低波：`low_vol_60`。
- 流动性：`liquidity_amount`。
- 换手冷却：`turnover_cooldown`，避免过热交易拥挤。

后续基本面类：

- ROE / ROIC。
- 毛利率、经营利润率。
- 盈利收益率、账面市值比。
- 资产增长、应计、杠杆。
- 分析师预期修正。

## A 股特别风险

- 当前成分股回测会产生幸存者偏差。
- 财报因子必须按公告日滞后。
- ST、退市整理、长期停牌需要单独处理。
- 涨跌停会让理论权重无法成交。
- 小市值和低价股容易受到交易冲击与壳价值扰动。
- 行业主题拥挤在 A 股尤其明显，需要做行业约束和归因。

## 下一轮研究

1. 接入真实复权行情和指数行情。
2. 先用 AkShare 下载当前沪深 300 / 中证 500 / 中证 1000 样本做流程验证，再寻找 point-in-time universe。
3. 做单因子 IC、分组收益、换手和容量分析。
4. 在现有行业/板块收益贡献归因基础上，扩展行业配置和行业内选股归因。
5. 将当前风格参考暴露升级为真实 point-in-time 风格模型约束。
6. 做多基准对照：沪深 300、中证 500、中证 1000、万得全 A。

## 归因方向

当前 `run_attribution.py` 已覆盖：

- 个股日收益贡献。
- 行业和板块日贡献、累计贡献、贡献摘要。
- 风格截面回归归因：每天用标准化风格暴露解释股票收益，并拆出组合的 intercept、style 和 residual/selection 贡献；`daily_style_residual_contribution.csv` 和 `style_residual_contribution_summary.csv` 可继续定位单票 residual/selection 贡献。
- 代理或真实基准相对归因：用外部 benchmark weights 或滞后一日可投股票池等权作为 benchmark proxy，将行业/板块 active return 拆成 allocation、selection 和 interaction，并将风格 active return 拆成 active style exposure、style contribution、residual/selection 和 uncovered active return；`relative_style_daily_residual_contribution.csv` 和 `relative_style_residual_contribution_summary.csv` 用于查看单票 active residual/selection。

下一步应把代理基准替换成真实 point-in-time 指数权重，并进一步验证相对真实基准的行业配置、行业内选股、风格暴露和个股残差。
