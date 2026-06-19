# -*- coding: utf-8 -*-
"""
阶段四：走势预测与风控模块
- ARIMA时间序列预测
- GARCH波动率预测
- 蒙特卡洛模拟概率区间
- 风险评估与仓位管理
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import acorr_ljungbox
import logging
import warnings

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


# ======================================================================
# 1. ARIMA时间序列预测
# ======================================================================

class ARIMAForecaster:
    """ARIMA模型预测"""

    def __init__(self):
        self.model = None
        self.results = None

    def auto_select_order(self, series: pd.Series, max_p: int = 3, max_q: int = 3) -> tuple:
        """自动选择最优ARIMA阶数 (基于AIC)"""
        best_aic = np.inf
        best_order = (1, 1, 1)

        for p in range(max_p + 1):
            for d in range(2):
                for q in range(max_q + 1):
                    try:
                        model = ARIMA(series, order=(p, d, q))
                        results = model.fit()
                        if results.aic < best_aic:
                            best_aic = results.aic
                            best_order = (p, d, q)
                    except Exception:
                        continue

        logger.info(f"最优ARIMA阶数: {best_order}, AIC: {best_aic:.2f}")
        return best_order

    def forecast(self, nav_series: pd.Series, horizon: int = 60) -> dict:
        """
        预测未来horizon个交易日的净值走势
        返回预测值及置信区间
        【修复】添加均值回归衰减，防止过度外推历史趋势
        """
        try:
            # 对净值取对数差分使其平稳
            log_nav = np.log(nav_series.dropna().values)
            log_diff = np.diff(log_nav)

            if len(log_diff) < 30:
                return {"error": "数据长度不足，无法进行ARIMA预测"}

            log_diff_series = pd.Series(log_diff)

            # 自动选阶
            order = self.auto_select_order(log_diff_series, max_p=2, max_q=2)

            # 拟合模型
            model = ARIMA(log_diff_series, order=order)
            results = model.fit()

            # 预测
            forecast_result = results.get_forecast(steps=horizon)
            predicted_diff = forecast_result.predicted_mean.values.copy()  # 【修复】复制为可写数组
            conf_int = forecast_result.conf_int(alpha=0.05)

            # 【修复】均值回归衰减：越远期预测越向长期均值回归
            long_term_mean = np.mean(log_diff)  # 长期均值日收益
            reversion_strength = 0.02  # 每多一天增加2%的均值回归
            for i in range(len(predicted_diff)):
                decay = min(reversion_strength * (i + 1), 0.8)  # 最多衰减80%
                predicted_diff[i] = (
                    predicted_diff[i] * (1 - decay) + long_term_mean * decay
                )

            # 还原为净值
            last_log_nav = log_nav[-1]
            cumulative_diff = np.cumsum(predicted_diff)
            predicted_log_nav = last_log_nav + cumulative_diff
            predicted_nav = np.exp(predicted_log_nav)

            # 置信区间还原
            upper_diff = np.cumsum(conf_int.iloc[:, 1].values)
            lower_diff = np.cumsum(conf_int.iloc[:, 0].values)
            upper_nav = np.exp(last_log_nav + upper_diff)
            lower_nav = np.exp(last_log_nav + lower_diff)

            current_nav = nav_series.iloc[-1]
            return {
                "预测净值_1个月": predicted_nav[min(20, len(predicted_nav)-1)],
                "预测净值_3个月": predicted_nav[min(60, len(predicted_nav)-1)],
                "预测净值_6个月": predicted_nav[min(120, len(predicted_nav)-1)] if len(predicted_nav) >= 120 else predicted_nav[-1],
                "预测收益率_1个月": predicted_nav[min(20, len(predicted_nav)-1)] / current_nav - 1,
                "预测收益率_3个月": predicted_nav[min(60, len(predicted_nav)-1)] / current_nav - 1,
                "上限_1个月": upper_nav[min(20, len(upper_nav)-1)],
                "下限_1个月": lower_nav[min(20, len(lower_nav)-1)],
                "上限_3个月": upper_nav[min(60, len(upper_nav)-1)],
                "下限_3个月": lower_nav[min(20, len(lower_nav)-1)],
                "model_order": order,
                "aic": results.aic,
            }
        except Exception as e:
            logger.error(f"ARIMA预测失败: {e}")
            return {"error": str(e)}


# ======================================================================
# 2. GARCH波动率预测
# ======================================================================

class GARCHForecaster:
    """GARCH波动率预测（简化实现）"""

    def forecast_volatility(self, returns: pd.Series, horizon: int = 60) -> dict:
        """
        使用EWMA方法预测未来波动率（GARCH的简化替代）
        """
        try:
            returns_clean = returns.dropna().values

            if len(returns_clean) < 60:
                return {"error": "数据不足"}

            # EWMA波动率估计 (lambda=0.94)
            lam = 0.94
            var = returns_clean[-1] ** 2
            for r in reversed(returns_clean[-60:]):
                var = lam * var + (1 - lam) * r ** 2

            daily_vol = np.sqrt(var)

            # 多期波动率预测（均值回复）
            long_term_var = np.var(returns_clean)
            mean_reversion_speed = 0.02

            forecasts = {}
            for days, label in [(20, "1个月"), (60, "3个月"), (120, "6个月")]:
                h = min(days, horizon)
                # 均值回复波动率
                forecast_var = long_term_var + (var - long_term_var) * np.exp(-mean_reversion_speed * h)
                annual_vol = np.sqrt(forecast_var * 244)
                forecasts[f"预测波动率_{label}"] = annual_vol

            return forecasts
        except Exception as e:
            logger.error(f"GARCH预测失败: {e}")
            return {"error": str(e)}


# ======================================================================
# 3. 蒙特卡洛模拟
# ======================================================================

class MonteCarloSimulator:
    """蒙特卡洛模拟预测"""

    def simulate(
        self,
        nav_series: pd.Series,
        n_sims: int = 5000,
        horizon: int = 120,
    ) -> dict:
        """
        蒙特卡洛模拟未来净值路径
        【修复】添加均值回归、尾部风险调整，避免过度乐观
        """
        try:
            returns = nav_series.pct_change().dropna().values

            if len(returns) < 60:
                return {"error": "数据不足"}

            # 估计参数
            raw_mu = np.mean(returns)
            sigma = np.std(returns)

            # 【修复】均值回归：用长期合理年化收益(8-12%)修正短期漂移
            # A股偏股混合基金长期年化约 8-12%，这里取 10%
            long_term_daily_mu = np.log(1.10) / 244  # ~0.04% 日收益
            # 历史漂移与长期均值的加权平均（近期越短权重越低）
            lookback = min(len(returns), 252)  # 最多用1年数据
            recent_mu = np.mean(returns[-lookback:])
            # 均值回归权重：历史数据越多，越向长期均值回归
            reversion_weight = min(lookback / 500, 0.7)  # 最多70%回归
            mu = recent_mu * (1 - reversion_weight) + long_term_daily_mu * reversion_weight

            # 偏度和峰度调整
            skew = float(pd.Series(returns).skew())
            kurt = float(pd.Series(returns).kurtosis())

            # 【修复】考虑尾部风险：如果历史有极端回撤，适当放大波动率
            extreme_drawdown = np.percentile(returns, 5)
            if extreme_drawdown < -0.03:  # 如果历史5%分位单日跌幅超过3%
                sigma = sigma * 1.1  # 波动率上浮10%

            current_nav = nav_series.iloc[-1]

            # 模拟路径
            np.random.seed(42)
            simulations = np.zeros((n_sims, horizon))

            for i in range(n_sims):
                sim_returns = np.random.normal(mu, sigma, horizon)
                # 偏度调整（但限制幅度）
                if abs(skew) > 0.5:
                    skew_adjust = np.random.exponential(abs(skew) * sigma * 0.05, horizon)
                    if skew < 0:
                        sim_returns -= skew_adjust * 0.3
                    else:
                        sim_returns += skew_adjust * 0.15  # 正偏度调整减半
                # 【修复】模拟黑天鹅事件：每月约1天出现极端行情
                if np.random.random() < 0.05:
                    crash_day = np.random.randint(0, horizon)
                    sim_returns[crash_day] = np.random.choice([-0.05, -0.04, -0.03, 0.03, 0.04, 0.05])
                simulations[i] = sim_returns

            # 计算累计收益
            cum_returns = np.cumprod(1 + simulations, axis=1)
            final_navs = current_nav * cum_returns

            result = {}
            for days, label in [(20, "1个月"), (60, "3个月"), (120, "6个月")]:
                h = min(days, horizon) - 1
                nav_at_h = final_navs[:, h]
                result[f"预期净值_{label}"] = np.median(nav_at_h)
                result[f"预期收益率_{label}"] = np.median(nav_at_h) / current_nav - 1
                result[f"95%置信上限_{label}"] = np.percentile(nav_at_h, 97.5) / current_nav - 1
                result[f"95%置信下限_{label}"] = np.percentile(nav_at_h, 2.5) / current_nav - 1
                result[f"上涨概率_{label}"] = np.mean(nav_at_h > current_nav)
                result[f"预期波动率_{label}"] = np.std(nav_at_h) / current_nav

            return result
        except Exception as e:
            logger.error(f"蒙特卡洛模拟失败: {e}")
            return {"error": str(e)}


# ======================================================================
# 4. 风险评估与仓位管理
# ======================================================================

class RiskManager:
    """风险评估与仓位管理"""

    def assess_portfolio_risk(self, selected_funds: pd.DataFrame) -> dict:
        """评估组合风险
        【修复】增加更全面的风险披露，包括回撤对本金的冲击、流动性约束等"""
        risks = []

        # 集中度风险
        if "推荐板块" in selected_funds.columns:
            sector_counts = selected_funds["推荐板块"].value_counts()
            max_concentration = sector_counts.max() / len(selected_funds)
            if max_concentration > 0.6:
                risks.append({
                    "风险类型": "行业集中度过高",
                    "风险等级": "高",
                    "说明": f"单一板块占比达 {max_concentration:.0%}，建议分散配置",
                })

        # 【修复】更详细的回撤风险披露
        if "最大回撤" in selected_funds.columns:
            for _, fund in selected_funds.iterrows():
                code = fund.get("基金代码", "")
                name = fund.get("基金名称", "")[:12]
                dd = fund.get("最大回撤", 0)
                if isinstance(dd, (int, float)) and abs(dd) > 0.3:
                    risks.append({
                        "风险类型": f"基金回撤警示",
                        "风险等级": "高" if abs(dd) > 0.4 else "中高",
                        "说明": f"{code}({name}) 历史最大回撤 {dd:.1%}，"
                                f"若投入10万元最大亏损可达 {abs(dd)*10:.1f}万元",
                    })

        # 波动率风险
        if "年化波动率" in selected_funds.columns:
            avg_vol = selected_funds["年化波动率"].mean()
            if avg_vol > 0.25:
                risks.append({
                    "风险类型": "高波动风险",
                    "风险等级": "中",
                    "说明": f"组合平均年化波动率 {avg_vol:.1%}，"
                            f"正常年份可能出现 ±{avg_vol*100*0.5:.0f}% 的波动",
                })

        # 【新增】基金类型风险提示
        fund_types = selected_funds.get("基金类型", pd.Series())
        if "指数型" in fund_types.values:
            risks.append({
                "风险类型": "指数基金跟踪误差",
                "风险等级": "中",
                "说明": "指数型基金存在跟踪误差，且无主动管理保护",
            })

        # 【新增】锁定期/流动性风险
        for _, fund in selected_funds.iterrows():
            name = str(fund.get("基金名称", ""))
            if "持有期" in name or "封闭" in name or "定期" in name:
                code = fund.get("基金代码", "")
                risks.append({
                    "风险类型": "流动性约束",
                    "风险等级": "中",
                    "说明": f"{code}({name[:12]}) 存在持有期/封闭期限制，"
                            f"期间无法赎回，请注意资金流动性安排",
                })

        # 通用风险
        risks.extend([
            {
                "风险类型": "政策与市场风险",
                "风险等级": "中",
                "说明": "宏观政策调整、地缘冲突、黑天鹅事件均可能影响市场整体走势",
            },
            {
                "风险类型": "流动性风险",
                "风险等级": "低",
                "说明": "部分基金在极端行情下可能面临暂停申赎",
            },
            {
                "风险类型": "基金经理变更风险",
                "风险等级": "低",
                "说明": "基金经理离任可能导致投资风格漂移",
            },
            {
                "风险类型": "历史业绩不代表未来",
                "风险等级": "中",
                "说明": "过往夏普比率、Alpha等指标基于历史数据计算，"
                        "未来市场环境变化可能导致策略失效",
            },
        ])

        return {"risks": risks}

    def suggest_position(self, selected_funds: pd.DataFrame, total_capital: float = 100) -> dict:
        """
        仓位配置建议
        基于风险平价策略简化版
        【修复】先预留现金仓位，剩余部分再分配给基金，确保总和=100%
        """
        n_funds = len(selected_funds)
        if n_funds == 0:
            return {}

        # 【修复】根据组合风险确定现金仓位（10%-30%）
        avg_vol = 0.2
        if "年化波动率" in selected_funds.columns:
            avg_vol = selected_funds["年化波动率"].mean()
        avg_dd = 0.2
        if "最大回撤" in selected_funds.columns:
            avg_dd = abs(selected_funds["最大回撤"].mean())

        # 风险越高，现金仓位越大
        risk_score = avg_vol * 0.5 + avg_dd * 0.5
        cash_pct = min(max(risk_score * 1.2, 0.10), 0.30)  # 10%-30%现金
        invest_pct = 1.0 - cash_pct  # 剩余可投资比例

        # 基于波动率的反向加权
        if "年化波动率" in selected_funds.columns:
            vols = selected_funds["年化波动率"].fillna(0.2)
            inv_vol = 1.0 / vols
            weights = inv_vol / inv_vol.sum()
        else:
            weights = pd.Series([1.0 / n_funds] * n_funds)

        # 限制单只基金最大仓位（占可投资部分的比例）
        weights = weights.clip(upper=0.30)
        weights = weights / weights.sum()
        # 乘以可投资比例
        weights = weights * invest_pct

        positions = {}
        for idx, (i, fund) in enumerate(selected_funds.iterrows()):
            code = fund.get("基金代码", f"Fund_{i}")
            name = fund.get("基金名称", code)
            w = weights.iloc[idx] if idx < len(weights) else invest_pct / n_funds
            positions[code] = {
                "名称": name,
                "建议仓位": f"{w:.0%}",
                "建议金额": f"{total_capital * w:.1f}万",
            }

        # 验证总和
        total_invested = sum(w for w in weights.values)
        # 微调确保总和=100%
        remainder = 1.0 - total_invested - cash_pct

        return {
            "positions": positions,
            "现金仓位": f"{cash_pct:.0%}",
            "权益仓位": f"{invest_pct:.0%}",
            "总投入比例": f"{(total_invested + cash_pct):.0%}",
        }


# ======================================================================
# 5. 综合预测引擎
# ======================================================================

class ForecastEngine:
    """综合预测引擎：整合多种预测方法"""

    def __init__(self):
        self.arima = ARIMAForecaster()
        self.garch = GARCHForecaster()
        self.mc = MonteCarloSimulator()

    def predict_fund(self, nav_df: pd.DataFrame, fund_code: str) -> dict:
        """对单只基金进行综合预测"""
        if nav_df is None or nav_df.empty or len(nav_df) < 60:
            return {"error": "数据不足"}

        nav_series = nav_df["nav"].astype(float)
        returns = nav_series.pct_change().dropna()

        result = {"基金代码": fund_code}

        # ARIMA预测
        arima_result = self.arima.forecast(nav_series, horizon=120)
        if "error" not in arima_result:
            result["ARIMA预测"] = arima_result

        # GARCH波动率
        garch_result = self.garch.forecast_volatility(returns, horizon=120)
        if "error" not in garch_result:
            result["GARCH波动率"] = garch_result

        # 蒙特卡洛模拟
        mc_result = self.mc.simulate(nav_series, n_sims=5000, horizon=120)
        if "error" not in mc_result:
            result["蒙特卡洛预测"] = mc_result

        return result
