# -*- coding: utf-8 -*-
"""
阶段二：多维模型评估与筛选模块
- 风险调整收益评估（夏普、索提诺、最大回撤、詹森Alpha）
- 趋势与动量评估
- 机器学习预测（LightGBM）
- 业绩归因分析
"""

import pandas as pd
import numpy as np
from scipy import stats
import logging

logger = logging.getLogger(__name__)

# ======================================================================
# 1. 风险调整收益指标
# ======================================================================

def calc_annual_return(nav_series: pd.Series, trading_days: int = 244) -> float:
    """年化收益率"""
    if len(nav_series) < 2:
        return np.nan
    total_return = nav_series.iloc[-1] / nav_series.iloc[0] - 1
    years = len(nav_series) / trading_days
    if years <= 0:
        return np.nan
    return (1 + total_return) ** (1 / years) - 1


def calc_max_drawdown(nav_series: pd.Series) -> float:
    """最大回撤"""
    if len(nav_series) < 2:
        return np.nan
    cummax = nav_series.cummax()
    drawdown = (nav_series - cummax) / cummax
    return drawdown.min()


def calc_sharpe_ratio(returns: pd.Series, rf: float = 0.02, trading_days: int = 244) -> float:
    """夏普比率"""
    if len(returns) < 2 or returns.std() == 0:
        return np.nan
    excess = returns - rf / trading_days
    return np.sqrt(trading_days) * excess.mean() / excess.std()


def calc_sortino_ratio(returns: pd.Series, rf: float = 0.02, trading_days: int = 244) -> float:
    """索提诺比率"""
    if len(returns) < 2:
        return np.nan
    excess = returns - rf / trading_days
    downside = returns[returns < 0]
    if len(downside) == 0 or downside.std() == 0:
        return np.nan
    return np.sqrt(trading_days) * excess.mean() / downside.std()


def calc_calmar_ratio(nav_series: pd.Series, trading_days: int = 244) -> float:
    """卡玛比率"""
    ann_ret = calc_annual_return(nav_series, trading_days)
    max_dd = abs(calc_max_drawdown(nav_series))
    if max_dd == 0:
        return np.nan
    return ann_ret / max_dd


def calc_jensen_alpha(fund_returns: pd.Series, benchmark_returns: pd.Series, rf: float = 0.02) -> float:
    """詹森Alpha"""
    if len(fund_returns) < 10:
        return np.nan
    # 对齐日期
    aligned = pd.concat([fund_returns, benchmark_returns], axis=1).dropna()
    if len(aligned) < 10:
        return np.nan
    aligned.columns = ["fund", "bench"]
    # CAPM回归
    slope, intercept, r_value, p_value, std_err = stats.linregress(aligned["bench"], aligned["fund"])
    beta = slope
    alpha = intercept * 244 - rf * (1 - beta)
    return alpha


def calc_information_ratio(fund_returns: pd.Series, benchmark_returns: pd.Series, trading_days: int = 244) -> float:
    """信息比率"""
    aligned = pd.concat([fund_returns, benchmark_returns], axis=1).dropna()
    if len(aligned) < 10:
        return np.nan
    aligned.columns = ["fund", "bench"]
    active_return = aligned["fund"] - aligned["bench"]
    tracking_error = active_return.std() * np.sqrt(trading_days)
    if tracking_error == 0:
        return np.nan
    return active_return.mean() * trading_days / (tracking_error)


def calc_volatility(returns: pd.Series, trading_days: int = 244) -> float:
    """年化波动率"""
    if len(returns) < 2:
        return np.nan
    return returns.std() * np.sqrt(trading_days)


def calc_risk_metrics(nav_series: pd.Series, benchmark_nav: pd.Series = None, rf: float = 0.02) -> dict:
    """
    计算完整风险指标套件
    """
    returns = nav_series.pct_change().dropna()
    bench_returns = benchmark_nav.pct_change().dropna() if benchmark_nav is not None else None

    metrics = {
        "年化收益率": calc_annual_return(nav_series),
        "年化波动率": calc_volatility(returns),
        "最大回撤": calc_max_drawdown(nav_series),
        "夏普比率": calc_sharpe_ratio(returns, rf),
        "索提诺比率": calc_sortino_ratio(returns, rf),
        "卡玛比率": calc_calmar_ratio(nav_series),
    }

    if bench_returns is not None:
        metrics["詹森Alpha"] = calc_jensen_alpha(returns, bench_returns, rf)
        metrics["信息比率"] = calc_information_ratio(returns, bench_returns)
        # Beta
        aligned = pd.concat([returns, bench_returns], axis=1).dropna()
        if len(aligned) > 10:
            aligned.columns = ["f", "b"]
            cov_matrix = np.cov(aligned["f"], aligned["b"])
            metrics["Beta"] = cov_matrix[0, 1] / cov_matrix[1, 1] if cov_matrix[1, 1] != 0 else np.nan
        else:
            metrics["Beta"] = np.nan
            metrics["詹森Alpha"] = np.nan
            metrics["信息比率"] = np.nan

    return metrics


# ======================================================================
# 2. 趋势与动量评估
# ======================================================================

def calc_momentum_score(nav_series: pd.Series, windows: list = [20, 60, 120]) -> dict:
    """
    动量评分：多窗口加权回归斜率 + 均线信号
    """
    scores = {}
    log_nav = np.log(nav_series.dropna().values)

    for w in windows:
        if len(log_nav) < w:
            scores[f"momentum_{w}d"] = np.nan
            scores[f"ma_signal_{w}d"] = np.nan
            continue

        recent = log_nav[-w:]
        x = np.arange(w)
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, recent)
        # 斜率 * R^2 作为趋势质量得分
        scores[f"momentum_{w}d"] = slope * (r_value ** 2)
        # 均线信号：当前净值 vs 均线
        ma = nav_series.iloc[-w:].mean()
        current = nav_series.iloc[-1]
        scores[f"ma_signal_{w}d"] = (current - ma) / ma

    # 综合动量得分
    valid_momentum = [v for k, v in scores.items() if k.startswith("momentum") and not np.isnan(v)]
    scores["综合动量得分"] = np.mean(valid_momentum) if valid_momentum else np.nan

    return scores


def calc_technical_indicators(nav_series: pd.Series) -> dict:
    """技术指标计算"""
    indicators = {}

    # MACD
    ema12 = nav_series.ewm(span=12, adjust=False).mean()
    ema26 = nav_series.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    macd_hist = 2 * (dif - dea)

    indicators["MACD_DIF"] = dif.iloc[-1] if len(dif) > 0 else np.nan
    indicators["MACD_DEA"] = dea.iloc[-1] if len(dea) > 0 else np.nan
    indicators["MACD_柱"] = macd_hist.iloc[-1] if len(macd_hist) > 0 else np.nan
    indicators["MACD_金叉"] = 1 if (len(macd_hist) >= 2 and macd_hist.iloc[-1] > 0 and macd_hist.iloc[-2] <= 0) else 0

    # RSI (14日)
    delta = nav_series.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    indicators["RSI_14"] = rsi.iloc[-1] if len(rsi) > 0 else np.nan

    # 布林带位置
    ma20 = nav_series.rolling(20).mean()
    std20 = nav_series.rolling(20).std()
    upper = ma20 + 2 * std20
    lower = ma20 - 2 * std20
    if len(nav_series) > 20 and (upper.iloc[-1] - lower.iloc[-1]) != 0:
        indicators["布林带位置"] = (nav_series.iloc[-1] - lower.iloc[-1]) / (upper.iloc[-1] - lower.iloc[-1])
    else:
        indicators["布林带位置"] = np.nan

    return indicators


# ======================================================================
# 3. 综合评分体系
# ======================================================================

def compute_composite_score(risk_metrics: dict, momentum: dict, tech_indicators: dict) -> dict:
    """
    综合评分：风险调整收益(40%) + 动量趋势(30%) + 技术指标(30%)
    """
    scores = {}

    # 风险调整收益得分 (0-100)
    sharpe_score = min(max((risk_metrics.get("夏普比率", 0) or 0) * 40, 0), 100)
    sortino_score = min(max((risk_metrics.get("索提诺比率", 0) or 0) * 30, 0), 100)
    max_dd = risk_metrics.get("最大回撤", 0) or 0
    dd_score = max(100 + max_dd * 200, 0)  # 回撤越小分越高
    risk_score = 0.4 * sharpe_score + 0.3 * sortino_score + 0.3 * dd_score
    scores["风险调整收益得分"] = risk_score

    # 动量得分
    mom_score = momentum.get("综合动量得分", 0)
    if mom_score is None or np.isnan(mom_score):
        mom_score = 0
    scores["动量趋势得分"] = min(max(mom_score * 5000 + 50, 0), 100)

    # 技术指标得分
    macd_score = 60 if tech_indicators.get("MACD_金叉", 0) == 1 else 40
    rsi = tech_indicators.get("RSI_14", 50) or 50
    rsi_score = max(100 - abs(rsi - 55) * 2, 0)  # 55附近最优
    boll = tech_indicators.get("布林带位置", 0.5) or 0.5
    boll_score = max(100 - abs(boll - 0.4) * 150, 0)
    tech_score = 0.35 * macd_score + 0.35 * rsi_score + 0.3 * boll_score
    scores["技术指标得分"] = tech_score

    # 综合得分
    scores["综合得分"] = 0.4 * risk_score + 0.3 * scores["动量趋势得分"] + 0.3 * tech_score

    return scores


# ======================================================================
# 4. 基金批量评估
# ======================================================================

def evaluate_fund(fund_code: str, nav_df: pd.DataFrame, benchmark_nav: pd.Series = None) -> dict:
    """对单只基金进行完整评估"""
    if nav_df is None or nav_df.empty or len(nav_df) < 60:
        return None

    nav_series = nav_df["nav"].astype(float)
    nav_series.index = nav_df.index

    # 风险指标
    risk_metrics = calc_risk_metrics(nav_series, benchmark_nav)

    # 动量
    momentum = calc_momentum_score(nav_series)

    # 技术指标
    tech_indicators = calc_technical_indicators(nav_series)

    # 综合评分
    composite = compute_composite_score(risk_metrics, momentum, tech_indicators)

    result = {"基金代码": fund_code}
    result.update(risk_metrics)
    result.update(momentum)
    result.update(tech_indicators)
    result.update(composite)

    return result
