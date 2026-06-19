# -*- coding: utf-8 -*-
"""
量化投研分析系统 - 主程序
基金投资选择与走势预测全流程
"""

import sys
import os
import time
import logging
import warnings

# ======================================================================
# 【关键修复】打包环境下的 SSL 证书与路径处理
# ======================================================================
def _get_base_dir():
    """获取程序运行时的基础目录（兼容打包和非打包环境）"""
    if getattr(sys, 'frozen', False):
        # 打包后: sys._MEIPASS 是临时解压目录
        return sys._MEIPASS
    return os.path.dirname(os.path.abspath(__file__))

def _get_output_dir():
    """获取输出目录（报告和日志存放处）"""
    if getattr(sys, 'frozen', False):
        # 打包后: 使用 exe 所在目录
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))

def _fix_ssl_certs():
    """修复打包环境下的 SSL 证书路径"""
    if not getattr(sys, 'frozen', False):
        return  # 非打包环境不需要修复
    
    base = _get_base_dir()
    
    # 尝试多种可能的证书路径
    cert_paths = [
        os.path.join(base, 'certifi', 'cacert.pem'),
        os.path.join(base, 'certifi', 'certifi', 'cacert.pem'),
        os.path.join(base, 'cacert.pem'),
    ]
    
    for cert_path in cert_paths:
        if os.path.exists(cert_path):
            os.environ['SSL_CERT_FILE'] = cert_path
            os.environ['REQUESTS_CA_BUNDLE'] = cert_path
            os.environ['CURL_CA_BUNDLE'] = cert_path
            print(f"[SSL] 证书路径已设置: {cert_path}")
            return
    
    # 如果都找不到，尝试用 certifi 动态获取
    try:
        import certifi
        cert_path = certifi.where()
        if cert_path and os.path.exists(cert_path):
            os.environ['SSL_CERT_FILE'] = cert_path
            os.environ['REQUESTS_CA_BUNDLE'] = cert_path
            os.environ['CURL_CA_BUNDLE'] = cert_path
            print(f"[SSL] 证书路径已设置(certifi): {cert_path}")
    except Exception:
        pass

# 在导入其他模块前执行修复
BASE_DIR = _get_base_dir()
OUTPUT_DIR = _get_output_dir()
_fix_ssl_certs()

import pandas as pd
import numpy as np
from datetime import datetime

warnings.filterwarnings("ignore")

# 确保项目路径可导入
sys.path.insert(0, BASE_DIR)

from data_acquisition import DataAcquisition
from quant_analysis import evaluate_fund, calc_risk_metrics
from sector_allocation import MacroCycleAnalyzer, SectorRotationAnalyzer, FundSelector
from forecast import ForecastEngine, RiskManager

# 日志配置
_log_file = os.path.join(OUTPUT_DIR, "fund_research.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(_log_file, encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

# ======================================================================
# 全局配置
# ======================================================================
CONFIG = {
    "risk_free_rate": 0.02,        # 无风险利率
    "max_funds_to_evaluate": 40,   # 最大评估基金数量（控制运行时间）
    "top_per_sector": 2,           # 每个板块精选数量
    "mc_simulations": 3000,        # 蒙特卡洛模拟次数
    "forecast_horizon": 120,       # 预测天数
}


# ======================================================================
# 第一步：数据采集与初筛
# ======================================================================
def step1_data_collection() -> dict:
    """阶段一：数据采集"""
    logger.info("=" * 60)
    logger.info("【阶段一】数据采集与清洗")
    logger.info("=" * 60)

    da = DataAcquisition()
    data = {}

    # 1. 获取基金排名（用于初筛）
    all_rankings = []
    for fund_type in ["股票型", "混合型", "指数型"]:
        try:
            df = da.get_fund_ranking(fund_type)
            if not df.empty:
                df["基金类型"] = fund_type
                all_rankings.append(df)
                logger.info(f"  {fund_type}: {len(df)} 只基金")
            time.sleep(1.5)
        except Exception as e:
            logger.warning(f"  获取{fund_type}排名失败: {e}")

    if all_rankings:
        data["fund_ranking"] = pd.concat(all_rankings, ignore_index=True)
    else:
        logger.error("未获取到任何基金数据，请检查网络连接")
        return None

    # 2. 获取宽基指数（沪深300作为基准）
    benchmark_df = da.get_index_data("000300", period="3")
    data["benchmark"] = benchmark_df

    # 3. 宏观数据
    data["macro"] = da.get_macro_data()

    # 4. 行业指数
    data["sectors"] = da.get_sector_indices()

    return data


# ======================================================================
# 第二步：候选基金筛选
# ======================================================================
def step2_candidate_selection(data: dict) -> list:
    """从排名数据中筛选候选基金"""
    logger.info("=" * 60)
    logger.info("【候选筛选】从排名数据中筛选候选基金")
    logger.info("=" * 60)

    ranking_df = data.get("fund_ranking", pd.DataFrame())
    if ranking_df.empty:
        return []

    # 打印排名表的列名，方便调试
    logger.info(f"  排名数据列名: {list(ranking_df.columns)}")
    logger.info(f"  排名数据总量: {len(ranking_df)} 只")

    # 尝试找到收益率相关列
    return_col_candidates = [
        "近1年", "近1年收益率", "近一年", "近一年收益率",
        "今年以来", "今年以来收益率", "近3年", "近3年收益率",
    ]
    return_col = None
    for c in return_col_candidates:
        if c in ranking_df.columns:
            return_col = c
            break

    # 基金代码列
    code_col = None
    for c in ["基金代码", "代码"]:
        if c in ranking_df.columns:
            code_col = c
            break

    # 基金名称列
    name_col = None
    for c in ["基金简称", "基金名称", "名称"]:
        if c in ranking_df.columns:
            name_col = c
            break

    if code_col is None:
        logger.error(f"无法找到基金代码列，可用列: {list(ranking_df.columns)}")
        return []

    # 去重（同一基金可能有多个份额）
    ranking_df = ranking_df.drop_duplicates(subset=[code_col])

    # 如果有收益率列，按收益率排序取前N只
    if return_col:
        ranking_df[return_col] = pd.to_numeric(ranking_df[return_col], errors="coerce")
        ranking_df = ranking_df.dropna(subset=[return_col])
        ranking_df = ranking_df.sort_values(return_col, ascending=False)

    # 取前N只候选基金
    candidates = []
    max_candidates = CONFIG["max_funds_to_evaluate"]

    for _, row in ranking_df.head(max_candidates).iterrows():
        code = str(row[code_col]).strip()
        name = str(row[name_col]) if name_col and name_col in row.index else code
        fund_type = row.get("基金类型", "未知")
        ret_1y = row.get(return_col, None) if return_col else None

        candidates.append({
            "基金代码": code,
            "基金名称": name,
            "基金类型": fund_type,
            "近1年收益率_排名": ret_1y,
        })

    logger.info(f"  筛选出 {len(candidates)} 只候选基金进行深度评估")
    return candidates


# ======================================================================
# 第三步：深度评估
# ======================================================================
def step3_deep_evaluation(candidates: list, data: dict) -> list:
    """阶段二：多维模型深度评估"""
    logger.info("=" * 60)
    logger.info("【阶段二】多维模型评估与筛选")
    logger.info("=" * 60)

    da = DataAcquisition()
    evaluation_results = []

    # 准备基准净值序列
    benchmark_nav = None
    bench_df = data.get("benchmark")
    if bench_df is not None and not bench_df.empty and "close" in bench_df.columns:
        benchmark_nav = bench_df["close"].astype(float)
        benchmark_nav = benchmark_nav.reset_index(drop=True)

    total = len(candidates)
    for idx, fund in enumerate(candidates):
        code = fund["基金代码"]
        name = fund.get("基金名称", code)
        logger.info(f"  [{idx+1}/{total}] 评估基金: {code} {name}")

        try:
            # 获取净值历史
            nav_df = da.get_fund_nav_history(code, period="3")
            time.sleep(0.8)

            if nav_df is None or nav_df.empty or len(nav_df) < 60:
                logger.info(f"    -> 数据不足，跳过")
                continue

            # 准备基准（对齐长度）
            bench_aligned = None
            if benchmark_nav is not None:
                bench_len = min(len(benchmark_nav), len(nav_df))
                bench_aligned = benchmark_nav.iloc[-bench_len:].reset_index(drop=True)
                fund_nav_aligned = nav_df["nav"].iloc[-bench_len:].reset_index(drop=True)
            else:
                fund_nav_aligned = nav_df["nav"].reset_index(drop=True)

            # 评估
            result = evaluate_fund(code, nav_df, bench_aligned)

            if result is not None:
                result["基金名称"] = name
                result["基金类型"] = fund.get("基金类型", "未知")
                if fund.get("近1年收益率_排名") is not None:
                    result["近1年收益率_排名"] = fund["近1年收益率_排名"]
                evaluation_results.append(result)
                score = result.get("综合得分", 0)
                sharpe = result.get("夏普比率", "N/A")
                max_dd = result.get("最大回撤", "N/A")
                logger.info(f"    -> 综合得分: {score:.1f}, 夏普: {sharpe}, 最大回撤: {max_dd}")
            else:
                logger.info(f"    -> 评估失败")

        except Exception as e:
            logger.warning(f"    -> 评估异常: {e}")
            continue

    logger.info(f"  成功评估 {len(evaluation_results)} 只基金")
    return evaluation_results


# ======================================================================
# 第四步：板块配置与精选
# ======================================================================
def step4_sector_allocation(evaluation_results: list, data: dict) -> dict:
    """阶段三：板块配置与基金精选"""
    logger.info("=" * 60)
    logger.info("【阶段三】板块配置与基金精选")
    logger.info("=" * 60)

    # 1. 宏观周期分析
    macro_analyzer = MacroCycleAnalyzer()
    cycle_result = macro_analyzer.analyze_cycle(data.get("macro", {}))
    logger.info(f"  宏观周期: {cycle_result['周期名称']} (阶段{cycle_result['周期阶段']})")
    logger.info(f"  经济状态: {cycle_result['经济状态']}, 通胀状态: {cycle_result['通胀状态']}")
    logger.info(f"  推荐板块: {cycle_result['推荐板块']}")
    logger.info(f"  推荐资产: {cycle_result['推荐资产']}")
    logger.info(f"  GDP增速: {cycle_result['GDP增速']}, CPI: {cycle_result['CPI']}, PMI: {cycle_result['PMI']}")

    # 2. 基金精选
    selector = FundSelector()
    recommended_sectors = cycle_result["推荐板块"]

    selected_funds = selector.select_top_funds(
        evaluation_results,
        recommended_sectors,
        top_n=CONFIG["top_per_sector"],
    )

    # 如果板块匹配不到足够基金，从全局选
    if selected_funds.empty or len(selected_funds) < 4:
        logger.info("  板块匹配基金不足，从全局最优中补充...")
        eval_df = pd.DataFrame(evaluation_results)
        eval_df = eval_df.sort_values("综合得分", ascending=False)
        # 去重A/C份额
        import re
        def _core_name(name):
            name = str(name).strip()
            name = re.sub(r'[A-Z]$', '', name)
            name = re.sub(r'[A-Z]$', '', name)
            return name
        eval_df["核心名称"] = eval_df["基金名称"].apply(_core_name) if "基金名称" in eval_df.columns else eval_df["基金代码"]
        eval_df = eval_df.drop_duplicates(subset=["核心名称"], keep="first")
        eval_df = eval_df.drop(columns=["核心名称"])
        # 排除已选的
        if not selected_funds.empty and "基金代码" in selected_funds.columns:
            existing = set(selected_funds["基金代码"].values)
            eval_df = eval_df[~eval_df["基金代码"].isin(existing)]
        extra = eval_df.head(max(6 - len(selected_funds), 2)).copy()
        extra["推荐板块"] = "综合优选"
        if selected_funds.empty:
            selected_funds = extra
        else:
            selected_funds = pd.concat([selected_funds, extra], ignore_index=True)

    # 最终去重
    selected_funds = selected_funds.drop_duplicates(subset=["基金代码"], keep="first")

    # 3. 生成推荐理由
    selector = FundSelector()
    selected_funds["推荐理由"] = selected_funds.apply(
        lambda row: selector.generate_recommendation_reasons(row.to_dict()), axis=1
    )

    logger.info(f"  精选 {len(selected_funds)} 只基金:")
    for _, row in selected_funds.iterrows():
        logger.info(f"    - {row.get('基金代码', 'N/A')} {row.get('基金名称', 'N/A')} "
                    f"(得分: {row.get('综合得分', 0):.1f})")

    return {
        "cycle": cycle_result,
        "selected_funds": selected_funds,
    }


# ======================================================================
# 第五步：走势预测
# ======================================================================
def step5_forecast(selected_funds: pd.DataFrame, data: dict) -> dict:
    """阶段四：走势预测与风控"""
    logger.info("=" * 60)
    logger.info("【阶段四】走势预测与风控")
    logger.info("=" * 60)

    da = DataAcquisition()
    forecaster = ForecastEngine()
    predictions = {}

    for _, row in selected_funds.iterrows():
        code = row.get("基金代码", "")
        name = row.get("基金名称", code)
        logger.info(f"  预测基金: {code} {name}")

        try:
            nav_df = da.get_fund_nav_history(code, period="3")
            time.sleep(0.8)

            if nav_df is not None and not nav_df.empty:
                pred = forecaster.predict_fund(nav_df, code)
                pred["基金名称"] = name
                predictions[code] = pred
            else:
                logger.warning(f"    -> 净值数据获取失败，跳过预测")
        except Exception as e:
            logger.warning(f"    -> 预测异常: {e}")

    # 风险评估
    risk_mgr = RiskManager()
    risk_assessment = risk_mgr.assess_portfolio_risk(selected_funds)
    position_suggestion = risk_mgr.suggest_position(selected_funds)

    return {
        "predictions": predictions,
        "risks": risk_assessment,
        "positions": position_suggestion,
    }


# ======================================================================
# 第六步：生成报告
# ======================================================================
def generate_report(
    cycle_result: dict,
    selected_funds: pd.DataFrame,
    forecast_result: dict,
    output_path: str = "fund_report.txt",
):
    """生成结构化投研报告（改进版：更诚实、更专业、更全面）"""
    logger.info("=" * 60)
    logger.info("【报告生成】正在生成投研报告...")
    logger.info("=" * 60)

    lines = []
    sep = "=" * 70
    sub_sep = "-" * 70

    lines.append(sep)
    lines.append("  基金投资选择与走势预测 —— 量化投研报告")
    lines.append(f"  生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("  数据来源: 东方财富(akshare) | 预测模型: ARIMA + EWMA + 蒙特卡洛")
    lines.append(sep)

    # ==================== 核心结论摘要 ====================
    lines.append("")
    lines.append("▎ 一、核心结论摘要")
    lines.append(sub_sep)

    cycle = cycle_result.get("cycle", {})
    sf = cycle_result.get("selected_funds", pd.DataFrame())

    rec_sectors = cycle.get("推荐板块", [])
    rec_asset = cycle.get("推荐资产", "N/A")

    lines.append(f"  当前宏观周期: {cycle.get('周期名称', 'N/A')}")
    lines.append(f"  理论推荐板块: {', '.join(rec_sectors) if rec_sectors else 'N/A'}")
    lines.append(f"  理论推荐资产: {rec_asset}")

    # 【修复】检查板块匹配度，明确揭示偏离
    actual_sectors = []
    if not sf.empty and "推荐板块" in sf.columns:
        actual_sectors = sf["推荐板块"].unique().tolist()
    has_sector_match = any(s in rec_sectors for s in actual_sectors)
    if not has_sector_match and rec_sectors:
        lines.append("")
        lines.append("  ⚠⚠ 配置偏离提示:")
        lines.append(f"    宏观周期建议配置 {', '.join(rec_sectors)} 等防御板块，")
        lines.append(f"    但候选基金池中无上述板块基金，实际推荐基金均为")
        lines.append(f"    综合评分优选的高收益基金（可能为成长/科技类），")
        lines.append(f"    与收缩周期防御配置思路存在偏离，请注意此风险。")
    lines.append("")

    # 推荐基金列表
    fund_codes = []
    if not sf.empty:
        for _, r in sf.iterrows():
            code = r.get("基金代码", "")
            name = r.get("基金名称", "")
            fund_codes.append(f"{code}({name[:8]})")
    lines.append(f"  实际推荐基金: {', '.join(fund_codes[:6])}")
    lines.append("")

    # ==================== 宏观与板块配置逻辑 ====================
    lines.append("▎ 二、宏观分析与板块配置逻辑")
    lines.append(sub_sep)
    lines.append(f"  GDP增速: {cycle.get('GDP增速', 'N/A')}%  |  CPI: {cycle.get('CPI', 'N/A')}  |  PMI: {cycle.get('PMI', 'N/A')}")
    lines.append(f"  经济状态: {cycle.get('经济状态', 'N/A')}  |  通胀状态: {cycle.get('通胀状态', 'N/A')}")
    lines.append(f"  周期判断: {cycle.get('周期名称', 'N/A')}  |  推荐资产: {rec_asset}")
    lines.append("")
    lines.append(f"  普林格周期模型分析:")
    lines.append(f"    当前经济处于{cycle.get('经济状态', '')}阶段，通胀{cycle.get('通胀状态', '')}。")
    if cycle.get("经济状态") == "收缩":
        lines.append(f"    理论上应收缩权益仓位，增配债券和防御板块({', '.join(rec_sectors)})。")
        lines.append(f"    但本报告候选池以主动管理型混合基金为主，未纳入债券基金，")
        lines.append(f"    实际推荐基金均为权益类，请根据自身风险承受能力决策。")
    else:
        lines.append(f"    建议重点配置{', '.join(rec_sectors)}板块，该类板块在当前周期具有较好风险收益比。")
    lines.append("")

    # ==================== 精选基金推荐列表 ====================
    lines.append("▎ 三、精选基金推荐列表")
    lines.append(sub_sep)

    if not sf.empty:
        header = f"  {'基金代码':<10} {'基金名称':<18} {'板块':<8} {'夏普':>6} {'最大回撤':>8} {'波动率':>8} {'得分':>6}"
        lines.append(header)
        lines.append("  " + "-" * 72)

        for _, row in sf.iterrows():
            code = str(row.get("基金代码", ""))[:10]
            name = str(row.get("基金名称", ""))[:16]
            sector = str(row.get("推荐板块", ""))[:8]
            sharpe = row.get("夏普比率", None)
            max_dd = row.get("最大回撤", None)
            vol = row.get("年化波动率", None)
            score = row.get("综合得分", None)

            sharpe_str = f"{sharpe:.2f}" if isinstance(sharpe, (int, float)) and not np.isnan(sharpe) else "N/A"
            dd_str = f"{max_dd:.1%}" if isinstance(max_dd, (int, float)) and not np.isnan(max_dd) else "N/A"
            vol_str = f"{vol:.1%}" if isinstance(vol, (int, float)) and not np.isnan(vol) else "N/A"
            score_str = f"{score:.1f}" if isinstance(score, (int, float)) and not np.isnan(score) else "N/A"

            lines.append(f"  {code:<10} {name:<18} {sector:<8} {sharpe_str:>6} {dd_str:>8} {vol_str:>8} {score_str:>6}")

        lines.append("")

        # 详细推荐理由（含风险警示）
        lines.append("  详细推荐理由与风险警示:")
        for _, row in sf.iterrows():
            code = row.get("基金代码", "")
            name = row.get("基金名称", "")
            reason = row.get("推荐理由", "综合评分靠前")
            lines.append(f"  ● {code} {name}:")
            lines.append(f"    {reason}")
    else:
        lines.append("  暂无推荐基金")
    lines.append("")

    # ==================== 走势预测与概率分析 ====================
    lines.append("▎ 四、走势预测与概率分析")
    lines.append(sub_sep)
    lines.append("  ⚠ 重要声明:")
    lines.append("    以下预测均为基于历史数据的统计模型推演，仅供研究参考。")
    lines.append("    ARIMA/GARCH/蒙特卡洛只能拟合历史走势，无法预判政策、地缘、")
    lines.append("    黑天鹅等突发事件。历史数据不代表未来收益。")
    lines.append("    A股偏股混合基金长期年化约 8-12%，短期大幅偏离均值属正常现象。")
    lines.append("")

    predictions = forecast_result.get("predictions", {})
    for code, pred in predictions.items():
        name = pred.get("基金名称", code)
        lines.append(f"  【{code} {name}】")

        # ARIMA
        arima = pred.get("ARIMA预测", {})
        if arima and "error" not in arima:
            r1m = arima.get("预测收益率_1个月")
            r3m = arima.get("预测收益率_3个月")
            if r1m is not None or r3m is not None:
                lines.append(f"    ARIMA趋势预测:")
                if r1m is not None:
                    lines.append(f"      1个月: {r1m:+.2%}")
                if r3m is not None:
                    lines.append(f"      3个月: {r3m:+.2%}")

        # 蒙特卡洛
        mc = pred.get("蒙特卡洛预测", {})
        if mc and "error" not in mc:
            lines.append(f"    蒙特卡洛模拟(95%置信区间):")
            for label in ["1个月", "3个月", "6个月"]:
                exp_ret = mc.get(f"预期收益率_{label}")
                upper = mc.get(f"95%置信上限_{label}")
                lower = mc.get(f"95%置信下限_{label}")
                prob = mc.get(f"上涨概率_{label}")
                if exp_ret is not None:
                    lines.append(
                        f"      {label}: 中位数 {exp_ret:+.2%} "
                        f"(区间: {lower:+.2%} ~ {upper:+.2%}, 上涨概率: {prob:.0%})"
                    )

        # GARCH
        garch = pred.get("GARCH波动率", {})
        if garch and "error" not in garch:
            lines.append(f"    年化波动率预测:")
            for label in ["1个月", "3个月", "6个月"]:
                vol = garch.get(f"预测波动率_{label}")
                if vol is not None:
                    lines.append(f"      {label}: {vol:.1%}")

        lines.append("")

    # ==================== 风险提示与仓位管理 ====================
    lines.append("▎ 五、风险提示与仓位管理建议")
    lines.append(sub_sep)

    risks = forecast_result.get("risks", {}).get("risks", [])
    if risks:
        lines.append("  风险识别:")
        for r in risks:
            lines.append(f"  ⚠ [{r['风险等级']}] {r['风险类型']}: {r['说明']}")
    lines.append("")

    positions = forecast_result.get("positions", {})
    if positions:
        lines.append("  仓位配置建议（基于风险平价简化模型）:")
        lines.append(f"    权益仓位上限: {positions.get('权益仓位', 'N/A')}")
        pos_detail = positions.get("positions", {})
        for code, info in pos_detail.items():
            lines.append(f"    {code} {info.get('名称', '')}: 仓位 {info.get('建议仓位', '')} ({info.get('建议金额', '')})")
        lines.append(f"    现金/债券仓位: {positions.get('现金仓位', 'N/A')}")
        lines.append(f"    总计: {positions.get('总投入比例', '100%')}")
        lines.append("")
        lines.append("  ※ 收缩周期下建议适当降低权益仓位，增配债券/货基/大额存单。")
        lines.append("  ※ 以上仓位仅为量化模型建议，实际配置请根据个人风险偏好调整。")
    lines.append("")

    # ==================== 投资建议 ====================
    lines.append("▎ 六、实操建议")
    lines.append(sub_sep)
    lines.append("  1. 本报告基于量化模型自动生成，建议结合基金定期报告、基金经理履历、")
    lines.append("     重仓股信息、基金规模等维度综合判断。")
    lines.append("  2. 不建议一次性全额买入，可分批建仓降低择时风险。")
    lines.append("  3. 建议定期(每季度)审视组合表现，动态调整配置比例。")
    lines.append("  4. 预测数据仅供参考，不构成买入建议。市场有风险，投资需谨慎。")
    lines.append("")

    # ==================== 免责声明 ====================
    lines.append(sep)
    lines.append("  免责声明")
    lines.append(sub_sep)
    lines.append("  本报告由量化模型自动生成，所有数据基于真实历史数据，所有预测结果均为")
    lines.append("  概率性推演。基金过往业绩不代表未来表现。本报告不构成任何投资建议，")
    lines.append("  不构成投资保本承诺。投资者应独立判断并自行承担投资风险。")
    lines.append("  正规券商/基金公司研报不会给出精确的短期收益预测，请理性看待本报告。")
    lines.append(sep)

    report_text = "\n".join(lines)

    # 保存报告
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    logger.info(f"  报告已保存至: {output_path}")
    return report_text


# ======================================================================
# 主流程
# ======================================================================
def main():
    start_time = time.time()

    logger.info("=" * 70)
    logger.info("  量化投研分析系统 启动")
    logger.info(f"  运行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    if getattr(sys, 'frozen', False):
        logger.info(f"  运行环境: 打包模式 (exe路径: {sys.executable})")
        logger.info(f"  输出目录: {OUTPUT_DIR}")
        logger.info(f"  SSL证书: {os.environ.get('SSL_CERT_FILE', '未设置')}")
    else:
        logger.info(f"  运行环境: 开发模式")
    logger.info("=" * 70)

    # 阶段一：数据采集
    data = step1_data_collection()
    if data is None:
        logger.error("数据采集失败，程序终止")
        return

    # 候选筛选
    candidates = step2_candidate_selection(data)
    if not candidates:
        logger.error("无候选基金，程序终止")
        return

    # 阶段二：深度评估
    evaluation_results = step3_deep_evaluation(candidates, data)
    if not evaluation_results:
        logger.error("评估结果为空，程序终止")
        return

    # 阶段三：板块配置
    allocation_result = step4_sector_allocation(evaluation_results, data)
    selected_funds = allocation_result["selected_funds"]

    # 阶段四：走势预测
    forecast_result = step5_forecast(selected_funds, data)

    # 生成报告（保存到输出目录）
    report_path = os.path.join(OUTPUT_DIR, "fund_report.txt")
    report = generate_report(allocation_result, selected_funds, forecast_result, output_path=report_path)

    # 同时打印到控制台
    print("\n")
    print(report)

    elapsed = time.time() - start_time
    logger.info(f"\n全流程完成，耗时 {elapsed:.1f} 秒")


if __name__ == "__main__":
    main()
