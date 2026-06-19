# -*- coding: utf-8 -*-
"""
阶段三：板块配置与基金推荐模块
- 宏观经济周期判断（普林格周期简化版）
- 行业轮动信号
- 板块基金精选
"""

import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)

# ======================================================================
# 1. 宏观经济周期判断
# ======================================================================

class MacroCycleAnalyzer:
    """基于普林格周期的宏观分析"""

    # 普林格周期六阶段定义
    CYCLES = {
        1: {"名称": "衰退期", "经济": "收缩", "通胀": "下降", "推荐资产": "债券", "推荐板块": ["消费", "医药", "公用事业"]},
        2: {"名称": "复苏早期", "经济": "收缩", "通胀": "见底", "推荐资产": "债券/股票", "推荐板块": ["科技", "新能源", "金融"]},
        3: {"名称": "复苏中期", "经济": "扩张", "通胀": "温和", "推荐资产": "股票", "推荐板块": ["科技", "消费", "新能源"]},
        4: {"名称": "过热期", "经济": "扩张", "通胀": "上升", "推荐资产": "商品/股票", "推荐板块": ["资源", "有色", "能源"]},
        5: {"名称": "滞胀期", "经济": "收缩", "通胀": "上升", "推荐资产": "现金", "推荐板块": ["医药", "公用事业", "必需消费"]},
        6: {"名称": "衰退后期", "经济": "收缩", "通胀": "高位回落", "推荐资产": "债券", "推荐板块": ["消费", "医药", "债券基金"]},
    }

    def analyze_cycle(self, macro_data: dict) -> dict:
        """
        基于GDP增速、CPI、PMI判断当前所处周期阶段
        """
        gdp_growth = None
        cpi_latest = None
        pmi_latest = None

        # 提取最新GDP增速
        if "gdp" in macro_data and not macro_data["gdp"].empty:
            try:
                gdp_df = macro_data["gdp"]
                # akshare返回的GDP数据可能有不同格式
                for col in gdp_df.columns:
                    if "累计同比" in str(col) or "同比" in str(col) or "累计同比增长" in str(col):
                        vals = pd.to_numeric(gdp_df[col], errors="coerce").dropna()
                        if len(vals) > 0:
                            gdp_growth = vals.iloc[-1]
                            break
                if gdp_growth is None:
                    # 尝试数值列
                    numeric_cols = gdp_df.select_dtypes(include=[np.number]).columns
                    if len(numeric_cols) > 0:
                        gdp_growth = gdp_df[numeric_cols[0]].dropna().iloc[-1]
            except Exception as e:
                logger.warning(f"GDP数据解析异常: {e}")

        # 提取最新CPI
        if "cpi" in macro_data and not macro_data["cpi"].empty:
            try:
                cpi_df = macro_data["cpi"]
                numeric_cols = cpi_df.select_dtypes(include=[np.number]).columns
                if len(numeric_cols) > 0:
                    cpi_latest = cpi_df[numeric_cols[-1]].dropna().iloc[-1]
                else:
                    for col in cpi_df.columns:
                        if "同比" in str(col) or "全国" in str(col):
                            vals = pd.to_numeric(cpi_df[col], errors="coerce").dropna()
                            if len(vals) > 0:
                                cpi_latest = vals.iloc[-1]
                                break
            except Exception as e:
                logger.warning(f"CPI数据解析异常: {e}")

        # 提取最新PMI
        if "pmi" in macro_data and not macro_data["pmi"].empty:
            try:
                pmi_df = macro_data["pmi"]
                numeric_cols = pmi_df.select_dtypes(include=[np.number]).columns
                if len(numeric_cols) > 0:
                    pmi_latest = pmi_df[numeric_cols[-1]].dropna().iloc[-1]
                else:
                    for col in pmi_df.columns:
                        if "制造业" in str(col) or "PMI" in str(col).upper():
                            vals = pd.to_numeric(pmi_df[col], errors="coerce").dropna()
                            if len(vals) > 0:
                                pmi_latest = vals.iloc[-1]
                                break
            except Exception as e:
                logger.warning(f"PMI数据解析异常: {e}")

        # 周期判断逻辑
        cycle_phase = self._determine_cycle(gdp_growth, cpi_latest, pmi_latest)

        return {
            "周期阶段": cycle_phase,
            "周期名称": self.CYCLES[cycle_phase]["名称"],
            "GDP增速": gdp_growth,
            "CPI": cpi_latest,
            "PMI": pmi_latest,
            "推荐板块": self.CYCLES[cycle_phase]["推荐板块"],
            "推荐资产": self.CYCLES[cycle_phase]["推荐资产"],
            "经济状态": self.CYCLES[cycle_phase]["经济"],
            "通胀状态": self.CYCLES[cycle_phase]["通胀"],
        }

    def _determine_cycle(self, gdp_growth, cpi, pmi) -> int:
        """根据宏观指标判断周期阶段"""
        # 默认假设当前处于复苏中期
        # 基于实际数据进行调整
        economic_expansion = True
        inflation_rising = False

        if gdp_growth is not None:
            economic_expansion = gdp_growth > 4.5

        if pmi is not None:
            economic_expansion = economic_expansion and (pmi > 50)

        if cpi is not None:
            inflation_rising = cpi > 2.5

        if economic_expansion and not inflation_rising:
            return 3  # 复苏中期
        elif economic_expansion and inflation_rising:
            return 4  # 过热期
        elif not economic_expansion and not inflation_rising:
            return 1  # 衰退期
        elif not economic_expansion and inflation_rising:
            return 5  # 滞胀期
        else:
            return 3  # 默认复苏中期


# ======================================================================
# 2. 行业轮动信号
# ======================================================================

class SectorRotationAnalyzer:
    """行业轮动分析"""

    # 板块与基金关键词映射
    SECTOR_KEYWORDS = {
        "科技/TMT": ["科技", "信息", "电子", "半导体", "芯片", "人工智能", "AI", "TMT", "计算机", "软件", "通信"],
        "新能源": ["新能源", "光伏", "锂电", "储能", "碳中和", "清洁能源", "风电", "太阳能"],
        "消费": ["消费", "食品", "饮料", "白酒", "家电", "零售", "品牌"],
        "医药": ["医药", "医疗", "健康", "生物", "创新药", "医疗器械"],
        "金融": ["金融", "银行", "证券", "保险", "非银"],
        "资源/周期": ["资源", "有色", "煤炭", "钢铁", "化工", "周期", "矿业"],
        "先进制造": ["制造", "军工", "高端装备", "机器人", "汽车", "智能"],
    }

    def analyze_sector_momentum(self, sector_data: pd.DataFrame) -> pd.DataFrame:
        """分析行业板块动量"""
        if sector_data.empty:
            return pd.DataFrame()

        logger.info("分析行业板块动量...")
        return sector_data

    def match_fund_to_sector(self, fund_name: str) -> str:
        """将基金匹配到对应板块"""
        for sector, keywords in self.SECTOR_KEYWORDS.items():
            for kw in keywords:
                if kw in fund_name:
                    return sector
        return "其他/综合"


# ======================================================================
# 3. 基金精选推荐
# ======================================================================

class FundSelector:
    """基金精选推荐引擎"""

    def __init__(self):
        self.sector_analyzer = SectorRotationAnalyzer()

    def select_top_funds(
        self,
        evaluation_results: list,
        recommended_sectors: list,
        top_n: int = 2,
    ) -> pd.DataFrame:
        """
        在推荐板块中精选评分最高的基金
        evaluation_results: 评估结果列表(dict)
        recommended_sectors: 推荐板块列表
        top_n: 每个板块挑选数量
        """
        if not evaluation_results:
            return pd.DataFrame()

        df = pd.DataFrame(evaluation_results)

        # 添加板块标签
        if "基金名称" in df.columns:
            df["板块"] = df["基金名称"].apply(lambda x: self.sector_analyzer.match_fund_to_sector(str(x)))
        else:
            df["板块"] = "其他/综合"

        # 去重：同一基金A/C份额只保留得分更高的
        if "基金名称" in df.columns:
            # 提取基金核心名称（去掉A/C/E等后缀）
            import re
            def core_name(name):
                name = str(name).strip()
                name = re.sub(r'[A-Z]$', '', name)
                name = re.sub(r'[A-Z]$', '', name)
                return name
            df["核心名称"] = df["基金名称"].apply(core_name)
            df = df.sort_values("综合得分", ascending=False)
            df = df.drop_duplicates(subset=["核心名称"], keep="first")
            df = df.drop(columns=["核心名称"])

        # 按综合得分排序
        df = df.sort_values("综合得分", ascending=False)

        # 第一步：尝试从推荐板块中匹配
        selected_codes = set()
        selected = []

        for sector in recommended_sectors:
            matched = self._match_sector_funds(df, sector, selected_codes)
            if matched is not None and len(matched) > 0:
                matched = matched.head(top_n).copy()
                matched["推荐板块"] = sector
                selected.append(matched)
                selected_codes.update(matched["基金代码"].values)

        # 第二步：如果匹配不足，从全局最优中补充（不重复）
        total_selected = sum(len(s) for s in selected) if selected else 0
        target = len(recommended_sectors) * top_n

        if total_selected < target:
            remaining = df[~df["基金代码"].isin(selected_codes)].copy()
            remaining = remaining.sort_values("综合得分", ascending=False)
            extra = remaining.head(target - total_selected).copy()
            extra["推荐板块"] = "综合优选"
            selected.append(extra)
            selected_codes.update(extra["基金代码"].values)

        if selected:
            result = pd.concat(selected, ignore_index=True)
            return result
        return pd.DataFrame()

    def _match_sector_funds(self, df: pd.DataFrame, sector: str, exclude_codes: set) -> pd.DataFrame:
        """匹配板块内的基金"""
        mask = pd.Series([False] * len(df))

        for kw_sector, kws in self.sector_analyzer.SECTOR_KEYWORDS.items():
            if sector in kw_sector or any(s in kw_sector for s in [sector]):
                if "基金名称" in df.columns:
                    for kw in kws:
                        mask = mask | df["基金名称"].astype(str).str.contains(kw, na=False)
                if "板块" in df.columns:
                    mask = mask | df["板块"].astype(str).str.contains(sector, na=False)

        # 额外尝试直接匹配
        if "基金名称" in df.columns:
            mask = mask | df["基金名称"].astype(str).str.contains(sector, na=False)

        matched = df[mask & ~df["基金代码"].isin(exclude_codes)].copy()
        return matched.sort_values("综合得分", ascending=False)

    def generate_recommendation_reasons(self, fund_row: dict) -> str:
        """生成推荐理由（包含风险警示）"""
        reasons = []
        warnings = []  # 【修复】新增风险警示

        sharpe = fund_row.get("夏普比率", 0)
        if sharpe and sharpe > 1.0:
            reasons.append(f"夏普比率优秀({sharpe:.2f})")
        elif sharpe and sharpe > 0.5:
            reasons.append(f"夏普比率良好({sharpe:.2f})")

        max_dd = fund_row.get("最大回撤", 0)
        if max_dd and abs(max_dd) < 0.15:
            reasons.append(f"回撤控制优异({max_dd:.1%})")
        elif max_dd and abs(max_dd) < 0.25:
            reasons.append(f"回撤控制较好({max_dd:.1%})")
        elif max_dd and abs(max_dd) >= 0.30:
            # 【修复】大回撤明确警示
            warnings.append(f"⚠历史最大回撤{max_dd:.1%}，高风险")

        alpha = fund_row.get("詹森Alpha", 0)
        if alpha and alpha > 0.02:
            reasons.append(f"具有显著正Alpha({alpha:.2%})")

        mom = fund_row.get("综合动量得分", 0)
        if mom and mom > 0:
            reasons.append("近期上涨趋势确立")

        rsi = fund_row.get("RSI_14", 50)
        if rsi and 40 < rsi < 65:
            reasons.append(f"RSI处于健康区间({rsi:.0f})")
        elif rsi and rsi > 70:
            warnings.append("⚠RSI偏高，短期或有回调风险")

        calmar = fund_row.get("卡玛比率", 0)
        if calmar and calmar > 1.5:
            reasons.append(f"卡玛比率突出({calmar:.2f})")

        vol = fund_row.get("年化波动率", 0)
        if vol and vol > 0.30:
            warnings.append(f"⚠年化波动率{vol:.1%}，波动较大")

        # 【修复】基金名称中的锁定期提示
        fund_name = str(fund_row.get("基金名称", ""))
        if "持有期" in fund_name or "封闭" in fund_name:
            warnings.append("⚠存在持有期限制，期间无法赎回")

        if not reasons:
            reasons.append("综合评分排名靠前")

        result = "；".join(reasons)
        if warnings:
            result += " | " + "；".join(warnings)
        return result
