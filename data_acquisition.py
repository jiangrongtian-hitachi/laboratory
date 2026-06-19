# -*- coding: utf-8 -*-
"""
阶段一：数据采集与清洗模块
- 获取基金排名与基本信息
- 获取基金净值历史数据
- 获取宽基指数数据
- 获取宏观经济数据
"""

import akshare as ak
import pandas as pd
import numpy as np
import time
import logging
import requests
import os
from datetime import datetime, timedelta

# 确保打包环境下 requests 使用正确的 SSL 证书
if os.environ.get('SSL_CERT_FILE'):
    os.environ['REQUESTS_CA_BUNDLE'] = os.environ['SSL_CERT_FILE']
    os.environ['CURL_CA_BUNDLE'] = os.environ['SSL_CERT_FILE']

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class DataAcquisition:
    """数据采集与清洗"""

    def __init__(self):
        self.end_date = datetime.now().strftime("%Y%m%d")
        self.start_date_3y = (datetime.now() - timedelta(days=365 * 3)).strftime("%Y%m%d")
        self.start_date_5y = (datetime.now() - timedelta(days=365 * 5)).strftime("%Y%m%d")
        self.start_date_1y = (datetime.now() - timedelta(days=365)).strftime("%Y%m%d")

    # ------------------------------------------------------------------
    # 1. 基金排名数据（用于初筛）
    # ------------------------------------------------------------------
    def get_fund_ranking(self, fund_type: str = "股票型") -> pd.DataFrame:
        """
        获取公募基金排名数据
        fund_type: 股票型 / 混合型 / 指数型
        """
        logger.info(f"正在获取 {fund_type} 基金排名数据...")
        for attempt in range(3):
            try:
                df = ak.fund_open_fund_rank_em(symbol=fund_type)
                if df is not None and not df.empty:
                    logger.info(f"成功获取 {len(df)} 只 {fund_type} 基金排名数据")
                    return df
            except Exception as e:
                logger.warning(f"获取基金排名失败 (第{attempt+1}次): {e}")
                if attempt < 2:
                    time.sleep(2 * (attempt + 1))
        return pd.DataFrame()

    # ------------------------------------------------------------------
    # 2. 基金净值历史
    # ------------------------------------------------------------------
    def get_fund_nav_history(self, fund_code: str, period: str = "3") -> pd.DataFrame:
        """
        获取单只基金净值历史
        fund_code: 基金代码
        period: 获取年数 "1"/"3"/"5"
        """
        logger.info(f"正在获取基金 {fund_code} 净值历史...")
        start = getattr(self, f"start_date_{period}y", self.start_date_3y)
        for attempt in range(3):
            try:
                df = ak.fund_open_fund_info_em(symbol=fund_code, indicator="单位净值走势")
                if df is not None and not df.empty:
                    # API返回列: 净值日期, 单位净值, 日增长率
                    col_map = {}
                    for c in df.columns:
                        if "日期" in str(c) or "date" in str(c).lower():
                            col_map[c] = "date"
                        elif "净值" in str(c) and "累计" not in str(c):
                            col_map[c] = "nav"
                    df = df.rename(columns=col_map)
                    if "date" not in df.columns or "nav" not in df.columns:
                        # 回退：按位置取前两列
                        df.columns = ["date", "nav", "extra"] if len(df.columns) == 3 else ["date", "nav"]
                        df = df[["date", "nav"]]
                    else:
                        df = df[["date", "nav"]]
                    df["date"] = pd.to_datetime(df["date"])
                    df = df[(df["date"] >= start) & (df["date"] <= self.end_date)]
                    df = df.sort_values("date").reset_index(drop=True)
                    df["return"] = df["nav"].pct_change()
                    logger.info(f"基金 {fund_code} 获取 {len(df)} 条净值记录")
                    return df
                return df
            except Exception as e:
                logger.warning(f"获取基金 {fund_code} 净值历史失败 (第{attempt+1}次): {e}")
                if attempt < 2:
                    time.sleep(2 * (attempt + 1))
        return pd.DataFrame()

    # ------------------------------------------------------------------
    # 3. 宽基指数数据
    # ------------------------------------------------------------------
    def get_index_data(self, symbol: str = "000300", period: str = "3") -> pd.DataFrame:
        """
        获取宽基指数日K数据
        000300=沪深300, 000905=中证500, 000016=上证50, 399006=创业板指
        """
        logger.info(f"正在获取指数 {symbol} 数据...")
        start = getattr(self, f"start_date_{period}y", self.start_date_3y)
        for attempt in range(3):
            try:
                df = ak.stock_zh_index_daily(symbol=f"sh{symbol}" if symbol.startswith("0") else f"sz{symbol}")
                if df is not None and not df.empty:
                    df["date"] = pd.to_datetime(df["date"])
                    df = df[df["date"] >= start].reset_index(drop=True)
                    logger.info(f"指数 {symbol} 获取 {len(df)} 条记录")
                    return df
                return df
            except Exception as e:
                logger.warning(f"获取指数 {symbol} 失败 (第{attempt+1}次): {e}")
                if attempt < 2:
                    time.sleep(2 * (attempt + 1))
        return pd.DataFrame()

    # ------------------------------------------------------------------
    # 4. 行业指数数据
    # ------------------------------------------------------------------
    def get_sector_indices(self) -> pd.DataFrame:
        """获取申万一级行业指数实时行情"""
        logger.info("正在获取行业指数数据...")
        try:
            df = ak.index_board_sw_sina()
            logger.info(f"获取 {len(df)} 个行业指数")
            return df
        except Exception as e:
            logger.warning(f"获取行业指数失败: {e}")
            # 备用方案
            try:
                df = ak.stock_board_industry_name_em()
                logger.info(f"(备用)获取 {len(df)} 个行业板块")
                return df
            except Exception as e2:
                logger.warning(f"备用行业数据也失败: {e2}")
            return pd.DataFrame()

    # ------------------------------------------------------------------
    # 5. 宏观经济数据
    # ------------------------------------------------------------------
    def get_macro_data(self) -> dict:
        """获取宏观经济指标"""
        macro = {}
        # GDP
        try:
            gdp = ak.macro_china_gdp_yearly()
            macro["gdp"] = gdp
            logger.info("GDP数据获取成功")
        except Exception as e:
            logger.warning(f"GDP数据获取失败: {e}")

        # CPI
        try:
            cpi = ak.macro_china_cpi_yearly()
            macro["cpi"] = cpi
            logger.info("CPI数据获取成功")
        except Exception as e:
            logger.warning(f"CPI数据获取失败: {e}")

        # PMI
        try:
            pmi = ak.macro_china_pmi_yearly()
            macro["pmi"] = pmi
            logger.info("PMI数据获取成功")
        except Exception as e:
            logger.warning(f"PMI数据获取失败: {e}")

        # M2
        try:
            m2 = ak.macro_china_money_supply()
            macro["m2"] = m2
            logger.info("M2数据获取成功")
        except Exception as e:
            logger.warning(f"M2数据获取失败: {e}")

        return macro

    # ------------------------------------------------------------------
    # 6. 基金持仓数据
    # ------------------------------------------------------------------
    def get_fund_holdings(self, fund_code: str) -> pd.DataFrame:
        """获取基金前十大重仓股"""
        logger.info(f"正在获取基金 {fund_code} 持仓数据...")
        try:
            df = ak.fund_portfolio_hold_em(symbol=fund_code, date="2025")
            if df is not None and not df.empty:
                logger.info(f"基金 {fund_code} 获取 {len(df)} 条持仓记录")
            return df
        except Exception as e:
            logger.warning(f"获取基金 {fund_code} 持仓失败: {e}")
            # 尝试上一年
            try:
                df = ak.fund_portfolio_hold_em(symbol=fund_code, date="2024")
                return df
            except Exception:
                return pd.DataFrame()

    # ------------------------------------------------------------------
    # 7. 基金经理信息
    # ------------------------------------------------------------------
    def get_fund_manager_info(self, fund_code: str) -> pd.DataFrame:
        """获取基金经理信息"""
        try:
            df = ak.fund_individual_basic_info_xq(symbol=fund_code)
            return df
        except Exception as e:
            logger.warning(f"获取基金经理信息失败: {e}")
            return pd.DataFrame()

    # ------------------------------------------------------------------
    # 批量采集流程
    # ------------------------------------------------------------------
    def run_full_pipeline(self) -> dict:
        """执行完整的数据采集流程"""
        result = {}

        # 1. 基金排名（多类型）
        all_funds = []
        for ft in ["股票型", "混合型", "指数型"]:
            df = self.get_fund_ranking(ft)
            if not df.empty:
                df["基金类型"] = ft
                all_funds.append(df)
            time.sleep(1)

        if all_funds:
            result["fund_ranking"] = pd.concat(all_funds, ignore_index=True)
        else:
            result["fund_ranking"] = pd.DataFrame()

        # 2. 宽基指数
        index_map = {
            "沪深300": "000300",
            "中证500": "000905",
            "上证50": "000016",
            "创业板指": "399006",
        }
        result["indices"] = {}
        for name, code in index_map.items():
            df = self.get_index_data(code, period="3")
            result["indices"][name] = df
            time.sleep(0.5)

        # 3. 宏观数据
        result["macro"] = self.get_macro_data()

        # 4. 行业指数
        result["sectors"] = self.get_sector_indices()

        logger.info("=== 数据采集完成 ===")
        return result
