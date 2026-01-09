# app.py
# Streamlit: 活动套餐价格计算器 + 单品推荐售价计算器（含“离线智能定价”+可选LLM建议）
# Run:
#   pip install streamlit pandas numpy
#   streamlit run app.py
#
# Optional (LLM建议):
#   pip install openai
#   export OPENAI_API_KEY="YOUR_KEY"

import os
import math
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="外卖定价计算器", layout="wide")

# -----------------------------
# Optional OpenAI (LLM suggestions)
# -----------------------------
OPENAI_AVAILABLE = False
try:
    from openai import OpenAI  # type: ignore
    OPENAI_AVAILABLE = True
except Exception:
    OPENAI_AVAILABLE = False


def money(x: float) -> str:
    return f"${x:,.2f}"


def round_psych(price: float, mode: str) -> float:
    """Psychological rounding helper."""
    if price <= 0:
        return 0.0
    if mode == "不处理":
        return float(price)
    if mode == "结尾 .99":
        return math.floor(price) + 0.99
    if mode == "结尾 .49":
        return math.floor(price) + 0.49
    if mode == "四舍五入到 0.5":
        return round(price * 2) / 2
    if mode == "四舍五入到 1":
        return round(price)
    return float(price)


def net_revenue_after_fees(sell_price: float, commission_rate: float, payment_rate: float, flat_fee: float) -> float:
    """
    Net revenue that the restaurant keeps from the menu price.
    Assumption: commission & payment are percentage of 'sell_price' (after discount if you input discounted price).
    """
    return sell_price * (1.0 - commission_rate - payment_rate) - flat_fee


def profit_per_order(
    sell_price: float,
    cost_food: float,
    cost_pack: float,
    cost_var_other: float,
    labor_per_order: float,
    overhead_per_order: float,
    commission_rate: float,
    payment_rate: float,
    flat_fee: float,
) -> float:
    kept = net_revenue_after_fees(sell_price, commission_rate, payment_rate, flat_fee)
    total_cost = cost_food + cost_pack + cost_var_other + labor_per_order + overhead_per_order
    return kept - total_cost


def min_price_for_target_profit(
    target_profit: float,
    cost_food: float,
    cost_pack: float,
    cost_var_other: float,
    labor_per_order: float,
    overhead_per_order: float,
    commission_rate: float,
    payment_rate: float,
    flat_fee: float,
) -> float:
    """
    Solve for sell_price such that profit_per_order >= target_profit.
    Profit = sell_price*(1 - r_comm - r_pay) - flat_fee - costs_total
    """
    denom = (1.0 - commission_rate - payment_rate)
    if denom <= 0:
        return float("inf")
    costs_total = cost_food + cost_pack + cost_var_other + labor_per_order + overhead_per_order
    return (target_profit + flat_fee + costs_total) / denom


def demand_model_orders(base_orders: float, current_price: float, price: float, elasticity: float) -> float:
    """
    Simple constant elasticity demand model:
      orders(price) = base_orders * (price/current_price)^(-elasticity)
    """
    if current_price <= 0 or price <= 0 or base_orders <= 0:
        return 0.0
    return base_orders * (price / current_price) ** (-elasticity)


def optimize_price_for_daily_profit(
    current_price: float,
    base_orders: float,
    price_min: float,
    price_max: float,
    step: float,
    elasticity: float,
    costs: dict,
    fees: dict,
    overhead_per_order: float,
) -> pd.DataFrame:
    """
    Grid search prices; compute expected orders & daily profit; return dataframe sorted by daily profit desc.
    """
    prices = np.arange(price_min, price_max + 1e-9, step)
    rows = []
    for p in prices:
        orders = demand_model_orders(base_orders, current_price, p, elasticity)
        prof = profit_per_order(
            sell_price=p,
            overhead_per_order=overhead_per_order,
            **costs,
            **fees,
        )
        daily_profit = orders * prof
        rows.append(
            {
                "Price": float(p),
                "ExpectedOrders/Day": float(orders),
                "Profit/Order": float(prof),
                "DailyProfit": float(daily_profit),
            }
        )
    df = pd.DataFrame(rows)
    df = df.sort_values("DailyProfit", ascending=False).reset_index(drop=True)
    return df


def llm_suggest(prompt: str, model: str = "gpt-5-mini") -> str:
    if not OPENAI_AVAILABLE:
        return "（未安装 openai 包，无法调用 LLM 建议。可选：pip install openai）"
    if not os.getenv("OPENAI_API_KEY"):
        return "（未检测到 OPENAI_API_KEY，无法调用 LLM 建议。）"
    try:
        client = OpenAI()
        resp = client.responses.create(
            model=model,
            input=prompt
        )
        return resp.output_text.strip()
    except Exception as e:
        return f"（LLM 调用失败：{e}）"


# -----------------------------
# UI: Global assumptions
# -----------------------------
st.title("外卖定价计算器：活动套餐 & 单品（利润导向）")

with st.sidebar:
    st.header("全局参数（可按平台/店铺改）")

    col1, col2 = st.columns(2)
    with col1:
        commission_rate = st.number_input("平台抽佣（%）", min_value=0.0, max_value=60.0, value=25.0, step=0.5) / 100.0
        payment_rate = st.number_input("支付处理费（%）", min_value=0.0, max_value=10.0, value=0.0, step=0.1) / 100.0
    with col2:
        flat_fee = st.number_input("每单固定平台费（$）", min_value=0.0, max_value=5.0, value=0.0, step=0.05)
        psych_mode = st.selectbox("心理价尾处理", ["结尾 .99", "结尾 .49", "四舍五入到 0.5", "四舍五入到 1", "不处理"], index=0)

    st.divider()
    st.subheader("固定成本分摊")
    daily_orders = st.number_input("全店日均单量（单/天）", min_value=1, max_value=100000, value=120, step=5)
    avg_aov = st.number_input("当前平均客单价 AOV（$）", min_value=1.0, max_value=500.0, value=26.0, step=0.5)
    daily_overhead = st.number_input("每日固定成本（$/天）", min_value=0.0, max_value=100000.0, value=800.0, step=50.0)
    overhead_per_order = daily_overhead / max(daily_orders, 1)

    st.caption(f"✅ 固定成本分摊：{money(overhead_per_order)} / 单（= {money(daily_overhead)} ÷ {daily_orders}）")

    st.divider()
    st.subheader("可选：LLM 运营建议")
    enable_llm = st.checkbox("开启 LLM 建议（需要 OPENAI_API_KEY）", value=False)
    llm_model = st.selectbox("模型", ["gpt-5-mini", "gpt-5.2", "gpt-4.1-mini"], index=0, disabled=(not enable_llm))
    if enable_llm and not OPENAI_AVAILABLE:
        st.warning("未安装 openai 包。可选：pip install openai")
    if enable_llm and not os.getenv("OPENAI_API_KEY"):
        st.warning("未检测到环境变量 OPENAI_API_KEY（建议只放在服务端环境变量里）")


tabs = st.tabs(["活动套餐价格计算器", "单品推荐售价计算器"])


# -----------------------------
# Tab 1: Bundle / Promotion
# -----------------------------
with tabs[0]:
    st.subheader("活动套餐价格计算器（原价 + 活动价，确保不亏还能赚）")

    left, right = st.columns([1.2, 1.0], gap="large")

    with left:
        st.markdown("#### ① 套餐成本构成（可直接输入总成本，或用明细加总）")

        use_detail = st.checkbox("用明细表加总（否则直接输入总成本）", value=True)
        total_food_cost = 0.0
        if use_detail:
            if "bundle_items" not in st.session_state:
                st.session_state.bundle_items = pd.DataFrame(
                    [{"Item": "主菜", "FoodCost($)": 4.50},
                     {"Item": "配菜/小食", "FoodCost($)": 1.20},
                     {"Item": "饮料", "FoodCost($)": 0.80}]
                )
            df_edit = st.data_editor(
                st.session_state.bundle_items,
                num_rows="dynamic",
                use_container_width=True,
                key="bundle_editor"
            )
            st.session_state.bundle_items = df_edit
            total_food_cost = float(pd.to_numeric(df_edit["FoodCost($)"], errors="coerce").fillna(0).sum())
            st.caption(f"明细食材成本合计：{money(total_food_cost)}")
        else:
            total_food_cost = st.number_input("套餐食材成本（$）", min_value=0.0, max_value=1000.0, value=6.50, step=0.1)

        colA, colB, colC = st.columns(3)
        with colA:
            pack_cost = st.number_input("打包耗材（$）", min_value=0.0, max_value=10.0, value=0.65, step=0.05)
        with colB:
            labor_cost = st.number_input("变动人工（$ / 单）", min_value=0.0, max_value=30.0, value=1.20, step=0.1)
        with colC:
            other_var_cost = st.number_input("其他变动成本（$ / 单）", min_value=0.0, max_value=30.0, value=0.30, step=0.05)

        st.markdown("#### ② 活动方式")
        promo_type = st.selectbox("活动类型", ["无活动（只算建议原价）", "折扣（% off）", "直减（$ off）", "活动价（固定价格）"], index=1)
        current_list_price = st.number_input("当前套餐原价（$）（用于对比&优化）", min_value=0.0, max_value=500.0, value=29.99, step=0.5)

        promo_value = 0.0
        if promo_type == "折扣（% off）":
            promo_value = st.number_input("折扣（例如 20 表示 8 折）", min_value=0.0, max_value=90.0, value=20.0, step=1.0)
        elif promo_type == "直减（$ off）":
            promo_value = st.number_input("直减金额（$）", min_value=0.0, max_value=200.0, value=5.0, step=0.5)
        elif promo_type == "活动价（固定价格）":
            promo_value = st.number_input("活动价（$）", min_value=0.0, max_value=500.0, value=24.99, step=0.5)

        st.markdown("#### ③ 目标利润（每单）")
        target_profit = st.number_input("目标净利润（$ / 单）", min_value=-50.0, max_value=200.0, value=3.00, step=0.5)
        st.caption("这里的“净利润”已把平台抽佣/固定费/固定成本分摊都算进去。")

    with right:
        fees = dict(commission_rate=commission_rate, payment_rate=payment_rate, flat_fee=flat_fee)
        costs = dict(cost_food=total_food_cost, cost_pack=pack_cost, cost_var_other=other_var_cost, labor_per_order=labor_cost)

        st.markdown("#### 结果（建议价）")

        # 1) compute minimum list price to hit target profit at list price
        min_list = min_price_for_target_profit(
            target_profit=target_profit,
            overhead_per_order=overhead_per_order,
            **costs, **fees
        )
        min_list_psych = round_psych(min_list, psych_mode)

        # 2) Determine activity price based on type
        def apply_promo(list_price: float) -> float:
            if promo_type == "无活动（只算建议原价）":
                return list_price
            if promo_type == "折扣（% off）":
                return max(0.0, list_price * (1.0 - promo_value/100.0))
            if promo_type == "直减（$ off）":
                return max(0.0, list_price - promo_value)
            if promo_type == "活动价（固定价格）":
                return max(0.0, promo_value)
            return list_price

        # Compute what list price must be so that discounted price still meets profit target (if promo reduces)
        # We'll brute-force slightly to be safe under non-linear promo mapping.
        search_prices = np.arange(max(0.5, min_list), max(0.5, min_list*2 + 20), 0.05)
        best_list_for_promo = None
        for lp in search_prices:
            ap = apply_promo(lp)
            prof = profit_per_order(
                sell_price=ap,
                overhead_per_order=overhead_per_order,
                **costs, **fees
            )
            if prof >= target_profit:
                best_list_for_promo = lp
                break

        if best_list_for_promo is None:
            best_list_for_promo = float("inf")

        best_list_for_promo_psych = round_psych(best_list_for_promo, psych_mode)
        act_price = apply_promo(best_list_for_promo_psych)
        act_price = round_psych(act_price, psych_mode) if promo_type != "活动价（固定价格）" else act_price

        # Compare current
        current_act_price = apply_promo(current_list_price)
        current_profit = profit_per_order(
            sell_price=current_act_price,
            overhead_per_order=overhead_per_order,
            **costs, **fees
        )

        st.metric("固定成本分摊（$ / 单）", money(overhead_per_order))
        st.metric("建议原价（满足目标利润）", money(best_list_for_promo_psych))
        st.metric("对应活动价", money(act_price))

        new_profit = profit_per_order(
            sell_price=act_price,
            overhead_per_order=overhead_per_order,
            **costs, **fees
        )
        st.metric("活动价下净利润（$ / 单）", money(new_profit), delta=money(new_profit - current_profit))

        st.divider()
        st.markdown("#### 当前价格对比")
        c1, c2 = st.columns(2)
        with c1:
            st.metric("当前原价", money(current_list_price))
            st.metric("当前活动价", money(current_act_price))
        with c2:
            st.metric("当前活动价净利润/单", money(current_profit))
            st.metric("差值（新-旧）", money(new_profit - current_profit))

        st.divider()
        st.markdown("#### 快速诊断")
        if current_profit < 0:
            st.error("当前活动价很可能在亏钱（或接近亏损）。建议提高活动门槛/改成搭配购/限量限时。")
        elif current_profit < target_profit:
            st.warning("当前活动价利润不足以达到你的目标。建议提高原价或缩小折扣力度。")
        else:
            st.success("当前活动价能覆盖成本并达标。下一步建议优化：用更少折扣换更高客单（加购/套餐锚点）。")

        if enable_llm:
            st.divider()
            st.markdown("#### LLM 运营建议（可选）")
            prompt = f"""
你是北美外卖平台运营专家。请基于以下数据给出：1) 活动设计建议（门槛/限时/限量/搭配购） 2) 锚点策略（原价/套餐/加购位） 3) 需要避坑的点。
数据：
- 平台抽佣: {commission_rate*100:.1f}%
- 支付费: {payment_rate*100:.1f}%
- 每单固定费: ${flat_fee:.2f}
- 全店日均单量: {daily_orders}
- 平均客单AOV: ${avg_aov:.2f}
- 固定成本/天: ${daily_overhead:.2f}（分摊 ${overhead_per_order:.2f}/单）
套餐：
- 食材成本: ${total_food_cost:.2f}
- 打包: ${pack_cost:.2f}
- 变动人工: ${labor_cost:.2f}
- 其他变动: ${other_var_cost:.2f}
- 活动类型: {promo_type}，活动参数: {promo_value}
- 当前原价: ${current_list_price:.2f}
- 建议原价: ${best_list_for_promo_psych:.2f}，对应活动价: ${act_price:.2f}
- 目标净利润/单: ${target_profit:.2f}
请输出中文，条理清晰，务实可执行，不要空话。
"""
            st.write(llm_suggest(prompt, model=llm_model))


# -----------------------------
# Tab 2: Single item pricing
# -----------------------------
with tabs[1]:
    st.subheader("单品推荐售价计算器（最低不亏价 + 利润最大化建议价）")

    left, right = st.columns([1.2, 1.0], gap="large")

    with left:
        st.markdown("#### ① 单品成本")
        item_name = st.text_input("单品名称", value="招牌烤鱼饭")
        food_cost = st.number_input("食材成本（$）", min_value=0.0, max_value=200.0, value=4.80, step=0.1)

        colA, colB, colC = st.columns(3)
        with colA:
            pack_cost = st.number_input("打包耗材（$）", min_value=0.0, max_value=10.0, value=0.55, step=0.05, key="single_pack")
        with colB:
            labor_cost = st.number_input("变动人工（$ / 单）", min_value=0.0, max_value=30.0, value=1.00, step=0.1, key="single_labor")
        with colC:
            other_var_cost = st.number_input("其他变动成本（$ / 单）", min_value=0.0, max_value=30.0, value=0.25, step=0.05, key="single_other")

        st.markdown("#### ② 销量假设（用于利润最大化）")
        current_price = st.number_input("当前售价（$）（用于估算最优价）", min_value=0.0, max_value=500.0, value=18.99, step=0.5)
        share_of_orders = st.slider("该单品占全店订单比例（估算）", min_value=0.0, max_value=1.0, value=0.18, step=0.01)
        base_orders = daily_orders * share_of_orders
        st.caption(f"估算该单品当前日销量：{base_orders:.1f} 单/天（{daily_orders}×{share_of_orders:.0%}）")

        elasticity = st.slider("价格弹性（越大=越敏感）", min_value=0.1, max_value=3.0, value=1.2, step=0.1)
        st.caption("经验：价格敏感型品类可到 1.5–2.5；强刚需/差异化强的品类可能 0.6–1.2。")

        st.markdown("#### ③ 目标利润")
        target_profit = st.number_input("目标净利润（$ / 单）", min_value=-50.0, max_value=200.0, value=2.50, step=0.5, key="single_target_profit")
        st.caption("净利润已包含平台费率 + 固定成本分摊。")

        st.markdown("#### ④ 搜索范围（找利润最大化价）")
        price_min = st.number_input("搜索最低价（$）", min_value=0.5, max_value=500.0, value=max(1.0, current_price * 0.7), step=0.5)
        price_max = st.number_input("搜索最高价（$）", min_value=0.5, max_value=500.0, value=current_price * 1.4, step=0.5)
        step = st.selectbox("步长", [0.1, 0.25, 0.5], index=2)

    with right:
        fees = dict(commission_rate=commission_rate, payment_rate=payment_rate, flat_fee=flat_fee)
        costs = dict(cost_food=food_cost, cost_pack=pack_cost, cost_var_other=other_var_cost, labor_per_order=labor_cost)

        st.markdown("#### 结果（不亏价 & 最优价）")

        min_price = min_price_for_target_profit(
            target_profit=target_profit,
            overhead_per_order=overhead_per_order,
            **costs, **fees
        )
        min_price_psych = round_psych(min_price, psych_mode)

        # Optimization
        df = optimize_price_for_daily_profit(
            current_price=current_price,
            base_orders=base_orders,
            price_min=float(price_min),
            price_max=float(price_max),
            step=float(step),
            elasticity=float(elasticity),
            costs=costs,
            fees=fees,
            overhead_per_order=float(overhead_per_order),
        )

        best = df.iloc[0].to_dict() if len(df) else {"Price": current_price, "ExpectedOrders/Day": base_orders, "Profit/Order": 0.0, "DailyProfit": 0.0}
        best_price = round_psych(float(best["Price"]), psych_mode)

        # Recompute with psych-rounded best price
        best_orders = demand_model_orders(base_orders, current_price, best_price, elasticity)
        best_profit_order = profit_per_order(
            sell_price=best_price,
            overhead_per_order=overhead_per_order,
            **costs, **fees
        )
        best_daily_profit = best_orders * best_profit_order

        current_profit_order = profit_per_order(
            sell_price=current_price,
            overhead_per_order=overhead_per_order,
            **costs, **fees
        )
        current_daily_profit = base_orders * current_profit_order

        st.metric("最低不亏价（达标净利润）", money(min_price_psych))
        st.metric("利润最大化建议价（模型）", money(best_price))
        st.metric("建议价：净利润/单", money(best_profit_order), delta=money(best_profit_order - current_profit_order))
        st.metric("建议价：预计日利润", money(best_daily_profit), delta=money(best_daily_profit - current_daily_profit))

        st.divider()
        st.markdown("#### Top 10 价格候选（按预计日利润排序）")
        show_df = df.head(10).copy()
        # format
        show_df["Price"] = show_df["Price"].map(lambda x: round_psych(x, psych_mode))
        show_df["Profit/Order"] = show_df["Profit/Order"].map(lambda x: round(x, 2))
        show_df["DailyProfit"] = show_df["DailyProfit"].map(lambda x: round(x, 2))
        show_df["ExpectedOrders/Day"] = show_df["ExpectedOrders/Day"].map(lambda x: round(x, 1))
        st.dataframe(show_df, use_container_width=True)

        st.divider()
        st.markdown("#### 快速策略提示（务实版）")
        if min_price_psych > current_price:
            st.warning("你现在的价位很可能“赚单量不赚钱”。优先动作：提高售价/改规格/减少折扣、把引流放到配菜或饮料上。")
        else:
            st.success("你当前售价至少能覆盖成本并达标。下一步更值得做：优化图文与加购，让AOV上升，而不是继续卷券。")

        # Optional LLM advice
        if enable_llm:
            st.divider()
            st.markdown("#### LLM 运营建议（可选）")
            prompt = f"""
你是北美外卖平台运营专家。请基于以下数据，给该单品提供：
1) 最佳定价策略（锚点、规格拆分、加购位）
2) 适合的活动（例如满减门槛、限时、第二件优惠）并说明原因
3) 如果要拉高AOV，最应该搭配什么（配菜/饮料/小食）和如何摆在菜单前3屏

数据：
- 平台抽佣: {commission_rate*100:.1f}%
- 支付费: {payment_rate*100:.1f}%
- 每单固定费: ${flat_fee:.2f}
- 全店日均单量: {daily_orders}
- 平均客单AOV: ${avg_aov:.2f}
- 固定成本/天: ${daily_overhead:.2f}（分摊 ${overhead_per_order:.2f}/单）

单品：{item_name}
- 食材成本: ${food_cost:.2f}
- 打包: ${pack_cost:.2f}
- 变动人工: ${labor_cost:.2f}
- 其他变动: ${other_var_cost:.2f}
- 当前售价: ${current_price:.2f}
- 最低不亏价: ${min_price_psych:.2f}
- 利润最大化建议价（模型）: ${best_price:.2f}
- 目标净利润/单: ${target_profit:.2f}

请输出中文，建议要具体可执行，不要空话。
"""
            st.write(llm_suggest(prompt, model=llm_model))


st.caption("备注：本工具默认把‘平台抽佣/支付费率’按“你输入的价格”计费；不同平台的计费口径可能有差异（比如对折后价计费）。你可以在活动页用“活动价（固定价格）”来模拟折后价计费。")
