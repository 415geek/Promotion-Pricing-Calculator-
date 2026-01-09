# app.py
# Streamlit: 活动套餐价格计算器 + 单品推荐售价计算器（加入“硬成本/月度成本”摊分）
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

st.set_page_config(page_title="外卖定价计算器（含硬成本）", layout="wide")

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
    return sell_price * (1.0 - commission_rate - payment_rate) - flat_fee


def profit_per_order(
    sell_price: float,
    cost_food: float,
    cost_pack: float,
    cost_var_other: float,
    labor_var_per_order: float,
    overhead_per_order: float,
    commission_rate: float,
    payment_rate: float,
    flat_fee: float,
) -> float:
    kept = net_revenue_after_fees(sell_price, commission_rate, payment_rate, flat_fee)
    total_cost = cost_food + cost_pack + cost_var_other + labor_var_per_order + overhead_per_order
    return kept - total_cost


def min_price_for_target_profit(
    target_profit: float,
    cost_food: float,
    cost_pack: float,
    cost_var_other: float,
    labor_var_per_order: float,
    overhead_per_order: float,
    commission_rate: float,
    payment_rate: float,
    flat_fee: float,
) -> float:
    denom = (1.0 - commission_rate - payment_rate)
    if denom <= 0:
        return float("inf")
    costs_total = cost_food + cost_pack + cost_var_other + labor_var_per_order + overhead_per_order
    return (target_profit + flat_fee + costs_total) / denom


def demand_model_orders(base_orders: float, current_price: float, price: float, elasticity: float) -> float:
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
    df = pd.DataFrame(rows).sort_values("DailyProfit", ascending=False).reset_index(drop=True)
    return df


def llm_suggest(prompt: str, model: str = "gpt-5-mini") -> str:
    if not OPENAI_AVAILABLE:
        return "（未安装 openai 包，无法调用 LLM 建议。可选：pip install openai）"
    if not os.getenv("OPENAI_API_KEY"):
        return "（未检测到 OPENAI_API_KEY，无法调用 LLM 建议。）"
    try:
        client = OpenAI()
        resp = client.responses.create(model=model, input=prompt)
        return resp.output_text.strip()
    except Exception as e:
        return f"（LLM 调用失败：{e}）"


# -----------------------------
# Sidebar: Global settings
# -----------------------------
st.title("外卖定价计算器（加入硬成本/月度成本摊分）")

with st.sidebar:
    st.header("平台与价格设置")

    col1, col2 = st.columns(2)
    with col1:
        commission_rate = st.number_input("平台抽佣（%）", 0.0, 60.0, 25.0, 0.5) / 100.0
        payment_rate = st.number_input("支付处理费（%）", 0.0, 10.0, 0.0, 0.1) / 100.0
    with col2:
        flat_fee = st.number_input("每单固定平台费（$）", 0.0, 5.0, 0.0, 0.05)
        psych_mode = st.selectbox("心理价尾处理", ["结尾 .99", "结尾 .49", "四舍五入到 0.5", "四舍五入到 1", "不处理"], index=0)

    st.divider()
    st.header("经营规模（用于摊分硬成本）")
    daily_orders = st.number_input("全店日均单量（单/天）", 1, 100000, 120, 5)
    avg_aov = st.number_input("当前平均客单价 AOV（$）", 1.0, 500.0, 26.0, 0.5)
    days_in_month = st.number_input("按每月营业天数计算", 1, 31, 30, 1)
    monthly_orders_est = daily_orders * days_in_month
    st.caption(f"估算月单量：{monthly_orders_est:,} 单/月（{daily_orders}×{days_in_month}）")

    st.divider()
    st.header("硬成本（每月固定成本）")
    rent = st.number_input("租金 Rent（$/月）", 0.0, 500000.0, 15000.0, 500.0)
    utilities = st.number_input("水电燃气垃圾 Utilities（$/月）", 0.0, 100000.0, 2500.0, 100.0)
    fixed_payroll = st.number_input("固定工资/底薪 Payroll Fixed（$/月）", 0.0, 1000000.0, 30000.0, 500.0)
    insurance = st.number_input("保险/执照 Insurance & Licenses（$/月）", 0.0, 200000.0, 1200.0, 50.0)
    software = st.number_input("软件/POS/订阅 Software（$/月）", 0.0, 20000.0, 500.0, 25.0)
    marketing_fixed = st.number_input("固定营销预算 Marketing（$/月）", 0.0, 200000.0, 1000.0, 50.0)
    other_fixed = st.number_input("其他固定成本 Other Fixed（$/月）", 0.0, 500000.0, 0.0, 100.0)

    monthly_fixed_total = rent + utilities + fixed_payroll + insurance + software + marketing_fixed + other_fixed

    # Overhead per order (hard costs allocation)
    overhead_per_order = monthly_fixed_total / max(monthly_orders_est, 1)
    st.caption(f"✅ 硬成本合计：{money(monthly_fixed_total)} / 月")
    st.caption(f"✅ 硬成本分摊：{money(overhead_per_order)} / 单")

    st.divider()
    st.header("食材总进货（可选：用于校验/粗算）")
    use_monthly_food = st.checkbox("用“每月食材进货总额”估算平均食材成本/单（可替代单品食材成本）", value=False)
    monthly_food_purchase = st.number_input("每月食材进货总额（$/月）", 0.0, 2000000.0, 60000.0, 1000.0)
    avg_food_cost_per_order = monthly_food_purchase / max(monthly_orders_est, 1)
    st.caption(f"估算平均食材成本：{money(avg_food_cost_per_order)} / 单（=月进货÷月单量）")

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
    st.subheader("活动套餐价格计算器（含硬成本摊分）")

    left, right = st.columns([1.25, 1.0], gap="large")

    with left:
        st.markdown("#### ① 套餐成本构成")
        use_detail = st.checkbox("用明细表加总（否则直接输入总食材成本）", value=True)

        total_food_cost = 0.0
        if use_detail:
            if "bundle_items" not in st.session_state:
                st.session_state.bundle_items = pd.DataFrame(
                    [{"Item": "主菜", "FoodCost($)": 6.00},
                     {"Item": "配菜/小食", "FoodCost($)": 1.50},
                     {"Item": "饮料", "FoodCost($)": 0.80}]
                )
            df_edit = st.data_editor(st.session_state.bundle_items, num_rows="dynamic", use_container_width=True, key="bundle_editor")
            st.session_state.bundle_items = df_edit
            total_food_cost = float(pd.to_numeric(df_edit["FoodCost($)"], errors="coerce").fillna(0).sum())
        else:
            total_food_cost = st.number_input("套餐食材成本（$）", 0.0, 2000.0, 8.30, 0.1)

        # If user chooses monthly food avg, allow quick override
        if use_monthly_food:
            st.info(f"你开启了“按月进货估算”。当前平均食材成本约 {money(avg_food_cost_per_order)}/单。"
                    f"如果这个套餐通常包含多道菜，建议你仍用明细输入更准。")

        colA, colB, colC = st.columns(3)
        with colA:
            pack_cost = st.number_input("打包耗材（$）", 0.0, 20.0, 0.80, 0.05, key="bundle_pack")
        with colB:
            labor_var = st.number_input("变动人工（$ / 单）", 0.0, 50.0, 1.50, 0.1, key="bundle_labor")
        with colC:
            other_var_cost = st.number_input("其他变动成本（$ / 单）", 0.0, 50.0, 0.30, 0.05, key="bundle_other")

        st.markdown("#### ② 活动方式")
        promo_type = st.selectbox("活动类型", ["无活动（只算建议原价）", "折扣（% off）", "直减（$ off）", "活动价（固定价格）"], index=1)
        current_list_price = st.number_input("当前套餐原价（$）", 0.0, 500.0, 34.99, 0.5)

        promo_value = 0.0
        if promo_type == "折扣（% off）":
            promo_value = st.number_input("折扣（例如 20 表示 8 折）", 0.0, 90.0, 20.0, 1.0, key="bundle_disc")
        elif promo_type == "直减（$ off）":
            promo_value = st.number_input("直减金额（$）", 0.0, 200.0, 5.0, 0.5, key="bundle_off")
        elif promo_type == "活动价（固定价格）":
            promo_value = st.number_input("活动价（$）", 0.0, 500.0, 29.99, 0.5, key="bundle_act")

        st.markdown("#### ③ 目标（每单净利润）")
        target_profit = st.number_input("目标净利润（$ / 单）", -50.0, 200.0, 4.00, 0.5, key="bundle_target")
        st.caption("净利润已把：平台费率 + 固定平台费 + 硬成本分摊 都算进去。")

    with right:
        fees = dict(commission_rate=commission_rate, payment_rate=payment_rate, flat_fee=flat_fee)
        costs = dict(cost_food=total_food_cost, cost_pack=pack_cost, cost_var_other=other_var_cost, labor_var_per_order=labor_var)

        def apply_promo(list_price: float) -> float:
            if promo_type == "无活动（只算建议原价）":
                return list_price
            if promo_type == "折扣（% off）":
                return max(0.0, list_price * (1.0 - promo_value / 100.0))
            if promo_type == "直减（$ off）":
                return max(0.0, list_price - promo_value)
            if promo_type == "活动价（固定价格）":
                return max(0.0, promo_value)
            return list_price

        # Find smallest list price so that activity price meets target profit
        # Start search from "at least break-even" guess
        rough_min = min_price_for_target_profit(
            target_profit=target_profit,
            overhead_per_order=overhead_per_order,
            **costs, **fees
        )
        search_start = max(0.5, rough_min * 0.8)
        search_end = max(10.0, rough_min * 2.0 + 30)

        best_list_for_promo = None
        for lp in np.arange(search_start, search_end + 1e-9, 0.05):
            lp2 = round_psych(lp, psych_mode)
            ap = apply_promo(lp2)
            prof = profit_per_order(
                sell_price=ap,
                overhead_per_order=overhead_per_order,
                **costs, **fees
            )
            if prof >= target_profit:
                best_list_for_promo = lp2
                break

        if best_list_for_promo is None:
            best_list_for_promo = float("inf")

        act_price = apply_promo(best_list_for_promo)
        if promo_type != "活动价（固定价格）":
            act_price = round_psych(act_price, psych_mode)

        current_act_price = apply_promo(current_list_price)

        current_profit = profit_per_order(
            sell_price=current_act_price,
            overhead_per_order=overhead_per_order,
            **costs, **fees
        )
        new_profit = profit_per_order(
            sell_price=act_price,
            overhead_per_order=overhead_per_order,
            **costs, **fees
        )

        st.markdown("#### 结果（建议价）")
        st.metric("硬成本分摊（$ / 单）", money(overhead_per_order))
        st.metric("建议原价（满足目标利润）", money(best_list_for_promo))
        st.metric("对应活动价", money(act_price))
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
            st.error("当前活动价可能在亏钱（硬成本摊分后更明显）。建议：提高门槛/改搭配购/限时限量/用高毛利加购补贴。")
        elif current_profit < target_profit:
            st.warning("当前活动价利润不足以达到你的目标。建议：提高原价或缩小折扣力度。")
        else:
            st.success("当前活动价能覆盖硬成本并达标。下一步建议：用更少折扣换更高客单（加购/套餐锚点）。")

        # Optional sanity check using monthly food purchases
        if use_monthly_food:
            st.divider()
            st.markdown("#### 食材成本校验（按月进货）")
            st.write(f"全店平均食材成本约：**{money(avg_food_cost_per_order)}/单**。")
            if total_food_cost < avg_food_cost_per_order * 0.6:
                st.info("你输入的“套餐食材成本”明显低于全店均值（可能是正常的，或你漏算了配菜/油盐/损耗）。")
            elif total_food_cost > avg_food_cost_per_order * 2.0:
                st.info("你输入的“套餐食材成本”明显高于全店均值（可能是高价菜/多件组合，也可能重复计算）。")

        if enable_llm:
            st.divider()
            st.markdown("#### LLM 运营建议（可选）")
            prompt = f"""
你是北美外卖平台的餐饮增长与盈利模型专家。请基于以下数据，给出：
1) 这个套餐最合理的“活动结构”（门槛/限时/限量/搭配购/加购补贴）
2) 如何在不降利润的情况下提升转化与AOV（菜单前3屏、锚点、加购位）
3) 需要避免的坑（例如活动导致亏损、产能不足导致差评等）

平台与经营数据：
- 抽佣: {commission_rate*100:.1f}%
- 支付费: {payment_rate*100:.1f}%
- 每单固定费: ${flat_fee:.2f}
- 日单量: {daily_orders}，每月天数: {days_in_month}，月单量估算: {monthly_orders_est}
- AOV: ${avg_aov:.2f}
- 月硬成本合计: ${monthly_fixed_total:.2f}（分摊 ${overhead_per_order:.2f}/单）
- 月食材进货: ${monthly_food_purchase:.2f}（均摊 ${avg_food_cost_per_order:.2f}/单）

套餐成本：
- 套餐食材成本: ${total_food_cost:.2f}
- 打包: ${pack_cost:.2f}
- 变动人工: ${labor_var:.2f}
- 其他变动: ${other_var_cost:.2f}

价格与活动：
- 活动类型: {promo_type}，参数: {promo_value}
- 当前原价: ${current_list_price:.2f}
- 建议原价: ${best_list_for_promo:.2f}，对应活动价: ${act_price:.2f}
- 目标净利润/单: ${target_profit:.2f}

请用中文输出，给出可执行的动作清单，不要空话。
"""
            st.write(llm_suggest(prompt, model=llm_model))


# -----------------------------
# Tab 2: Single item pricing
# -----------------------------
with tabs[1]:
    st.subheader("单品推荐售价计算器（含硬成本摊分 + 利润最大化）")

    left, right = st.columns([1.25, 1.0], gap="large")

    with left:
        st.markdown("#### ① 单品成本（两种方式选一种）")
        item_name = st.text_input("单品名称", value="招牌清江鱼（小份）")

        cost_mode = st.radio("食材成本输入方式", ["我知道单品食材成本（最准）", "我不知道，按全店月进货均摊估算"], index=0)

        if cost_mode == "我知道单品食材成本（最准）":
            food_cost = st.number_input("单品食材成本（$）", 0.0, 300.0, 6.50, 0.1)
        else:
            # Use monthly avg, allow multiplier for premium items
            multiplier = st.slider("该单品相对“平均单”食材成本倍率", 0.3, 4.0, 1.2, 0.1)
            food_cost = avg_food_cost_per_order * multiplier
            st.info(f"按月进货均摊估算：平均 {money(avg_food_cost_per_order)}/单 × {multiplier} = **{money(food_cost)}**")

        colA, colB, colC = st.columns(3)
        with colA:
            pack_cost = st.number_input("打包耗材（$）", 0.0, 20.0, 0.55, 0.05, key="single_pack")
        with colB:
            labor_var = st.number_input("变动人工（$ / 单）", 0.0, 50.0, 1.10, 0.1, key="single_labor")
        with colC:
            other_var_cost = st.number_input("其他变动成本（$ / 单）", 0.0, 50.0, 0.25, 0.05, key="single_other")

        st.markdown("#### ② 销量假设（用于利润最大化）")
        current_price = st.number_input("当前售价（$）", 0.0, 500.0, 18.99, 0.5)
        share_of_orders = st.slider("该单品占全店订单比例（估算）", 0.0, 1.0, 0.18, 0.01)
        base_orders = daily_orders * share_of_orders
        st.caption(f"估算该单品当前日销量：{base_orders:.1f} 单/天（{daily_orders}×{share_of_orders:.0%}）")

        elasticity = st.slider("价格弹性（越大=越敏感）", 0.1, 3.0, 1.2, 0.1)
        st.caption("经验：价格敏感型品类可到 1.5–2.5；差异化强的品类常在 0.6–1.2。")

        st.markdown("#### ③ 目标（每单净利润）")
        target_profit = st.number_input("目标净利润（$ / 单）", -50.0, 200.0, 2.50, 0.5, key="single_target_profit")

        st.markdown("#### ④ 搜索范围（找利润最大化价）")
        price_min = st.number_input("搜索最低价（$）", 0.5, 500.0, max(1.0, current_price * 0.7), 0.5)
        price_max = st.number_input("搜索最高价（$）", 0.5, 500.0, current_price * 1.4, 0.5)
        step = st.selectbox("步长", [0.1, 0.25, 0.5], index=2)

    with right:
        fees = dict(commission_rate=commission_rate, payment_rate=payment_rate, flat_fee=flat_fee)
        costs = dict(cost_food=food_cost, cost_pack=pack_cost, cost_var_other=other_var_cost, labor_var_per_order=labor_var)

        st.markdown("#### 结果（最低不亏价 & 利润最大化建议价）")
        st.metric("硬成本分摊（$ / 单）", money(overhead_per_order))

        min_price = min_price_for_target_profit(
            target_profit=target_profit,
            overhead_per_order=overhead_per_order,
            **costs, **fees
        )
        min_price_psych = round_psych(min_price, psych_mode)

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
        show_df["Price"] = show_df["Price"].map(lambda x: round_psych(x, psych_mode))
        show_df["ExpectedOrders/Day"] = show_df["ExpectedOrders/Day"].map(lambda x: round(x, 1))
        show_df["Profit/Order"] = show_df["Profit/Order"].map(lambda x: round(x, 2))
        show_df["DailyProfit"] = show_df["DailyProfit"].map(lambda x: round(x, 2))
        st.dataframe(show_df, use_container_width=True)

        st.divider()
        st.markdown("#### 管理层视角：这道菜对“覆盖固定成本”的贡献")
        contribution = (net_revenue_after_fees(best_price, commission_rate, payment_rate, flat_fee)
                        - (food_cost + pack_cost + other_var_cost + labor_var))
        st.write(f"- 建议价下的 **贡献毛利/单（不含硬成本）**：{money(contribution)}")
        st.write(f"- 硬成本分摊/单：{money(overhead_per_order)}")
        st.write(f"- 所以 **净利润/单** ≈ {money(contribution - overhead_per_order)}（会和上面净利润一致）")

        if enable_llm:
            st.divider()
            st.markdown("#### LLM 运营建议（可选）")
            prompt = f"""
你是北美外卖平台的餐饮盈利模型专家。请对该单品给出：
1) 定价策略（锚点、规格拆分、加购位）
2) 活动建议（满减门槛/限时/第二件/搭配购）并说明如何保证不亏
3) 如何提高该单品的复购与好评（包装、备注、SOP、口味选项）

数据：
- 抽佣: {commission_rate*100:.1f}%
- 支付费: {payment_rate*100:.1f}%
- 每单固定费: ${flat_fee:.2f}
- 日单量: {daily_orders}，每月天数: {days_in_month}，月单量估算: {monthly_orders_est}
- AOV: ${avg_aov:.2f}
- 月硬成本合计: ${monthly_fixed_total:.2f}（分摊 ${overhead_per_order:.2f}/单）
- 月食材进货: ${monthly_food_purchase:.2f}（均摊 ${avg_food_cost_per_order:.2f}/单）

单品：{item_name}
- 食材成本: ${food_cost:.2f}
- 打包: ${pack_cost:.2f}
- 变动人工: ${labor_var:.2f}
- 其他变动: ${other_var_cost:.2f}
- 当前售价: ${current_price:.2f}
- 最低不亏价: ${min_price_psych:.2f}
- 利润最大化建议价: ${best_price:.2f}
- 目标净利润/单: ${target_profit:.2f}

请输出中文，建议必须可执行、具体，不要空话。
"""
            st.write(llm_suggest(prompt, model=llm_model))


st.caption(
    "备注：本工具默认平台费率按你输入的“菜品价格”计费；不同平台可能对折后价/小计口径有差异。"
    "另外税费/配送费通常不进入餐厅收入，别把它当成你的售价收入。"
)
