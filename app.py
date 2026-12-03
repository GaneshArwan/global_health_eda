"""Interactive Streamlit dashboard for Global Health Econometric EDA."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import zscore

from src.data_generator import generate_global_health_data
from src.generate_eda_report import SHORT_LABELS, compute_econometric_summary, generate_eda_report
from src.guardrails import resolve_safe_path, validate_health_dataframe

st.set_page_config(page_title="Global Health EDA", layout="wide", page_icon="🌍")

REGION_COLORS = alt.Scale(
    domain=["Africa", "Americas", "Asia", "Europe", "Oceania"],
    range=["#D97706", "#2563EB", "#0F766E", "#4F46E5", "#64748B"],
)


@st.cache_data
def load_data() -> tuple[pd.DataFrame, int]:
    """Load and validate the global health CSV dataset, generating it if absent."""
    csv_path = resolve_safe_path("data/global_health_data.csv")
    if not csv_path.exists():
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        generate_global_health_data().to_csv(csv_path, index=False)
    raw_df = pd.read_csv(csv_path)
    return validate_health_dataframe(raw_df, min_rows=3), len(raw_df)


def main() -> None:
    """Render the Global Health EDA Streamlit application."""
    st.title("Global Health Econometric Dashboard")
    st.caption("Cross-sectional OLS, HC3 robust inference, and residual diagnostics on synthetic country indicators.")

    try:
        df, raw_count = load_data()
    except (FileNotFoundError, ValueError, OSError):
        st.warning(
            "Unable to load a valid dataset. "
            "Run `python src/data_generator.py` to regenerate `data/global_health_data.csv`."
        )
        st.stop()

    # Sidebar: Filters & Diagnostic Parameters
    st.sidebar.header("Cohort Filters")
    regions = sorted(df["Region"].dropna().unique().tolist())
    selected_regions = st.sidebar.multiselect("Regions", options=regions, default=regions)

    min_gdp = int(np.floor(df["GDP_Per_Capita"].min()))
    max_gdp = int(np.ceil(df["GDP_Per_Capita"].max()))
    if min_gdp < max_gdp:
        gdp_range = st.sidebar.slider(
            "GDP per Capita (USD)",
            min_value=min_gdp,
            max_value=max_gdp,
            value=(min_gdp, max_gdp),
            format="$%d",
        )
    else:
        gdp_range = (min_gdp, max_gdp)

    z_threshold = st.sidebar.slider(
        "Outlier |Z| Threshold",
        min_value=1.5,
        max_value=3.0,
        value=2.0,
        step=0.25,
    )

    filtered_df = df[
        df["Region"].isin(selected_regions)
        & df["GDP_Per_Capita"].between(gdp_range[0], gdp_range[1])
    ].copy()

    st.sidebar.divider()
    st.sidebar.caption(
        f"Active sample: **{len(filtered_df)}** of {len(df)} complete records ({raw_count} raw generated)."
    )

    if len(filtered_df) < 3 or filtered_df["GDP_Per_Capita"].nunique() < 2 or filtered_df["Education_Index"].nunique() < 2:
        st.warning("Select filters yielding at least 3 records with distinct GDP and Education values.")
        st.stop()

    stats = compute_econometric_summary(filtered_df, initial_rows=len(filtered_df))
    m1 = stats["model1"]
    m2 = stats["model2"]
    m3 = stats["model3"]

    # Executive KPI Header
    with st.container(border=True):
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Countries (N)", len(filtered_df), help="Complete cases matching active filters.")
        k2.metric("Median GDP / Capita", f"${filtered_df['GDP_Per_Capita'].median():,.0f}")
        k3.metric("Mean Life Expectancy", f"{filtered_df['Life_Expectancy'].mean():.1f} yr")
        k4.metric("Preston Curve R²", f"{m1['r2']:.3f}", help="OLS fit of Life Expectancy on ln(GDP/capita).")

    tab_overview, tab_preston, tab_edu, tab_multi, tab_corr = st.tabs(
        [
            "Overview & Data",
            "Preston Curve",
            "Education & Mortality",
            "Multivariate OLS & Diagnostics",
            "Correlations & IEEE Report",
        ]
    )

    with tab_overview:
        st.subheader("Regional Stratification")
        reg_df = pd.DataFrame(stats["regional"]).rename(
            columns={
                "region": "Region",
                "n": "N",
                "median_gdp": "Median GDP ($)",
                "mean_life": "Mean Life Exp (yr)",
                "mean_mort": "Mean Child Mort (/1k)",
                "mean_san": "Mean Sanitation (%)",
            }
        )
        st.dataframe(
            reg_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Median GDP ($)": st.column_config.NumberColumn(format="$%,.0f"),
                "Mean Life Exp (yr)": st.column_config.NumberColumn(format="%.1f"),
                "Mean Child Mort (/1k)": st.column_config.NumberColumn(format="%.1f"),
                "Mean Sanitation (%)": st.column_config.NumberColumn(format="%.1f%%"),
            },
        )

        box_chart = (
            alt.Chart(filtered_df)
            .mark_boxplot(extent="min-max", size=34)
            .encode(
                x=alt.X("Region:N", sort="-y", title="Region"),
                y=alt.Y("Life_Expectancy:Q", scale=alt.Scale(zero=False), title="Life Expectancy (Years)"),
                color=alt.Color("Region:N", scale=REGION_COLORS, legend=None),
            )
            .properties(height=300, title="Life Expectancy Distribution by Region")
        )
        st.altair_chart(box_chart, use_container_width=True)

        st.subheader("Filtered Records")
        st.dataframe(filtered_df, use_container_width=True, hide_index=True, height=280)
        st.download_button(
            label="Download Filtered CSV",
            data=filtered_df.to_csv(index=False).encode("utf-8"),
            file_name="global_health_filtered.csv",
            mime="text/csv",
        )

    with tab_preston:
        preston_df = filtered_df.copy()
        preston_df["Residual_Z"] = m1["z_scores"]
        preston_df["Is_Outlier"] = np.abs(preston_df["Residual_Z"]) > z_threshold
        n_out = int(preston_df["Is_Outlier"].sum())

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("R²", f"{m1['r2']:.3f}")
        c2.metric(
            "Log Slope (Doubling)",
            f"{m1['slope']:.2f} (+{m1['slope'] * np.log(2):.2f} yr)",
            help="Doubling GDP/capita associates with slope * ln(2) additional years.",
        )
        c3.metric("RMSE", f"{m1['rmse']:.2f} yr")
        c4.metric(
            f"Outliers (|Z| > {z_threshold:.2f})",
            n_out,
            help=f"Breusch-Pagan LM={m1['bp_lm']:.2f} (p={m1['bp_p']:.3f}).",
        )

        x_grid = np.geomspace(preston_df["GDP_Per_Capita"].min(), preston_df["GDP_Per_Capita"].max(), 80)
        line_df = pd.DataFrame(
            {"GDP_Per_Capita": x_grid, "Fitted_Life_Expectancy": m1["intercept"] + m1["slope"] * np.log(x_grid)}
        )

        points = (
            alt.Chart(preston_df)
            .mark_circle(size=70, opacity=0.82)
            .encode(
                x=alt.X("GDP_Per_Capita:Q", scale=alt.Scale(type="log"), title="GDP Per Capita (USD, Log Scale)"),
                y=alt.Y("Life_Expectancy:Q", scale=alt.Scale(zero=False), title="Life Expectancy (Years)"),
                color=alt.Color("Region:N", scale=REGION_COLORS),
                tooltip=[
                    alt.Tooltip("Country:N"),
                    alt.Tooltip("Region:N"),
                    alt.Tooltip("GDP_Per_Capita:Q", format="$,.0f", title="GDP/Capita"),
                    alt.Tooltip("Life_Expectancy:Q", format=".1f", title="Life Exp"),
                    alt.Tooltip("Residual_Z:Q", format="+.2f", title="Residual Z"),
                ],
            )
        )
        trend = (
            alt.Chart(line_df)
            .mark_line(color="#0F172A", strokeDash=[6, 4], strokeWidth=2)
            .encode(x="GDP_Per_Capita:Q", y="Fitted_Life_Expectancy:Q")
        )
        layers = [points, trend]
        if n_out > 0:
            outliers_ring = (
                alt.Chart(preston_df[preston_df["Is_Outlier"]])
                .mark_circle(size=140, filled=False, stroke="#DC2626", strokeWidth=2)
                .encode(x="GDP_Per_Capita:Q", y="Life_Expectancy:Q")
            )
            layers.append(outliers_ring)

        st.altair_chart(
            alt.layer(*layers).properties(height=420, title=f"Preston Curve (p={m1['p']:.2e})").interactive(),
            use_container_width=True,
        )

        if n_out > 0:
            with st.expander(f"Flagged Outliers (|Z| > {z_threshold:.2f})"):
                out_view = preston_df.loc[
                    preston_df["Is_Outlier"], ["Country", "Region", "GDP_Per_Capita", "Life_Expectancy", "Residual_Z"]
                ].sort_values("Residual_Z", key=lambda s: s.abs(), ascending=False)
                st.dataframe(out_view, use_container_width=True, hide_index=True)

    with tab_edu:
        unc = m2["uncensored"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("R²", f"{m2['r2']:.3f}")
        c2.metric("Slope (+0.10 Edu)", f"{m2['slope'] * 0.1:.2f} / 1k")
        c3.metric("RMSE", f"{m2['rmse']:.2f} / 1k")
        c4.metric(
            "Uncensored Slope (Mort > 2)",
            f"{unc['slope']:.1f}" if unc else "N/A",
            help=f"N={unc['n']}, R²={unc['r2']:.3f} excluding floor-clipped records." if unc else "Too few uncensored rows.",
        )

        edu_x = np.linspace(filtered_df["Education_Index"].min(), filtered_df["Education_Index"].max(), 50)
        edu_line = pd.DataFrame(
            {"Education_Index": edu_x, "Fitted_Mortality": m2["intercept"] + m2["slope"] * edu_x}
        )
        edu_pts = (
            alt.Chart(filtered_df)
            .mark_circle(size=65, opacity=0.75)
            .encode(
                x=alt.X("Education_Index:Q", scale=alt.Scale(zero=False), title="Education Index (0 to 1)"),
                y=alt.Y("Child_Mortality_Per_1000:Q", title="Child Mortality (per 1,000 live births)"),
                color=alt.Color("Region:N", scale=REGION_COLORS),
                tooltip=[
                    alt.Tooltip("Country:N"),
                    alt.Tooltip("Region:N"),
                    alt.Tooltip("Education_Index:Q", format=".3f"),
                    alt.Tooltip("Child_Mortality_Per_1000:Q", format=".1f", title="Child Mort/1k"),
                ],
            )
        )
        edu_trend = (
            alt.Chart(edu_line)
            .mark_line(color="#D97706", strokeWidth=2.5)
            .encode(x="Education_Index:Q", y="Fitted_Mortality:Q")
        )
        st.altair_chart(
            alt.layer(edu_pts, edu_trend).properties(height=420, title=f"Education vs. Child Mortality (p={m2['p']:.2e})").interactive(),
            use_container_width=True,
        )
        st.caption(
            f"Shapiro-Wilk residuals: W={m2['shapiro_w']:.3f}, p={m2['shapiro_p']:.3f}. "
            f"Floor-clipped records (Mortality <= 2.0): {stats['censoring']['child_mort_floor']} of {len(filtered_df)}."
        )

    with tab_multi:
        if m3 is not None:
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("R²", f"{m3['r2']:.3f}")
            c2.metric("Adj. R²", f"{m3['adj_r2']:.3f}")
            c3.metric("RMSE", f"{m3['rmse']:.2f} yr")
            c4.metric("Max VIF", f"{m3['max_vif']:.2f}", help="VIF >= 5 indicates moderate multicollinearity.")
            c5.metric(
                "Cook's D > 4/N",
                m3["influential_count"],
                help=f"Max Cook's D={m3['max_cooks_d']:.3f}; Breusch-Pagan p={m3['bp_p']:.3f}.",
            )

            pred_df = pd.DataFrame(
                [
                    {
                        "Predictor": row["predictor"],
                        "Beta": round(row["beta"], 4),
                        "Std. Beta": round(row["beta_std"], 3),
                        "OLS SE": round(row["se"], 4),
                        "HC3 SE": round(row["se_hc3"], 4),
                        "p (HC3)": f"{row['p_hc3']:.2e}" if row["p_hc3"] < 0.001 else f"{row['p_hc3']:.4f}",
                        "VIF": "inf" if not np.isfinite(row["vif"]) else round(row["vif"], 2),
                    }
                    for row in m3["predictors"]
                ]
            )
            col_tbl, col_bar = st.columns([1.35, 1.0])
            with col_tbl:
                st.subheader("HC3 Robust OLS Estimates")
                st.dataframe(pred_df, use_container_width=True, hide_index=True)
                st.caption(f"Intercept: {m3['intercept']:.2f} | df={m3['dof']} | Breusch-Pagan LM={m3['bp_lm']:.2f} (p={m3['bp_p']:.3f})")
            with col_bar:
                st.subheader("Standardized Effect Size")
                bar = (
                    alt.Chart(pred_df)
                    .mark_bar(color="#0F766E")
                    .encode(
                        x=alt.X("Std. Beta:Q", title="Standardized Beta (SD units)"),
                        y=alt.Y("Predictor:N", sort="-x", title=None),
                        tooltip=["Predictor:N", "Std. Beta:Q", "p (HC3):N", "VIF:N"],
                    )
                    .properties(height=230)
                )
                st.altair_chart(bar, use_container_width=True)
        else:
            st.info("At least 7 filtered records are required to estimate full 6-parameter multivariate OLS.")

        st.divider()
        diag_options = ["Multivariate OLS", "Preston Curve OLS"] if m3 is not None else ["Preston Curve OLS"]
        diag_choice = st.radio("Residual Diagnostics Model", options=diag_options, horizontal=True)
        if diag_choice == "Multivariate OLS" and m3 is not None:
            res_vals, fit_vals = m3["residuals"], m3["fitted"]
            sw_w, sw_p, bp_p = m3["shapiro_w"], m3["shapiro_p"], m3["bp_p"]
        else:
            res_vals, fit_vals = m1["residuals"], m1["fitted"]
            sw_w, sw_p, bp_p = m1["shapiro_w"], m1["shapiro_p"], m1["bp_p"]

        z_vals = np.zeros_like(res_vals) if np.std(res_vals) == 0 else zscore(res_vals)
        diag_df = pd.DataFrame(
            {
                "Country": filtered_df["Country"].values,
                "Region": filtered_df["Region"].values,
                "Fitted": fit_vals,
                "Residual": res_vals,
                "Z": z_vals,
            }
        )
        res_sd = float(np.std(res_vals))
        st.caption(
            f"Shapiro-Wilk W={sw_w:.3f} (p={sw_p:.3f}) | Breusch-Pagan p={bp_p:.3f} | "
            f"Dashed lines mark +/-{z_threshold:.2f} SD."
        )

        d_left, d_right = st.columns(2)
        with d_left:
            scatter_res = (
                alt.Chart(diag_df)
                .mark_circle(size=55, opacity=0.78)
                .encode(
                    x=alt.X("Fitted:Q", scale=alt.Scale(zero=False), title="Fitted Life Expectancy (yr)"),
                    y=alt.Y("Residual:Q", title="Residual (yr)"),
                    color=alt.Color("Region:N", scale=REGION_COLORS, legend=None),
                    tooltip=[
                        "Country:N",
                        "Region:N",
                        alt.Tooltip("Fitted:Q", format=".2f"),
                        alt.Tooltip("Residual:Q", format="+.2f"),
                        alt.Tooltip("Z:Q", format="+.2f"),
                    ],
                )
            )
            zero_rule = alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(color="#0F172A").encode(y="y:Q")
            res_layers = [scatter_res, zero_rule]
            if res_sd > 0:
                bounds_df = pd.DataFrame({"y": [z_threshold * res_sd, -z_threshold * res_sd]})
                res_layers.append(
                    alt.Chart(bounds_df).mark_rule(color="#DC2626", strokeDash=[5, 4]).encode(y="y:Q")
                )
            st.altair_chart(
                alt.layer(*res_layers).properties(height=300, title="Residuals vs. Fitted").interactive(),
                use_container_width=True,
            )
        with d_right:
            hist = (
                alt.Chart(diag_df)
                .mark_bar(color="#0F766E", opacity=0.85)
                .encode(
                    x=alt.X("Residual:Q", bin=alt.Bin(maxbins=16), title="Residual (yr)"),
                    y=alt.Y("count():Q", title="Count"),
                )
                .properties(height=300, title="Residual Distribution")
            )
            st.altair_chart(hist, use_container_width=True)

    with tab_corr:
        corr_method = st.radio("Correlation Method", options=["Pearson (Linear)", "Spearman (Rank)"], horizontal=True)
        corr_mat = stats["corr_matrix"] if corr_method.startswith("Pearson") else stats["spearman_matrix"]
        corr_renamed = corr_mat.rename(index=SHORT_LABELS, columns=SHORT_LABELS)
        corr_long = (
            corr_renamed.reset_index()
            .melt(id_vars="index", var_name="Variable_Y", value_name="Correlation")
            .rename(columns={"index": "Variable_X"})
        )
        corr_long["Label"] = corr_long["Correlation"].map(lambda v: f"{v:.2f}")
        corr_long["High_Contrast"] = corr_long["Correlation"].abs() > 0.55

        heat_base = alt.Chart(corr_long).encode(
            x=alt.X("Variable_X:N", title=None, axis=alt.Axis(labelAngle=-30)),
            y=alt.Y("Variable_Y:N", title=None),
        )
        rects = heat_base.mark_rect().encode(
            color=alt.Color(
                "Correlation:Q",
                scale=alt.Scale(scheme="redblue", domain=[-1, 1]),
                title="r / rho",
            ),
            tooltip=["Variable_X:N", "Variable_Y:N", alt.Tooltip("Correlation:Q", format="+.3f")],
        )
        text = heat_base.mark_text(fontSize=11).encode(
            text="Label:N",
            color=alt.condition(alt.datum.High_Contrast, alt.value("#FFFFFF"), alt.value("#0F172A")),
        )
        st.altair_chart(
            (rects + text).properties(height=420, title=f"{corr_method} Correlation Matrix"),
            use_container_width=True,
        )

        st.divider()
        st.subheader("Official IEEE PDF Report")
        st.caption("Two-column academic PDF containing Tables I–III, Figures 1–4, and full diagnostic limitations.")
        pdf_path = resolve_safe_path("eda_research_report.pdf")
        if not pdf_path.exists():
            with st.spinner("Generating IEEE PDF report..."):
                generate_eda_report()
        if pdf_path.exists():
            with open(pdf_path, "rb") as pdf_file:
                st.download_button(
                    label="Download IEEE PDF Report",
                    data=pdf_file.read(),
                    file_name="eda_research_report.pdf",
                    mime="application/pdf",
                )
        else:
            st.error("Unable to generate PDF report.")


if __name__ == "__main__":
    main()
