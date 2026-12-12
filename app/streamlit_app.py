"""Telecom Operator Analytics - dashboard.

Run from the project root:
    streamlit run app/streamlit_app.py

Pages: overview, churn predictor, model performance, customer segments, association rules.
Everything shown here comes from the models and tables saved by the notebooks (models/, reports/, data/processed/).
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
MODELS, REPORTS, PROC = ROOT / "models", ROOT / "reports", ROOT / "data" / "processed"

st.set_page_config(page_title="Telecom Operator Analytics", page_icon=":material/cell_tower:", layout="wide")

# ----------------------------------------------------------------------------- colours (validated categorical palette)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
STAY_CHURN = {"Stayed": BLUE, "Churned": ORANGE}
SHORT = {"Loyal premium customers": "Loyal premium", "New month-to-month fiber customers (at risk)": "At risk: new M-t-M fiber",
         "Basic phone-only customers": "Basic phone-only", "Young heavy data users": "Young heavy data"}
SEGMENT_COLORS = {                       # colour follows the segment, never its rank
    "Loyal premium customers": BLUE,
    "New month-to-month fiber customers (at risk)": ORANGE,
    "Basic phone-only customers": AQUA,
    "Young heavy data users": YELLOW,
}
SEGMENT_ACTIONS = {
    "Loyal premium customers": "Reward loyalty: renewal discount before the contract ends, keep premium support. Low priority for retention.",
    "Basic phone-only customers": "Improve customer-service quality and offer a low-cost loyalty plan (their churners cite support attitude and price).",
    "Young heavy data users": "Data top-ups or unlimited plans and device upgrades; push a 1-year contract with a welcome discount.",
    "New month-to-month fiber customers (at risk)": "Priority segment: discounted 1-year contract, 6 months of free Tech Support + Online Security, onboarding call at months 1 and 3.",
}


def style(fig, height=360, legend=True):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=75 if legend else 45, b=10),
                      title=dict(y=0.99, yanchor="top"), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color=INK, size=13), showlegend=legend,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None, entrywidth=90, entrywidthmode="pixels"),
                      hoverlabel=dict(bgcolor="white", font_color=INK))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, title_font_color=INK_2, tickfont_color=INK_2)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, title_font_color=INK_2, tickfont_color=INK_2)
    return fig


def pretty(name):
    return name.replace("_", ": ")


def label_with_value(name, row):
    """'Contract: Two Year = No', 'Number of Referrals = 0', 'Online Security = Yes'..."""
    if "_" in name:                                   # one-hot column, e.g. Contract_Two Year
        col, cat = name.split("_", 1)
        return f"{col}: {cat} = {'Yes' if row[col] == cat else 'No'}"
    v = row[name]
    if name in ("Tenure in Months", "Number of Referrals", "Number of Dependents", "CLTV", "Age"):
        return f"{name} = {int(v)}"
    if name in ("Monthly Charge", "Total Charges", "Total Long Distance Charges"):
        return f"{name} = {v:,.0f}"
    return f"{name} = {'Yes' if v else 'No'}"


# ----------------------------------------------------------------------------- data & models
@st.cache_resource
def load_models():
    return joblib.load(MODELS / "churn_model.joblib"), joblib.load(MODELS / "segments.joblib")


@st.cache_data
def load_data():
    df = pd.read_csv(PROC / "telco_clean.csv")
    seg = pd.read_csv(PROC / "telco_segments.csv")
    reasons = pd.read_csv(PROC / "telco_churn_reasons.csv")
    return pd.concat([df, seg, reasons[["Churn Category", "Churn Reason"]]], axis=1)


@st.cache_data
def split():
    """Same 80/20 stratified split as notebook 02 (random_state=42)."""
    df = pd.read_csv(PROC / "telco_clean.csv")
    y = df.pop("Churn")
    X = df.drop(columns=["Internet Service"])
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


@st.cache_data
def test_probabilities():
    churn, _ = load_models()
    _, X_test, _, y_test = split()
    return churn["model"].predict_proba(X_test)[:, 1], y_test.to_numpy()


@st.cache_data
def training_means():
    """Mean of each selected (encoded) feature on the training set: the 'average customer' used for explanations."""
    churn, _ = load_models()
    X_train, *_ = split()
    m = churn["model"]
    return m["select"].transform(m["prep"].transform(X_train)).mean(axis=0)


@st.cache_data
def read_csv(name, **kw):
    return pd.read_csv(REPORTS / name, **kw)


churn_bundle, seg_bundle = load_models()
MODEL, THRESHOLD = churn_bundle["model"], churn_bundle["threshold"]
KEPT = list(MODEL["prep"].get_feature_names_out()[MODEL["select"].get_support()])
DF = load_data()


def explain(row_df):
    """Contribution of each feature to the log-odds of churn, compared with the average training customer:
    w_j * (z_j - mean z_j). For a linear model these contributions add up exactly to the difference in log-odds."""
    z = MODEL["select"].transform(MODEL["prep"].transform(row_df))[0]
    return pd.Series(MODEL["clf"].coef_[0] * (z - training_means()), index=KEPT)


def segment_of(row):
    services = ["Phone Service", "Multiple Lines", "Online Security", "Online Backup", "Device Protection Plan",
                "Premium Tech Support", "Streaming TV", "Streaming Movies", "Streaming Music", "Unlimited Data"]
    values = {
        "Tenure in Months": row["Tenure in Months"], "Monthly Charge": row["Monthly Charge"],
        "Avg Monthly GB Download": row["Avg Monthly GB Download"],
        "Number of Services": sum(row[s] for s in services) + int(row["Internet Type"] != "No internet"),
        "Contract (years)": {"Month-to-Month": 0, "One Year": 1, "Two Year": 2}[row["Contract"]],
        "Number of Referrals": row["Number of Referrals"], "Age": row["Age"],
    }
    x = pd.DataFrame([values])[seg_bundle["features"]]
    c = int(seg_bundle["kmeans"].predict(seg_bundle["scaler"].transform(x))[0])
    return seg_bundle["names"][c]


# ============================================================================= PAGES
def page_overview():
    st.title("Telecom Operator Analytics")
    st.caption("Customers: who will leave, why, and what types of customers we have. "
               "Data: IBM Telco Customer Churn (extended, 7,043 customers).")

    proba, y_test = test_probabilities()
    pred = (proba >= THRESHOLD).astype(int)
    seg = DF.groupby("segment")["Churn"].agg(["mean", "size"])
    risk = seg.loc["New month-to-month fiber customers (at risk)"]

    c = st.columns(5)
    c[0].metric("Customers", f"{len(DF):,}")
    c[1].metric("Churn rate", f"{DF['Churn'].mean():.1%}", help="Share of customers who left the operator.")
    c[2].metric("Churners caught by the model", f"{recall_score(y_test, pred):.0%}",
                help=f"Recall on the test set at threshold {THRESHOLD:.2f} (target: 75%).")
    c[3].metric("Model ROC-AUC", f"{roc_auc_score(y_test, proba):.3f}", help="Test set. 0.5 = random, 1 = perfect ranking.")
    c[4].metric("At-risk segment", f"{risk['size'] / len(DF):.0%} of customers",
                f"{risk['mean']:.0%} churn", delta_color="inverse")

    left, right = st.columns(2)
    with left:
        r = DF.groupby("Contract")["Churn"].mean().reindex(["Month-to-Month", "One Year", "Two Year"]).mul(100)
        fig = go.Figure(go.Bar(x=r.index, y=r.values, marker_color=BLUE, text=[f"{v:.0f}%" for v in r.values],
                               textposition="outside", hovertemplate="%{x}: %{y:.1f}% churn<extra></extra>"))
        fig.add_hline(y=DF["Churn"].mean() * 100, line_dash="dash", line_color=INK_2,
                      annotation_text="average", annotation_font_color=INK_2)
        fig.update_layout(title="Churn rate by contract type", yaxis_title="churn rate (%)")
        st.plotly_chart(style(fig, legend=False), width="stretch")
        st.caption("A long contract is the strongest protection against churn.")
    with right:
        bands = pd.cut(DF["Tenure in Months"], [0, 6, 12, 24, 36, 48, 60, 72], include_lowest=True,
                       labels=["0-6", "7-12", "13-24", "25-36", "37-48", "49-60", "61-72"])
        r = DF.groupby(bands, observed=True)["Churn"].mean().mul(100)
        fig = go.Figure(go.Scatter(x=r.index.astype(str), y=r.values, mode="lines+markers", line=dict(color=BLUE, width=2),
                                   marker=dict(size=9), hovertemplate="%{x} months: %{y:.1f}% churn<extra></extra>"))
        fig.update_layout(title="Churn rate by tenure (months as a customer)", yaxis_title="churn rate (%)",
                          xaxis_title="tenure band (months)")
        st.plotly_chart(style(fig, legend=False), width="stretch")
        st.caption("New customers leave the most: the first year is the critical period.")

    st.subheader("What each part of the project does")
    st.dataframe(pd.DataFrame([
        ["Churn predictor", "Logistic regression (gradient descent)", "Who is likely to leave, and why?"],
        ["Model performance", "Linear vs logistic regression, threshold choice", "How reliable is the prediction?"],
        ["Customer segments", "K-Means, K-Medoids, hierarchical, DBSCAN", "What types of customers do we have?"],
        ["Association rules", "Apriori: support, confidence, lift", "Which combinations of factors lead to churn?"],
    ], columns=["Page", "Method", "Question answered"]), hide_index=True, width="stretch")


def page_predictor():
    st.title("Churn predictor")
    st.caption("Enter a customer's details to get the churn probability, the main reasons, the customer's segment and a "
               "suggested action. Model: logistic regression with 23 features (notebook 02).")

    X_train, X_test, y_train, y_test = split()
    start = st.radio("Start from", ["A typical customer (most common values)", "A real customer from the test set"],
                     horizontal=True)
    if start.startswith("A typical"):
        base = X_train.median(numeric_only=True).round().to_dict()
        base.update({c: X_train[c].mode()[0] for c in churn_bundle["categorical"]})
        base_key, actual = "avg", None
    else:
        proba, _ = test_probabilities()
        order = np.argsort(-proba)
        pick = st.select_slider("Pick a test customer (sorted from highest to lowest predicted risk)",
                                options=list(range(len(order))), value=0,
                                format_func=lambda i: f"#{i + 1} - risk {proba[order[i]]:.0%}")
        base = X_test.iloc[order[pick]].to_dict()
        base_key, actual = f"t{pick}", int(y_test.iloc[order[pick]])
    k = lambda name: f"{name}_{base_key}"          # widgets reset when the starting customer changes

    form, result = st.columns([1.15, 1])
    with form:
        a, b, c = st.tabs(["Account", "Services", "Customer"])
        with a:
            contract = st.selectbox("Contract", ["Month-to-Month", "One Year", "Two Year"],
                                    index=["Month-to-Month", "One Year", "Two Year"].index(base["Contract"]), key=k("contract"))
            tenure = st.slider("Tenure (months)", 1, 72, int(base["Tenure in Months"]), key=k("tenure"))
            monthly = st.slider("Monthly charge", 18.0, 120.0, float(base["Monthly Charge"]), 0.5, key=k("monthly"))
            pay_opts = ["Bank Withdrawal", "Credit Card", "Mailed Check"]
            payment = st.selectbox("Payment method", pay_opts, index=pay_opts.index(base["Payment Method"]), key=k("pay"))
            offer_opts = ["No offer", "Offer A", "Offer B", "Offer C", "Offer D", "Offer E"]
            offer = st.selectbox("Offer accepted", offer_opts, index=offer_opts.index(base["Offer"]), key=k("offer"))
            paperless = st.toggle("Paperless billing", bool(base["Paperless Billing"]), key=k("paperless"))
            with st.expander("Advanced"):
                cltv = st.slider("Customer lifetime value (CLTV)", 2000, 6500, int(base["CLTV"]), 50, key=k("cltv"))
                ld = st.slider("Avg monthly long-distance charges", 0.0, 50.0,
                               float(base["Avg Monthly Long Distance Charges"]), 0.5, key=k("ld"))
        with b:
            inet_opts = ["Fiber Optic", "DSL", "Cable", "No internet"]
            internet = st.selectbox("Internet type", inet_opts, index=inet_opts.index(base["Internet Type"]), key=k("inet"))
            has_inet = internet != "No internet"
            support = st.toggle("Premium Tech Support", bool(base["Premium Tech Support"]) and has_inet,
                                disabled=not has_inet, key=k("support"))
            security = st.toggle("Online Security", bool(base["Online Security"]) and has_inet, disabled=not has_inet,
                                 key=k("security"))
            unlimited = st.toggle("Unlimited data", bool(base["Unlimited Data"]) and has_inet, disabled=not has_inet,
                                  key=k("unlimited"))
            gb = st.slider("Avg monthly GB download", 0, 85, int(base["Avg Monthly GB Download"]) if has_inet else 0,
                           disabled=not has_inet, key=k("gb"))
            phone = st.toggle("Phone service", bool(base["Phone Service"]), key=k("phone"))
        with c:
            age = st.slider("Age", 19, 80, int(base["Age"]), key=k("age"))
            married = st.toggle("Married / partner", bool(base["Married"]), key=k("married"))
            n_dep = st.slider("Number of dependents", 0, 9, int(base["Number of Dependents"]), key=k("dep"))
            n_ref = st.slider("Number of referrals", 0, 11, int(base["Number of Referrals"]), key=k("ref"))

    # build the full feature row the pipeline expects (derived columns follow the rules checked in the data)
    row = dict(base)
    row.update({
        "Contract": contract, "Tenure in Months": tenure, "Monthly Charge": monthly, "Payment Method": payment,
        "Offer": offer, "Paperless Billing": int(paperless), "CLTV": cltv,
        "Avg Monthly Long Distance Charges": ld if phone else 0.0,
        "Total Long Distance Charges": round((ld if phone else 0.0) * tenure, 2),
        "Total Charges": round(monthly * tenure, 2),
        "Internet Type": internet, "Premium Tech Support": int(support and has_inet),
        "Online Security": int(security and has_inet), "Unlimited Data": int(unlimited and has_inet),
        "Avg Monthly GB Download": gb if has_inet else 0, "Phone Service": int(phone),
        "Age": age, "Senior Citizen": int(age >= 65), "Married": int(married), "Partner": int(married),
        "Number of Dependents": n_dep, "Dependents": int(n_dep > 0),
        "Number of Referrals": n_ref, "Referred a Friend": int(n_ref > 0),
    })
    if not has_inet:
        row.update({s: 0 for s in ["Online Backup", "Device Protection Plan", "Streaming TV", "Streaming Movies", "Streaming Music"]})
    if not phone:
        row["Multiple Lines"] = 0
    row_df = pd.DataFrame([row])[churn_bundle["features"]]
    p = float(MODEL.predict_proba(row_df)[0, 1])

    with result:
        mode = st.segmented_control("Decision threshold", [f"Balanced ({THRESHOLD:.2f})", "Catch more churners (0.50)"],
                                    default=f"Balanced ({THRESHOLD:.2f})")
        thr = 0.50 if mode and mode.startswith("Catch") else THRESHOLD
        st.metric("Churn probability", f"{p:.0%}")
        st.progress(p)
        if p >= thr:
            st.error(f"**At risk**: probability {p:.0%} is above the threshold {thr:.2f}. Contact this customer.",
                     icon=":material/warning:")
        else:
            st.success(f"**Likely to stay**: probability {p:.0%} is below the threshold {thr:.2f}.",
                       icon=":material/check_circle:")
        if actual is not None:
            st.caption(f"What really happened to this test customer: **{'churned' if actual else 'stayed'}**.")

        segment = segment_of(row)
        seg_rate = DF.loc[DF["segment"] == segment, "Churn"].mean()
        st.markdown(f"**Segment:** {segment} (segment churn rate {seg_rate:.0%})")
        st.info(SEGMENT_ACTIONS[segment], icon=":material/lightbulb:")

    st.subheader("Why? Main factors for this customer")
    contrib = explain(row_df)
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index[:10]).iloc[::-1]
    fig = go.Figure(go.Bar(
        x=top.values, y=[label_with_value(n, row) for n in top.index], orientation="h",
        marker_color=[ORANGE if v > 0 else BLUE for v in top.values],
        hovertemplate="%{y}<br>effect on log-odds: %{x:+.2f}<extra></extra>"))
    fig.add_vline(x=0, line_color=INK_2, line_width=1)
    fig.update_layout(title="Effect compared with the average customer (orange raises the risk, blue lowers it)",
                      xaxis_title="contribution to the log-odds of churn")
    st.plotly_chart(style(fig, height=420, legend=False), width="stretch")
    st.caption("For logistic regression these effects add up exactly: log-odds of this customer = log-odds of the average "
               "customer + sum of the bars (all 23 features).")


def page_performance():
    st.title("Model performance")
    st.caption("All numbers are on the test set (20% of customers, never used for training or for choosing settings).")

    comp = read_csv("churn_model_comparison.csv", index_col=0)
    st.subheader("Models compared")
    st.dataframe(comp.style.format("{:.3f}").highlight_max(axis=0, color="#cde2fb"), width="stretch")
    st.caption("Linear regression has the best accuracy but misses many churners; logistic regression catches about 85%. "
               "The final model keeps 23 of 41 features (one-standard-error rule) with the same recall.")

    proba, y = test_probabilities()
    st.subheader("Choose the decision threshold")
    thr = st.slider("Threshold: a customer is flagged as 'at risk' if the churn probability is above it",
                    0.05, 0.95, float(round(THRESHOLD, 2)), 0.01)
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    m = st.columns(4)
    m[0].metric("Recall (churners caught)", f"{recall_score(y, pred):.1%}", help="Target: 75%")
    m[1].metric("Precision (flagged who really churn)", f"{precision_score(y, pred, zero_division=0):.1%}")
    m[2].metric("F1-score", f"{f1_score(y, pred):.3f}")
    m[3].metric("Accuracy", f"{accuracy_score(y, pred):.1%}")
    st.markdown(f"Out of **{tp + fn}** churners in the test set the model catches **{tp}** and misses **{fn}**. "
                f"It also flags **{fp}** customers who would have stayed (cost: an unnecessary retention offer).")

    left, right = st.columns(2)
    with left:
        z = np.array([[tn, fp], [fn, tp]])
        fig = go.Figure(go.Heatmap(z=z, x=["Predicted: stay", "Predicted: churn"], y=["Actual: stay", "Actual: churn"],
                                   colorscale=[[0, "#eef4fd"], [1, "#1c5cab"]], showscale=False, xgap=2, ygap=2,
                                   text=[[f"{tn}<br>true negatives", f"{fp}<br>false alarms"],
                                         [f"{fn}<br>missed churners", f"{tp}<br>churners caught"]],
                                   texttemplate="%{text}", hovertemplate="%{y}, %{x}: %{z}<extra></extra>"))
        fig.update_traces(textfont=dict(size=14))
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(title=f"Confusion matrix at threshold {thr:.2f}")
        st.plotly_chart(style(fig, legend=False), width="stretch")
    with right:
        prec, rec, t = precision_recall_curve(y, proba)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=t, y=rec[:-1], name="recall", line=dict(color=BLUE, width=2),
                                 hovertemplate="threshold %{x:.2f}: recall %{y:.1%}<extra></extra>"))
        fig.add_trace(go.Scatter(x=t, y=prec[:-1], name="precision", line=dict(color=ORANGE, width=2),
                                 hovertemplate="threshold %{x:.2f}: precision %{y:.1%}<extra></extra>"))
        fig.add_vline(x=thr, line_dash="dash", line_color=INK_2)
        fig.add_hline(y=0.75, line_dash="dot", line_color=INK_2, annotation_text="75% target", annotation_font_color=INK_2)
        fig.update_layout(title="Precision and recall vs threshold", xaxis_title="threshold", yaxis_tickformat=".0%")
        st.plotly_chart(style(fig), width="stretch")

    left, right = st.columns(2)
    with left:
        fpr, tpr, _ = roc_curve(y, proba)
        fig = go.Figure(go.Scatter(x=fpr, y=tpr, line=dict(color=BLUE, width=2), name="model",
                                   hovertemplate="false positive rate %{x:.2f}<br>recall %{y:.2f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(color=INK_2, dash="dash", width=1), name="random",
                                 hoverinfo="skip"))
        fig.update_layout(title=f"ROC curve (AUC = {roc_auc_score(y, proba):.3f})", xaxis_title="false positive rate",
                          yaxis_title="true positive rate (recall)")
        st.plotly_chart(style(fig), width="stretch")
    with right:
        w = pd.Series(MODEL["clf"].coef_[0], index=KEPT).sort_values()
        fig = go.Figure(go.Bar(x=w.values, y=[pretty(n) for n in w.index], orientation="h",
                               marker_color=[ORANGE if v > 0 else BLUE for v in w.values],
                               customdata=np.exp(w.values),
                               hovertemplate="%{y}<br>weight %{x:+.2f}<br>odds ratio x%{customdata:.2f}<extra></extra>"))
        fig.add_vline(x=0, line_color=INK_2, line_width=1)
        fig.update_layout(title="Weights of the 23 features (orange raises the risk)", xaxis_title="weight w")
        st.plotly_chart(style(fig, height=560, legend=False), width="stretch")
        st.caption("Hover a bar to see the odds ratio e^w: e.g. a two-year contract multiplies the odds of churn by about 0.07.")

    st.subheader("Check on real data: Iranian Churn (UCI)")
    iran = read_csv("churn_telco_vs_iranian.csv", header=[0, 1], index_col=0)
    st.dataframe(iran.style.format("{:.3f}"), width="stretch")
    st.caption("The same algorithms give strong results on real telecom customers (recall 89%, ROC-AUC 0.93).")


def page_segments():
    st.title("Customer segments")
    st.caption("K-Means on 7 behavioural features (tenure, monthly charge, GB download, number of services, contract, "
               "referrals, age), k = 4 chosen with the elbow method and the silhouette score. Churn was not used to build the segments.")

    seg = DF.groupby("segment").agg(size=("Churn", "size"), churn=("Churn", "mean")).reindex(SEGMENT_COLORS.keys())
    cols = st.columns(4)
    for col, (name, r) in zip(cols, seg.iterrows()):
        col.markdown(f"<div style='border-left:6px solid {SEGMENT_COLORS[name]};padding-left:10px'>"
                     f"<b>{name}</b></div>", unsafe_allow_html=True)
        col.metric("customers", f"{int(r['size']):,} ({r['size'] / len(DF):.0%})")
        col.metric("churn rate", f"{r['churn']:.0%}")

    left, right = st.columns([1, 1.3])
    with left:
        s = seg.sort_values("churn")
        fig = go.Figure(go.Bar(x=s["churn"] * 100, y=s.index, orientation="h",
                               marker_color=[SEGMENT_COLORS[n] for n in s.index],
                               text=[f"{v:.0%}" for v in s["churn"]], textposition="outside",
                               hovertemplate="%{y}: %{x:.1f}% churn<extra></extra>"))
        fig.add_vline(x=DF["Churn"].mean() * 100, line_dash="dash", line_color=INK_2)
        fig.update_traces(cliponaxis=False)
        fig.update_layout(title="Churn rate per segment (dashed = average)", xaxis_title="churn rate (%)",
                          xaxis_range=[0, s["churn"].max() * 100 * 1.18])
        st.plotly_chart(style(fig, legend=False), width="stretch")
        churners = DF[DF["Churn"] == 1]
        at_risk_share = (churners["segment"] == "New month-to-month fiber customers (at risk)").mean()
        st.markdown(f"The at-risk segment holds **{at_risk_share:.0%} of all churners**: retention should start there.")
    with right:
        sample = DF.sample(3000, random_state=1).assign(panel=lambda d: d["segment"].map(SHORT))
        fig = px.scatter(sample, x="Tenure in Months", y="Monthly Charge", color="segment", facet_col="panel",
                         facet_col_wrap=2, color_discrete_map=SEGMENT_COLORS, opacity=0.55,
                         category_orders={"segment": list(SEGMENT_COLORS), "panel": [SHORT[n] for n in SEGMENT_COLORS]},
                         hover_data={"segment": False, "panel": False, "Contract": True, "Internet Type": True, "Churn": True})
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1], font_color=INK))
        fig.update_traces(marker=dict(size=6))
        fig.update_layout(title="Tenure vs monthly charge, one panel per segment (3,000 customers)")
        st.plotly_chart(style(fig, height=520, legend=False), width="stretch")

    st.subheader("Segment profiles")
    prof = seg_bundle["profile"].copy()
    prof = prof.set_index("segment") if "segment" in prof.columns else prof
    st.dataframe(prof.round(1), width="stretch")

    left, right = st.columns(2)
    with left:
        ct = pd.crosstab(churners["segment"], churners["Churn Category"], normalize="index").mul(100)
        ct = ct.reindex(SEGMENT_COLORS.keys())
        cat_colors = {"Competitor": BLUE, "Attitude": ORANGE, "Dissatisfaction": AQUA, "Price": YELLOW, "Other": MAGENTA}
        fig = go.Figure([go.Bar(name=c, y=[SHORT[i] for i in ct.index], x=ct[c], orientation="h", marker_color=cat_colors[c],
                                marker_line=dict(color="white", width=2),
                                hovertemplate="%{y}<br>" + c + ": %{x:.0f}%<extra></extra>") for c in cat_colors])
        fig.update_layout(barmode="stack", title="Why do the churners of each segment leave?", xaxis_title="% of the segment's churners")
        style(fig, height=380)
        fig.update_layout(legend=dict(orientation="v", x=1.02, y=1, yanchor="top", xanchor="left", traceorder="normal"),
                          margin=dict(t=45, r=10))
        st.plotly_chart(fig, width="stretch")
    with right:
        st.markdown("**Suggested action per segment**")
        for name, action in SEGMENT_ACTIONS.items():
            st.markdown(f"<div style='border-left:6px solid {SEGMENT_COLORS[name]};padding:2px 10px;margin-bottom:8px'>"
                        f"<b>{name}</b><br><span style='color:{INK_2}'>{action}</span></div>", unsafe_allow_html=True)

    st.subheader("Clustering methods compared")
    left, right = st.columns([1.2, 1])
    with left:
        st.dataframe(read_csv("clustering_comparison.csv", index_col=0).round({"silhouette (k = 4)": 3, "largest cluster (%)": 1, "max churn rate in a cluster (%)": 1}), width="stretch")
        st.caption("K-Means is kept: best silhouette, balanced segments. K-Medoids finds the same segments; single linkage "
                   "puts almost everyone in one cluster (chaining effect); DBSCAN only separates contract types.")
    with right:
        st.markdown("**K-Medoids: the most representative real customer of each cluster**")
        st.dataframe(read_csv("kmedoids_medoids.csv"), hide_index=True, width="stretch")


def prune(r):
    """Keep a rule only if no shorter rule with a subset of its items has the same or higher confidence."""
    kept = []
    for _, row in r.assign(n=r["antecedents"].str.count(",")).sort_values("n").iterrows():
        a = set(row["antecedents"].split(", "))
        if not any(set(k["antecedents"].split(", ")) < a and k["confidence"] >= row["confidence"] - 0.01 for k in kept):
            kept.append(row)
    return pd.DataFrame(kept).drop(columns="n")


def page_rules():
    st.title("Association rules (Apriori)")
    st.caption("Each customer is a transaction of items (contract, tenure band, internet type, ...). Apriori found the frequent "
               "itemsets (minsup = 5%), then the strong rules (minconf = 50%).")
    with st.expander("How to read support, confidence and lift"):
        st.markdown(
            "- **support(A → B)**: share of all customers who have A **and** B: how *frequent* the pattern is.\n"
            "- **confidence(A → B)** = support(A ∪ B) / support(A): among customers with A, the share who also have B. "
            "For B = Churn=Yes it is the churn rate of group A.\n"
            "- **lift** = confidence / support(B): how many times more likely B is with A than in general "
            "(1 = no effect, 2 = twice as likely). The average churn rate is 26.5%.")

    tab_churn, tab_stay = st.tabs(["Rules leading to churn", "Loyalty rules (Churn = No)"])
    for tab, file, base in [(tab_churn, "rules_churn_yes_all.csv", "Churn=Yes"), (tab_stay, "rules_churn_no_all.csv", "Churn=No")]:
        with tab:
            rules = read_csv(file)
            items = sorted({i for a in rules["antecedents"] for i in a.split(", ")})
            c = st.columns([1, 1, 2, 1])
            min_sup = c[0].slider("Min support", 0.05, 0.30, 0.05, 0.01, key=f"sup{base}")
            min_conf = c[1].slider("Min confidence", 0.50, 1.00, 0.50 if base == "Churn=Yes" else 0.90, 0.01, key=f"conf{base}")
            must = c[2].multiselect("Rule must contain", items, key=f"must{base}")
            dedupe = c[3].toggle("Hide redundant rules", True, key=f"dedupe{base}")
            r = rules[(rules["support"] >= min_sup) & (rules["confidence"] >= min_conf)]
            if must:
                r = r[r["antecedents"].apply(lambda a: set(must) <= set(a.split(", ")))]
            if dedupe and len(r):
                r = prune(r)
            r = r.sort_values(["confidence", "support"], ascending=False)
            st.markdown(f"**{len(r)} rules** match.")
            if len(r):
                show = r.head(25).rename(columns={"antecedents": f"IF (antecedent)  →  THEN {base}"})
                st.dataframe(show, hide_index=True, width="stretch",
                             column_config={f"IF (antecedent)  →  THEN {base}": st.column_config.TextColumn(width="large"),
                                            "support": st.column_config.NumberColumn(format="%.3f", width="small"),
                                            "confidence": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1, width="medium"),
                                            "lift": st.column_config.NumberColumn(format="%.2f", width="small")})
                _, mid, _ = st.columns([0.15, 1, 0.15])
                with mid:
                    fig = go.Figure(go.Scatter(
                        x=r["support"], y=r["confidence"], mode="markers", text=r["antecedents"],
                        marker=dict(size=9, color=r["lift"], colorscale=[[0, "#cde2fb"], [1, "#104281"]],
                                    colorbar=dict(title="lift"), line=dict(color="white", width=1)),
                        hovertemplate="%{text}<br>support %{x:.3f}<br>confidence %{y:.2f}<extra></extra>"))
                    fig.update_layout(title="Each dot is a rule", xaxis_title="support", yaxis_title="confidence")
                    st.plotly_chart(style(fig, height=420, legend=False), width="stretch")
    st.caption("Main finding: month-to-month + fiber + first year, and age 60+ + month-to-month + fiber without tech support, "
               "churn about 76% of the time (lift ≈ 2.9).")


pg = st.navigation([
    st.Page(page_overview, title="Overview", icon=":material/dashboard:", default=True),
    st.Page(page_predictor, title="Churn predictor", icon=":material/person_search:"),
    st.Page(page_performance, title="Model performance", icon=":material/monitoring:"),
    st.Page(page_segments, title="Customer segments", icon=":material/groups:"),
    st.Page(page_rules, title="Association rules", icon=":material/account_tree:"),
])
st.sidebar.caption("Data Mining project - Telecom Operator Analytics")
pg.run()
