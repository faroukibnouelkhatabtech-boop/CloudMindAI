"""CloudMind AI — interface Streamlit. Live local ou rejeu SMD public."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parent
API = os.getenv("CLOUDMIND_API_URL", "http://127.0.0.1:8765").rstrip("/")
MODE_ENV = os.getenv("CLOUDMIND_MODE", "").lower()
FORCE_REPLAY = MODE_ENV == "replay" or (MODE_ENV != "live" and (ROOT / "PUBLIC_DEMO").exists())
IS_CLOUD = bool(os.getenv("CODESPACE_NAME")) and not FORCE_REPLAY
LIVE_LABEL = "Monitoring cloud (Codespaces)" if IS_CLOUD else "Monitoring local"
LIVE_SOURCE = "Environnement Linux distant (GitHub Codespaces)" if IS_CLOUD else "Poste surveille"

BENCHMARK_API = os.getenv("CLOUDMIND_BENCHMARK_API_URL", "").rstrip("/")
PILOT = ROOT / "reference_results" / "pilot"
PALETTE = {"isolation_forest": "#5e9cf6", "dense_ae": "#38c9b5", "lstm_ae": "#b092f9"}
MODELS = {"isolation_forest": "Isolation Forest", "dense_ae": "Dense AE", "lstm_ae": "LSTM AE"}
LABELS = {"cpu": "CPU", "ram": "Mémoire", "disk": "Disque I/O", "network": "Réseau I/O"}
METRIC_COLORS = {"cpu": "#75aaff", "ram": "#a78bfa", "disk": "#38c9b5", "network": "#f2b66a"}
UNITS = {"cpu": "%", "ram": "%", "disk": "MB/s", "network": "MB/s"}

st.set_page_config(page_title="CloudMind AI | Observabilité", page_icon="◈", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
:root { --cm-cyan:#38c9b5; --cm-border:#26344a; }
[data-testid="stSidebar"] { border-right:1px solid #27364a; }
[data-testid="stAppViewContainer"] .block-container { padding-top:2rem; max-width:1550px; }
[data-testid="stMetric"] { background:#151f30; border:1px solid #2b3a51; border-radius:14px; padding:17px 19px; }
[data-testid="stMetricLabel"] { color:#a4b5cb; font-size:12px; letter-spacing:.035em; }
[data-testid="stMetricValue"] { font-size:29px; letter-spacing:-.04em; }
div[data-testid="stVerticalBlockBorderWrapper"] > div { border-color:#26354b; border-radius:15px; }
.cm-brand { font-size:23px; font-weight:700; letter-spacing:-.06em; line-height:1.3; color:#f1f5ff; }
.cm-brand span { color:#38c9b5; }
.cm-sub { font-size:12px; color:#8ea2be; margin-top:3px; }
.cm-health { display:flex; gap:7px; align-items:center; color:#9fb0c6; font-size:12px; margin:12px 0; }
.cm-dot { display:inline-block;height:8px;width:8px;border-radius:50%;background:#38c9b5; }
h1 { font-size:2.05rem !important; font-weight:680 !important; letter-spacing:-.05em !important; }
h2,h3 { letter-spacing:-.025em; }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown('<div class="cm-brand">◈ CloudMind <span>AI</span></div><div class="cm-sub">Infrastructure observability</div>', unsafe_allow_html=True)
    st.markdown("---")
    page = st.radio("Navigation", ["Vue d’ensemble", "Historique des alertes", "Benchmark SMD", "Architecture"], label_visibility="collapsed")
    st.markdown("---")
    if FORCE_REPLAY:
        mode = "Rejeu SMD"
        st.info("Démo cloud · données de benchmark")
    else:
        mode = st.radio("Source de données", [LIVE_LABEL, "Rejeu SMD"], index=0)
    st.caption("ML/DL · M2 Big Data & Cloud Computing")
    st.caption("v1.3 · CloudMind AI")


def api_get(path, default=None):
    if FORCE_REPLAY:
        return default
    try:
        r = requests.get(API+path, timeout=1.5)
        r.raise_for_status()
        return r.json()
    except requests.RequestException:
        return default


def api_post(path):
    try:
        r = requests.post(API+path, headers={"X-CloudMind-Action":"local"}, timeout=4)
        r.raise_for_status()
        return True, r.json()
    except requests.RequestException as exc:
        return False, str(exc)


def plot_base(fig, height=300, ylabel=None):
    fig.update_layout(
        template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#111b2b", font=dict(color="#b9c7d8", size=11),
        margin=dict(l=4,r=12,t=22,b=4), legend=dict(orientation="h", y=1.03, x=0),
        hovermode="x unified", xaxis=dict(showgrid=False, linecolor="#27384f"),
        yaxis=dict(gridcolor="#26344a", title=ylabel, zeroline=False),
    )
    return fig


def get_history(s):
    rows = []
    for item in s.get("history", []):
        rows.append({"timestamp": item["timestamp"], **item["values"], "score": item["score"],
                     "threshold": item["threshold"], "anomaly": item["anomaly"], "top_metric": item["top_metric"]})
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


def resource_plot(df, keys, ylabel):
    f = go.Figure()
    for key in keys:
        f.add_trace(go.Scatter(x=df["timestamp"], y=df[key], mode="lines", name=LABELS[key],
                               line=dict(color=METRIC_COLORS[key], width=2)))
    plot_base(f, ylabel=ylabel)
    if ylabel == "%":
        f.update_yaxes(range=[0, 100])
    else:
        f.update_yaxes(rangemode="tozero")
    return f


def status(s):
    state = s["state"]
    if state == "calibration":
        st.info(f"Calibration normale : {s['baseline_count']} / {s['baseline_target']} échantillons. Laisse la machine surveillée au repos.")
        st.progress(min(1, s["baseline_count"]/s["baseline_target"]))
    elif state == "training":
        st.info("Entraînement du modèle live…")
    elif state == "error":
        st.error("Erreur de collecte : " + str(s["error"]))
    else:
        latest = s.get("latest") or {}
        if latest.get("anomaly"):
            st.error("ANOMALIE DÉTECTÉE — " + LABELS.get(latest.get("top_metric"), "métrique indéterminée"))
        else:
            st.success("SURVEILLANCE ACTIVE — modèle calibré")
    if s["load_active"]:
        st.warning("Test de charge CPU en cours (20 secondes).")


@st.fragment(run_every="2s")
def live_dashboard():
    s = api_get("/v1/snapshot?limit=300")
    if s is None:
        st.warning("API live indisponible. Vérifie le service FastAPI ou sélectionne Rejeu SMD.")
        return
    status(s)
    latest = s["latest"]
    if not latest:
        st.info("En attente du premier échantillon…")
        return
    df = get_history(s)
    cols = st.columns(4)
    for col, (key, label) in zip(cols, LABELS.items()):
        amount = latest["values"][key]
        prior = df[key].iloc[max(0, len(df)-10)]
        delta = amount-prior if len(df)>1 else None
        col.metric(label, f"{amount:.1f} {UNITS[key]}", f"{delta:+.1f} {UNITS[key]}" if delta is not None else None, delta_color="off")
    c1,c2 = st.columns([1,1])
    with c1:
        with st.container(border=True):
            st.subheader("CPU & mémoire")
            st.plotly_chart(resource_plot(df, ["cpu","ram"], "%"), width="stretch", key="live_util")
    with c2:
        with st.container(border=True):
            st.subheader("Débits disque & réseau")
            st.plotly_chart(resource_plot(df, ["disk","network"], "MB/s"), width="stretch", key="live_io")
    c1,c2 = st.columns([1.6,1])
    with c1:
        with st.container(border=True):
            st.subheader("Score d’anomalie")
            scored = df.dropna(subset=["score","threshold"]).copy()
            if not scored.empty:
                f = go.Figure()
                # Un ratio > 1 signifie que le seuil appris est dépassé.
                scored["ratio"] = scored["score"]/scored["threshold"]
                f.add_trace(go.Scatter(x=scored.timestamp,y=scored.ratio,mode="lines",name="Score / seuil",line=dict(color="#38c9b5",width=2)))
                f.add_hline(y=1,line_dash="dash",line_color="#f2b66a",annotation_text="Seuil = 1")
                anomaly = scored[scored.anomaly]
                f.add_trace(go.Scatter(x=anomaly.timestamp,y=anomaly.ratio,mode="markers",name="Alerte",marker=dict(color="#fc637a",size=7)))
                plot_base(f, ylabel="Ratio"); f.update_yaxes(rangemode="tozero")
                st.plotly_chart(f,width="stretch",key="live_score")
            else:
                st.caption("Disponible dès que la calibration est terminée.")
    with c2:
        with st.container(border=True):
            st.subheader("Contribution au score")
            if latest["contributions"]:
                values=latest["contributions"]; keys=sorted(values,key=values.get)
                f=go.Figure(go.Bar(x=[values[k] for k in keys],y=[LABELS[k] for k in keys],orientation="h",marker_color=[METRIC_COLORS[k] for k in keys],text=[f"{values[k]:.1f}%" for k in keys],textposition="auto"))
                plot_base(f,height=300);f.update_xaxes(title="% de l’erreur totale",range=[0,100])
                st.plotly_chart(f,width="stretch",key="contrib")
                st.caption("Attribution par erreur de reconstruction ; ce n’est pas une preuve de causalité.")
            else:
                st.caption("En attente du premier score.")
    a,b,c = st.columns([1,1,1.5])
    if a.button("Tester une charge CPU",type="primary",disabled=s["state"]!="ready" or s["load_active"] or not s["load_allowed"],key="load"):
        ok, msg=api_post("/v1/demo/load")
        if ok: st.toast("Test lancé : 20 secondes.")
        else: st.error(msg)
    if b.button("Recalibrer",disabled=s["load_active"],key="recal"):
        ok,msg=api_post("/v1/recalibrate")
        if ok: st.toast("Nouvelle calibration.")
        else: st.error(msg)
    c.download_button("Exporter les métriques (CSV)",df.to_csv(index=False).encode(),file_name="cloudmind_live.csv",mime="text/csv",key="live_export")
    st.caption(f"Source : {LIVE_SOURCE} · fréquence ≈ 1 seconde · historique de session, non persistant.")


def replay_dashboard():
    st.info("REJEU SMD — scores enregistrés sur un dataset public anonymisé ; ce n’est pas un monitoring live.")
    full_scores = ROOT / "public_results" / "full" / "scores"
    score_dir = PILOT / "scores"
    for candidate in (ROOT / "results" / "full" / "scores",
                      ROOT / "public_results" / "full" / "scores"):
        if candidate.is_dir():
            dirs = [d for d in candidate.iterdir() if d.is_dir()]
            if len(dirs) == 28 and all((d / f"{m}.npz").is_file()
                                       for d in dirs for m in MODELS):
                score_dir = candidate
                break
    machines = sorted(d.name for d in score_dir.iterdir() if d.is_dir()) if score_dir.is_dir() else []
    if not machines:
        st.error("Résultats SMD absents.")
        return
    st.caption(f"{'Benchmark complet' if len(machines) == 28 else 'Pilote'} · {len(machines)} machines")
    a,b=st.columns(2)
    machine=a.selectbox("Machine SMD",machines)
    model=b.selectbox("Détecteur",list(MODELS),format_func=MODELS.get)
    p=score_dir/machine/f"{model}.npz"
    with np.load(p,allow_pickle=False) as data:
        idx=data["index"]; scores=data["score"]; labels=data["label"]; pred=data["prediction"]; thr=float(data["threshold"])
        top=data["top_feature_indices"] if "top_feature_indices" in data else None
        vals=data["top_contributions"] if "top_contributions" in data else None
    anchor=st.slider("Position du rejeu (pas temporel)",0,len(idx)-1,min(20000,len(idx)-1),step=1)
    start=max(0,anchor-1500); end=min(len(idx),anchor+1501)
    ratio=scores/ max(thr,1e-12)
    c1,c2,c3,c4=st.columns(4)
    c1.metric("Score / seuil",f"{ratio[anchor]:.2f}×")
    c2.metric("Prédiction", "Anomalie" if pred[anchor] else "Normal")
    c3.metric("Annotation SMD", "Anomalie" if labels[anchor] else "Normal")
    c4.metric("Fenêtres évaluées", f"{len(idx):,}".replace(","," "))
    with st.container(border=True):
        st.subheader("Chronologie des scores")
        f=go.Figure(go.Scatter(x=idx[start:end],y=np.log10(1+ratio[start:end]),mode="lines",name="log₁₀(1 + score/seuil)",line=dict(color=PALETTE[model],width=2)))
        f.add_hline(y=np.log10(2),line_dash="dash",line_color="#f2b66a",annotation_text="Seuil")
        for j,k in _segments(labels[start:end]):
            f.add_vrect(x0=idx[start+j],x1=idx[start+k-1]+1,fillcolor="#ef476f",opacity=.18,line_width=0)
        f.add_vline(x=idx[anchor],line_color="#b5c7db",line_dash="dot")
        plot_base(f,height=430,ylabel="log₁₀(1 + score / seuil)")
        st.plotly_chart(f,width="stretch",key="replay_chart")
        st.caption("Zones rouges : anomalies annotées. La ligne verticale repère la fenêtre sélectionnée.")
    if top is not None:
        st.subheader("Dimensions contribuant le plus au score")
        data=pd.DataFrame({"Dimension anonymisée":[f"M{i+1:02}" for i in top[anchor]],"Erreur de reconstruction":vals[anchor]})
        st.dataframe(data,hide_index=True,width="stretch")
    else:
        st.caption("Attribution par reconstruction non applicable à Isolation Forest.")


def _segments(binary):
    binary=np.asarray(binary,dtype=np.int8)
    starts=np.flatnonzero(np.diff(np.r_[0,binary])==1)
    ends=np.flatnonzero(np.diff(np.r_[binary,0])==-1)+1
    return list(zip(starts,ends))


@st.fragment(run_every="3s")
def alert_history():
    s=api_get("/v1/snapshot?limit=1")
    if s is None:
        st.info("Connecte l’API locale pour consulter les alertes en direct.")
        return
    items=s["alerts"]
    st.metric("Alertes enregistrées (session)",len(items))
    if not items:
        st.success("Aucune alerte enregistrée pour cette session.")
        return
    rows=[{"Heure (UTC)":r["timestamp"],"Métrique dominante":LABELS.get(r["top_metric"],r["top_metric"]),
           "Score":r["score"],"Seuil":r["threshold"],"Ratio":r["score"]/max(r["threshold"],1e-12)} for r in items]
    data=pd.DataFrame(rows)
    st.dataframe(data,hide_index=True,width="stretch",column_config={"Ratio":st.column_config.NumberColumn(format="%.2f×")})
    st.download_button("Exporter les alertes",data.to_csv(index=False).encode(),file_name="cloudmind_alerts.csv",mime="text/csv")


def benchmark():
    # Le benchmark complet validé est préféré au pilote ; l'API Docker est optionnelle.
    def valid_full(df):
        return len(df)==84 and df["machine"].nunique()==28 and df.groupby("machine")["model"].nunique().eq(3).all()
    path=PILOT
    for candidate in (ROOT/"results"/"full", ROOT/"public_results"/"full"):
        if (candidate/"results.csv").is_file() and (candidate/"summary.csv").is_file():
            try:
                if valid_full(pd.read_csv(candidate/"results.csv")):
                    path=candidate
                    break
            except (OSError,ValueError,KeyError): pass
    s=pd.read_csv(path/"summary.csv")
    r=pd.read_csv(path/"results.csv")
    if BENCHMARK_API:
        try:
            a=requests.get(BENCHMARK_API+"/v1/benchmark/summary",timeout=2)
            b=requests.get(BENCHMARK_API+"/v1/benchmark/results",timeout=2)
            a.raise_for_status(); b.raise_for_status()
            candidate=pd.DataFrame(b.json()["data"])
            comparison=pd.DataFrame(a.json()["data"])
            if valid_full(candidate) and len(comparison)==3:
                s,r=comparison,candidate
                st.caption("Source : API de benchmark Docker (lecture seule).")
        except (requests.RequestException,ValueError,KeyError):
            st.warning("API de benchmark indisponible ; affichage de la copie locale vérifiée.")
    n=int(s.n_machines.min())
    baseline_dir=ROOT/"public_results"/"full"/"baseline"
    names=dict(MODELS)
    colors=dict(PALETTE)
    baseline=None
    comparison=s.copy()
    if n==28:
        try:
            br=pd.read_csv(baseline_dir/"results.csv")
            bs=pd.read_csv(baseline_dir/"summary.csv")
            if (len(br)==28 and br.machine.nunique()==28 and set(br.machine)==set(r.machine)
                    and br.model.eq("zero_reconstruction").all() and len(bs)==1
                    and bs.model.eq("zero_reconstruction").all() and bs.n_machines.eq(28).all()):
                baseline=br
                comparison=pd.concat([s,bs],ignore_index=True)
                names["zero_reconstruction"]="Baseline (sans apprentissage)"
                colors["zero_reconstruction"]="#f2b66a"
        except (OSError, ValueError, KeyError):
            st.warning("Résultats de la baseline indisponibles.")
    st.caption(f"{'Évaluation complète' if n==28 else 'Pilote exploratoire'} · {n} machines · {len(r)} évaluations des détecteurs"
               + (" + 28 évaluations de la baseline" if baseline is not None else ""))
    cols=st.columns(3)
    for c, field, label in zip(cols,["f1_mean","average_precision_mean","f1_point_adjusted_mean"],["F1 brut (max)","Average precision (max)","F1 ajusté (max)"]):
        ix=comparison[field].idxmax(); c.metric(label,f"{comparison.loc[ix,field]:.3f}",names[comparison.loc[ix,"model"]],delta_color="off")
    with st.container(border=True):
        st.subheader("Comparaison des méthodes")
        f=go.Figure()
        for model in names:
            row=comparison[comparison.model==model].iloc[0]
            f.add_trace(go.Bar(name=names[model],x=["F1 brut","Average precision","F1 ajusté"],y=[row.f1_mean,row.average_precision_mean,row.f1_point_adjusted_mean],marker_color=colors[model],
                               error_y=dict(type="data",array=[row.f1_std,row.average_precision_std,row.f1_point_adjusted_std],visible=True)))
        plot_base(f,height=370,ylabel="Moyenne macro"); f.update_yaxes(range=[0,1.05]);f.update_layout(barmode="group")
        st.plotly_chart(f,width="stretch")
    if baseline is not None:
        st.info("La baseline utilise la moyenne des carrés des valeurs standardisées, sans modèle appris. "
                "Les autoencodeurs améliorent l’AP par rapport à Isolation Forest, mais leur avantage sur cette baseline "
                "n’est pas démontré : le F1 brut de la baseline est supérieur en moyenne.")
        st.caption("Les barres d’erreur indiquent l’écart-type entre machines. La baseline est évaluée avec le même découpage et le même percentile de calibration.")
    display=r[["machine","model","precision","recall","f1","average_precision","f1_point_adjusted","train_seconds"]].copy()
    display["model"]=display.model.map(MODELS)
    st.dataframe(display,hide_index=True,width="stretch")
    st.download_button("Exporter les résultats scientifiques (CSV)",r.to_csv(index=False).encode(),file_name="cloudmind_benchmark.csv",mime="text/csv")
    if baseline is not None:
        with st.expander("Détail de la baseline — 28 machines"):
            st.dataframe(baseline[["machine","precision","recall","f1","average_precision","roc_auc","false_positive_rate"]],
                         hide_index=True,width="stretch")
            st.download_button("Exporter la baseline (CSV)",baseline.to_csv(index=False).encode(),
                               file_name="cloudmind_baseline.csv",mime="text/csv")
        st.caption("Le rejeu contient les 84 traces originales des trois détecteurs ; la baseline est une comparaison scientifique supplémentaire.")
    st.caption("F1 brut = métrique principale. F1 ajusté = secondaire, susceptible de surestimer les performances. Seuil calibré sans labels de test.")


if page=="Vue d’ensemble":
    st.title("Vue d’ensemble")
    st.caption("Surveillance multivariée et détection d’anomalies")
    if mode=="Rejeu SMD" or FORCE_REPLAY:
        replay_dashboard()
    else:
        live_dashboard()
elif page=="Historique des alertes":
    st.title("Historique des alertes")
    if mode=="Rejeu SMD" or FORCE_REPLAY:
        st.info("En rejeu, les anomalies annotées et prédictions sont visibles dans la vue d’ensemble. L’historique live est disponible en mode monitoring.")
    else:
        alert_history()
elif page=="Benchmark SMD":
    st.title("Évaluation scientifique")
    st.caption("Isolation Forest · Dense Autoencoder · LSTM Autoencoder · Baseline sans apprentissage")
    benchmark()
else:
    st.title("Architecture")
    st.caption("Deux pipelines indépendants : recherche et démonstration.")
    c1,c2=st.columns(2)
    with c1:
        with st.container(border=True):
            st.subheader("Monitoring temps réel")
            st.markdown("**PC Windows/Linux ou environnement Codespaces** → psutil → fenêtre de 5 mesures → Dense AE live → FastAPI → Streamlit")
            st.markdown("Le modèle est calibré sur 90 mesures normales, puis déclenche une alerte lorsque le score dépasse le seuil.")
            st.caption("Le modèle live est distinct des trois modèles SMD.")
    with c2:
        with st.container(border=True):
            st.subheader("Benchmark scientifique")
            st.markdown("**SMD (28 machines, 38 variables)** → fenêtre de 30 pas → 3 détecteurs + baseline simple → évaluation indépendante → résultats CSV")
            st.markdown("Les données de test ne participent pas à l’entraînement ni à la calibration du seuil.")
            st.caption("Les variables SMD sont anonymisées. Un score de contribution n’est pas une cause.")
    st.subheader("Modes d’exploitation")
    st.markdown("- **Local :** collecte réelle du PC, API et dashboard.\n- **Cloud live (Codespaces) :** métriques de l’environnement Linux distant.\n- **Rejeu cloud public :** résultats SMD enregistrés, sans collecte en direct.\n- **Docker :** démo de rejeu et API de benchmark en lecture seule conteneurisées.")
