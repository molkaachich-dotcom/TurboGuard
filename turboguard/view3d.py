"""Simplified 3D turbofan with sensor markers. Shapes and positions are illustrative."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .data import USEFUL, features

# name, position along the engine (0 = inlet, 10 = nozzle), angle around the axis (degrees)
SENSORS = {
    "s8": ("Fan speed", 0.8, 60), "s13": ("Corrected fan speed", 0.8, 180), "s15": ("Bypass ratio", 1.8, 300),
    "s2": ("LPC outlet temperature", 3.0, 30), "s3": ("HPC outlet temperature", 5.0, 0),
    "s7": ("HPC outlet pressure", 5.0, 90), "s11": ("HPC outlet static pressure", 5.0, 180),
    "s9": ("Core speed", 4.2, 270), "s14": ("Corrected core speed", 4.2, 135), "s12": ("Fuel flow ratio", 6.0, 45),
    "s17": ("Bleed enthalpy", 5.5, 315), "s20": ("HPT coolant bleed", 7.0, 120),
    "s21": ("LPT coolant bleed", 8.2, 240), "s4": ("LPT outlet temperature", 8.8, 0),
}
PROFILE = [(0, 1.9), (1, 2.0), (2.2, 1.5), (3.5, 1.1), (5, 0.9), (6, 1.15), (7, 1.0), (8.5, 1.25), (10, 0.7)]
COLORS = {"healthy": "#00e5ff", "warning": "#ffb000", "critical": "#ff2d75"}
STATUS_COLORS = {"nominal": "#39ff14", "alert": "#ffb000", "critical": "#ff2d75"}


def radius(x: float) -> float:
    return float(np.interp(x, *zip(*PROFILE)))


def sensor_states(history: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Per-sensor status: distance of the recent mean from healthy data, in standard deviations."""
    recent = history[USEFUL].tail(5).mean()
    before = history[USEFUL].iloc[-25:-5].mean() if len(history) > 5 else recent
    std = reference[USEFUL].std()
    z = (recent - reference[USEFUL].mean()) / std
    move = (recent - before) / std
    status = np.select([z.abs() >= 3, z.abs() >= 2], ["critical", "alert"], "nominal")
    trend = np.select([move > 0.5, move < -0.5], ["rising", "falling"], "stable")
    return pd.DataFrame({"value": history[USEFUL].iloc[-1], "deviation": z.round(2),
                         "trend": trend, "status": status}, index=USEFUL)


def sensor_contributions(history: pd.DataFrame, explainer) -> pd.Series:
    """SHAP effect on remaining life, summed over each sensor's features."""
    x = features(history.reset_index(drop=True)).tail(1)
    values = pd.Series(explainer.shap_values(x)[0], index=x.columns)
    return values.groupby(values.index.str.split("_").str[0]).sum().reindex(USEFUL)


def engine_figure(states: pd.DataFrame, severity: str, selected: str) -> go.Figure:
    lines = []  # (x, y, z) wireframe segments, separated by NaN
    theta = np.linspace(0, 2 * np.pi, 48)
    for x in np.linspace(0, 10, 21):
        lines.append((np.full(48, x), radius(x) * np.cos(theta), radius(x) * np.sin(theta)))
    xs = np.linspace(0, 10, 60)
    for a in np.linspace(0, 2 * np.pi, 13)[:-1]:
        r = np.array([radius(x) for x in xs])
        lines.append((xs, r * np.cos(a), r * np.sin(a)))
    for a in np.linspace(0, 2 * np.pi, 19)[:-1]:  # fan blades
        t = np.linspace(0, 1, 10)
        lines.append((0.4 + 0.3 * t, (0.3 + 1.5 * t) * np.cos(a + 0.4 * t), (0.3 + 1.5 * t) * np.sin(a + 0.4 * t)))
    wire = [np.concatenate([np.append(line[i], np.nan) for line in lines]) for i in range(3)]

    fig = go.Figure(go.Scatter3d(x=wire[0], y=wire[1], z=wire[2], mode="lines", hoverinfo="skip",
                                 line={"color": COLORS[severity], "width": 2}, opacity=0.45))
    ids = list(SENSORS)
    pos = [(x, (radius(x) + 0.25) * np.cos(np.radians(a)), (radius(x) + 0.25) * np.sin(np.radians(a)))
           for _, x, a in SENSORS.values()]
    px, py, pz = zip(*pos)
    fig.add_trace(go.Scatter3d(
        x=px, y=py, z=pz, mode="markers+text", text=ids, textfont={"color": "white"},
        hovertext=[f"{i}: {SENSORS[i][0]} ({states.status[i]})" for i in ids], hoverinfo="text",
        marker={"size": [14 if i == selected else 7 for i in ids],
                "color": [STATUS_COLORS[states.status[i]] for i in ids],
                "line": {"color": "white", "width": 2}}))
    hidden = {"visible": False}
    fig.update_layout(height=520, showlegend=False, margin={"l": 0, "r": 0, "t": 0, "b": 0},
                      paper_bgcolor="#070b14", uirevision="camera",
                      scene={"xaxis": hidden, "yaxis": hidden, "zaxis": hidden, "aspectmode": "data",
                             "bgcolor": "#070b14", "camera": {"eye": {"x": 0.4, "y": -2.1, "z": 0.8}}})
    return fig
