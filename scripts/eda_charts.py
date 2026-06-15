"""Generate EDA charts as SVG using Altair."""
import h5py, numpy as np, json, altair as alt

# ---- Chart 1: Effective dimensionality ----
f = h5py.File('data/v2_mixed_mirror.h5', 'r')
obs = f['obs'][:]
std = obs.std(axis=0)
active_raw = int((std > 0.001).sum())
constant_raw = 53 - active_raw
nstd = f['meta/obs_std'][:]
effective_norm = int((nstd > 0.01).sum())
zeroed_norm = 53 - effective_norm
f.close()

dim_df = alt.Data(values=[
    {"Categoria": "Activa", "Cantidad": active_raw, "Grupo": "Cruda (53-dim)"},
    {"Categoria": "Constante", "Cantidad": constant_raw, "Grupo": "Cruda (53-dim)"},
    {"Categoria": "Efectiva", "Cantidad": effective_norm, "Grupo": "Normalizada (post-z-score)"},
    {"Categoria": "Anulada (std<0.01)", "Cantidad": zeroed_norm, "Grupo": "Normalizada (post-z-score)"},
])

chart1 = alt.Chart(dim_df).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
    x=alt.X('Grupo:N', axis=alt.Axis(labelAngle=0, labelFontSize=11, title=None)),
    y=alt.Y('Cantidad:Q', title='Features', scale=alt.Scale(domain=[0, 53])),
    color=alt.Color('Categoria:N',
        scale=alt.Scale(range=['#4CAF50', '#BDBDBD', '#66BB6A', '#E0E0E0']),
        legend=alt.Legend(title=None, labelFontSize=10)),
    xOffset='Categoria:N',
).properties(
    width=280, height=180,
    title=alt.TitleParams('Dimensionalidad efectiva del espacio de observacion',
        fontSize=12, anchor='start', dy=-8),
)

# ---- Chart 2: Reward sparsity ----
f = h5py.File('data/smesh_bot_350k.h5', 'r')
rewards = f['rewards'][:]
total = len(rewards)
f.close()

reward_df = alt.Data(values=[
    {"Tipo": "Cero (99.0%)", "Porcentaje": float((rewards == 0).sum() / total * 100), "Frames": int((rewards == 0).sum())},
    {"Tipo": "Positiva (0.5%)", "Porcentaje": float((rewards > 0).sum() / total * 100), "Frames": int((rewards > 0).sum())},
    {"Tipo": "Negativa (0.4%)", "Porcentaje": float((rewards < 0).sum() / total * 100), "Frames": int((rewards < 0).sum())},
])

chart2 = alt.Chart(reward_df).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
    x=alt.X('Tipo:N', axis=alt.Axis(labelAngle=0, labelFontSize=9, title=None), sort=None),
    y=alt.Y('Porcentaje:Q', title='Porcentaje de frames', scale=alt.Scale(domain=[0, 100])),
    color=alt.Color('Tipo:N',
        scale=alt.Scale(range=['#BDBDBD', '#66BB6A', '#EF5350']),
        legend=None),
).properties(
    width=280, height=180,
    title=alt.TitleParams('Esparsidad de la recompensa nativa',
        fontSize=12, anchor='start', dy=-8),
)

# ---- Chart 3: Action distribution ----
f = h5py.File('data/expert_smesh_mirror_150k.h5', 'r')
expert_actions = f['actions'][:]
f.close()

from smeshlite.env import SmeshLiteEnv
env = SmeshLiteEnv(obs_mode='full', action_mode='single', render_mode='none', opponent_brain='Random Bot', stocks=3)
obs, info = env.reset()
random_actions = []
for step in range(5000):
    action = env.action_space.sample()
    obs, reward, term, trunc, info = env.step(action)
    random_actions.append(action)
    if term or trunc:
        obs, info = env.reset()
env.close()
random_actions = np.array(random_actions)

btn_names = ['Izquierda', 'Derecha', 'Arriba', 'Ataque']
action_values = []
for i in range(4):
    action_values.append({"Boton": btn_names[i], "Porcentaje": float((expert_actions[:, i] > 0).mean() * 100), "Fuente": "Experto (SmeshBot)"})
    action_values.append({"Boton": btn_names[i], "Porcentaje": float((random_actions[:, i] > 0).mean() * 100), "Fuente": "Aleatorio"})

action_df = alt.Data(values=action_values)

chart3 = alt.Chart(action_df).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
    x=alt.X('Boton:N', axis=alt.Axis(labelAngle=0, labelFontSize=11, title=None)),
    y=alt.Y('Porcentaje:Q', title='% de frames activo', scale=alt.Scale(domain=[0, 60])),
    color=alt.Color('Fuente:N',
        scale=alt.Scale(range=['#FF9800', '#90CAF9']),
        legend=alt.Legend(title=None, labelFontSize=10)),
    xOffset='Fuente:N',
).properties(
    width=280, height=180,
    title=alt.TitleParams('Distribucion de acciones: experto vs aleatorio',
        fontSize=12, anchor='start', dy=-8),
)

# ---- Chart 4: Cross-player correlations ----
f = h5py.File('data/v2_mixed_mirror.h5', 'r')
obs = f['obs'][:]
f.close()

cross_pairs = [
    ("p0_x / p1_x", 0, 11),
    ("p0_y / p1_y", 1, 12),
    ("p0_vx / p1_vx", 2, 13),
    ("p0_vy / p1_vy", 3, 14),
    ("p0_damage / p1_damage", 4, 15),
    ("p0_facing / p1_facing", 5, 16),
    ("p0_hitstun / p1_hitstun", 8, 18),
    ("p0_grounded / p1_grounded", 9, 19),
]

corr_values = []
for name, ia, ib in cross_pairs:
    r = float(np.corrcoef(obs[:, ia], obs[:, ib])[0, 1])
    corr_values.append({"Par": name, "Correlacion": r})

corr_df = alt.Data(values=corr_values)

chart4 = alt.Chart(corr_df).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
    x=alt.X('Par:N', axis=alt.Axis(labelAngle=-35, labelFontSize=8, title=None), sort=None),
    y=alt.Y('Correlacion:Q', title='r', scale=alt.Scale(domain=[-0.15, 0.15])),
    color=alt.condition(
        alt.datum.Correlacion > 0,
        alt.value('#66BB6A'),
        alt.value('#EF5350')
    ),
).properties(
    width=320, height=180,
    title=alt.TitleParams('Correlaciones cruzadas entre jugadores (p0 vs p1)',
        fontSize=12, anchor='start', dy=-8),
)

# ---- Chart 5: Episode length distribution ----
f = h5py.File('data/v2_mixed_mirror.h5', 'r')
ep_lens = f['episode_lengths'][:]
f.close()

bins = np.arange(0, 6000, 250)
hist, edges = np.histogram(ep_lens, bins=bins)
ep_values = []
for i in range(len(hist)):
    if hist[i] > 0:
        ep_values.append({
            "Duracion_frames": int((edges[i] + edges[i+1]) / 2),
            "Episodios": int(hist[i]),
            "Duracion_seg": round((edges[i] + edges[i+1]) / 2 / 60, 1),
        })

ep_df = alt.Data(values=ep_values)

chart5 = alt.Chart(ep_df).mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
    x=alt.X('Duracion_seg:Q', axis=alt.Axis(labelAngle=0, labelFontSize=10, title='Duracion (seg)'),
        bin=alt.Bin(maxbins=25)),
    y=alt.Y('Episodios:Q', title='Episodios'),
    color=alt.value('#7E57C2'),
).properties(
    width=280, height=180,
    title=alt.TitleParams('Distribucion de duracion de episodios',
        fontSize=12, anchor='start', dy=-8),
)

# ---- Save all charts ----
chart1.save('reporte/imgs/eda_dimensionalidad.svg')
chart2.save('reporte/imgs/eda_recompensa.svg')
chart3.save('reporte/imgs/eda_acciones.svg')
chart4.save('reporte/imgs/eda_correlaciones.svg')
chart5.save('reporte/imgs/eda_episodios.svg')
print("All 5 charts saved")
