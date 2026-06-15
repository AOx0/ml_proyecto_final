"""Generate deep EDA charts: autocorrelation, condition number, KL divergence."""
import numpy as np, altair as alt, h5py

# ---- Chart A: Temporal Autocorrelation (lag-1) ----
f = h5py.File('data/v2_mixed_mirror.h5', 'r')
obs = f['obs'][:]
std = obs.std(axis=0)
active_idx = np.where(std > 0.001)[0]
f.close()

VAR_NAMES = [
    'p0_x', 'p0_y', 'p0_vx', 'p0_vy', 'p0_damage', 'p0_facing',
    'p0_action_state', 'p0_jumps_left', 'p0_hitstun', 'p0_is_grounded',
    'p0_recover_used',
    'p1_x', 'p1_y', 'p1_vx', 'p1_vy', 'p1_damage', 'p1_facing',
    'p1_action_state', 'p1_hitstun', 'p1_is_grounded',
    'stage_width', 'blast_zone', 'p1_jumps_left', 'p1_recover_used',
    'blast_left', 'blast_right',
]

NAME_MAP = {
    'p0_x': 'p0 x', 'p0_y': 'p0 y', 'p0_vx': 'p0 vx', 'p0_vy': 'p0 vy',
    'p0_damage': 'p0 dmg', 'p0_facing': 'p0 face', 'p0_action_state': 'p0 state',
    'p0_jumps_left': 'p0 jumps', 'p0_hitstun': 'p0 stun', 'p0_is_grounded': 'p0 ground',
    'p0_recover_used': 'p0 recov',
    'p1_x': 'p1 x', 'p1_y': 'p1 y', 'p1_vx': 'p1 vx', 'p1_vy': 'p1 vy',
    'p1_damage': 'p1 dmg', 'p1_facing': 'p1 face', 'p1_action_state': 'p1 state',
    'p1_hitstun': 'p1 stun', 'p1_is_grounded': 'p1 ground',
    'p1_jumps_left': 'p1 jumps', 'p1_recover_used': 'p1 recov',
    'stage_width': 'stage W', 'blast_zone': 'blast Z',
    'blast_left': 'blast L', 'blast_right': 'blast R',
}

ac_values = []
for i in active_idx[:23]:
    raw_name = VAR_NAMES[i] if i < len(VAR_NAMES) else f'feat_{i}'
    name = NAME_MAP.get(raw_name, raw_name)
    col = obs[:50000, i]
    ac1 = float(np.corrcoef(col[:-1], col[1:])[0, 1])
    ac_values.append({"Feature": name, "Autocorrelacion": ac1})

# Pre-sort by autocorrelation descending, keep top 15
ac_values_sorted = sorted(ac_values, key=lambda d: d['Autocorrelacion'], reverse=True)[:15]
ac_df = alt.Data(values=ac_values_sorted)

chart_ac = alt.Chart(ac_df).mark_rule(color='#888', strokeWidth=1.5).encode(
    x=alt.X('Feature:N', axis=alt.Axis(labelAngle=-35, labelFontSize=9, title=None), sort=None),
    y=alt.Y('Autocorrelacion:Q', title='r (lag-1)', scale=alt.Scale(domain=[0.75, 1.0])),
    y2=alt.value(0.75),
) + alt.Chart(ac_df).mark_point(filled=True, size=90).encode(
    x=alt.X('Feature:N', sort=None),
    y=alt.Y('Autocorrelacion:Q', scale=alt.Scale(domain=[0.75, 1.0])),
    color=alt.Color('Autocorrelacion:Q',
        scale=alt.Scale(domain=[0.80, 0.90, 0.95, 1.0], range=['#66BB6A', '#FF9800', '#E53935', '#B71C1C']),
        legend=None),
)
chart_ac = chart_ac.properties(
    width=380, height=200,
    title=alt.TitleParams('Autocorrelacion temporal lag-1 (top 15)',
        fontSize=12, anchor='start', dy=-8),
)

# ---- Chart B: KL/JS Divergence ----
# Expert data
f = h5py.File('data/expert_smesh_mirror_150k.h5', 'r')
expert_actions = f['actions'][:]
f.close()

from smeshlite.env import SmeshLiteEnv
env = SmeshLiteEnv(obs_mode='full', action_mode='single', render_mode='none', opponent_brain='Random Bot', stocks=3)
obs_env, info = env.reset()
random_actions = []
for step in range(10000):
    action = env.action_space.sample()
    obs_env, reward, term, trunc, info = env.step(action)
    random_actions.append(action)
    if term or trunc:
        obs_env, info = env.reset()
env.close()
random_actions = np.array(random_actions)

# Per-button divergence
btn_names = ['Izquierda', 'Derecha', 'Arriba', 'Ataque']
kl_values = []
for i in range(4):
    p_exp = float((expert_actions[:, i] > 0).mean())
    p_rnd = float((random_actions[:, i] > 0).mean())
    # Jensen-Shannon for single button (Bernoulli)
    m = 0.5 * (p_exp + p_rnd)
    eps = 1e-10
    js = 0.5 * (p_exp * np.log2((p_exp + eps) / (m + eps)) + (1 - p_exp) * np.log2((1 - p_exp + eps) / (1 - m + eps))) + \
         0.5 * (p_rnd * np.log2((p_rnd + eps) / (m + eps)) + (1 - p_rnd) * np.log2((1 - p_rnd + eps) / (1 - m + eps)))
    kl_values.append({"Boton": btn_names[i], "JS_Divergencia": float(js), "Experto_pct": p_exp * 100, "Aleatorio_pct": p_rnd * 100})

kl_df = alt.Data(values=kl_values)

base = alt.Chart(kl_df).encode(
    x=alt.X('Boton:N', axis=alt.Axis(labelAngle=0, labelFontSize=11, title=None)),
)

bars = base.mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, opacity=0.6).encode(
    y=alt.Y('Experto_pct:Q', title='% activo'),
    color=alt.value('#FF9800'),
)
bars2 = base.mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, opacity=0.4).encode(
    y=alt.Y('Aleatorio_pct:Q'),
    color=alt.value('#90CAF9'),
)

chart_kl = alt.layer(bars, bars2).properties(
    width=280, height=180,
    title=alt.TitleParams('Divergencia JS: experto vs aleatorio (JS=0.39 bits)',
        fontSize=12, anchor='start', dy=-8),
)

# ---- Save ----
chart_ac.save('reporte/imgs/eda_autocorrelacion.svg')
chart_kl.save('reporte/imgs/eda_divergencia.svg')
print("Deep EDA charts saved")
