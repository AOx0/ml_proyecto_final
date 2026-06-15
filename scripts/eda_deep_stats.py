"""Deep EDA: statistical tests for AGENTS.md compliance.

Tests: normality, temporal autocorrelation, multicollinearity,
condition number, stationarity, and diversity of expert segments.
"""
import h5py, numpy as np
from scipy import stats as st

VAR_NAMES = [
    'p0_x', 'p0_y', 'p0_vx', 'p0_vy', 'p0_damage', 'p0_facing',
    'p0_action_state', 'p0_jumps_left', 'p0_hitstun', 'p0_is_grounded',
    'p0_recover_used',
    'p1_x', 'p1_y', 'p1_vx', 'p1_vy', 'p1_damage', 'p1_facing',
    'p1_action_state', 'p1_hitstun', 'p1_is_grounded',
    'stage_width', 'blast_zone', 'p1_jumps_left', 'p1_recover_used',
    'blast_left', 'blast_right',
]

f = h5py.File('data/v2_mixed_mirror.h5', 'r')
obs = f['obs'][:]
std = obs.std(axis=0)
active_idx = np.where(std > 0.001)[0]
f.close()

N = 5000  # sample size for normality tests

# ---- 1. NORMALITY TESTS (Shapiro-Wilk) ----
print("=" * 60)
print("1. PRUEBAS DE NORMALIDAD (Shapiro-Wilk, n=5000)")
print("=" * 60)
non_normal = []
for i in active_idx[:23]:
    name = VAR_NAMES[i] if i < len(VAR_NAMES) else f'feat_{i}'
    col = obs[:N, i]
    _, p_sw = st.shapiro(col)
    is_normal = p_sw > 0.05
    if not is_normal:
        non_normal.append(name)
    tag = "NORMAL" if is_normal else "NO NORMAL"
    print(f"  [{i:2d}] {name:20s}: p={p_sw:.2e}  {tag}")

print(f"\nResumen: {len(non_normal)}/23 features NO normales, {23-len(non_normal)}/23 normales")
print(f"No normales: {non_normal}")

# ---- 2. TEMPORAL AUTOCORRELATION (lag-1) ----
print("\n" + "=" * 60)
print("2. AUTOCORRELACION TEMPORAL (lag-1)")
print("=" * 60)
high_autocorr = []
for i in active_idx[:23]:
    name = VAR_NAMES[i] if i < len(VAR_NAMES) else f'feat_{i}'
    col = obs[:50000, i]
    ac1 = float(np.corrcoef(col[:-1], col[1:])[0, 1])
    if abs(ac1) > 0.5:
        high_autocorr.append((name, ac1))
    print(f"  [{i:2d}] {name:20s}: lag-1 r={ac1:.3f}")

print(f"\nFeatures con autocorrelacion > 0.5: {len(high_autocorr)}/23")
for name, r in high_autocorr:
    print(f"  {name}: r={r:.3f}")

# ---- 3. WITHIN-PLAYER MULTICOLLINEARITY ----
print("\n" + "=" * 60)
print("3. MULTICOLINEALIDAD (correlaciones |r| > 0.5)")
print("=" * 60)
act_obs = obs[:, active_idx[:23]]
corr = np.corrcoef(act_obs, rowvar=False)
np.fill_diagonal(corr, 0)
high_pairs = []
for i in range(23):
    for j in range(i + 1, 23):
        if abs(corr[i, j]) > 0.5:
            a = active_idx[i]
            b = active_idx[j]
            na = VAR_NAMES[a] if a < len(VAR_NAMES) else f'feat_{a}'
            nb = VAR_NAMES[b] if b < len(VAR_NAMES) else f'feat_{b}'
            high_pairs.append((na, nb, float(corr[i, j])))
            print(f"  {na:20s} <-> {nb:20s}: r={corr[i,j]:.3f}")

print(f"\nPares con |r| > 0.5: {len(high_pairs)}")

# ---- 4. CONDITION NUMBER ----
print("\n" + "=" * 60)
print("4. NUMERO DE CONDICION (multicolinealidad global)")
print("=" * 60)
cond = float(np.linalg.cond(act_obs[:5000]))
print(f"  Numero de condicion: {cond:.1f}")
if cond > 30:
    print(f"  > 30: multicolinealidad severa")
elif cond > 10:
    print(f"  > 10: multicolinealidad moderada")
else:
    print(f"  < 10: multicolinealidad baja")

# ---- 5. STATIONARITY (KS test first vs second half) ----
print("\n" + "=" * 60)
print("5. ESTACIONARIEDAD (KS test, primer vs segundo tercio)")
print("=" * 60)
f = h5py.File('data/v2_mixed_mirror.h5', 'r')
ep_lens = f['episode_lengths'][:]
obs_full = f['obs'][:]
f.close()

n_ep = len(ep_lens)
mid = n_ep // 2
offset1 = int(sum(ep_lens[:mid]))
obs_first = obs_full[:offset1]
offset2_end = offset1 + int(sum(ep_lens[mid:mid * 2])) if mid * 2 < len(ep_lens) else len(obs_full)
obs_second = obs_full[offset1:offset2_end]

key_idx = [0, 1, 2, 3, 4, 5, 6, 8, 9, 11, 12, 16]
for i in key_idx:
    name = VAR_NAMES[i] if i < len(VAR_NAMES) else f'feat_{i}'
    col1 = obs_first[:20000, i]
    col2 = obs_second[:20000, i]
    _, p_ks = st.ks_2samp(col1, col2)
    stationary = p_ks > 0.05
    tag = "ESTACIONARIA" if stationary else "NO ESTACIONARIA"
    print(f"  {name:20s}: p={p_ks:.2e}  {tag}")

# ---- 6. EXPERT DATA DIVERSITY (action entropy per segment) ----
print("\n" + "=" * 60)
print("6. DIVERSIDAD DE DATOS EXPERTO (entropia de acciones)")
print("=" * 60)
f = h5py.File('data/expert_smesh_mirror_150k.h5', 'r')
expert_actions = f['actions'][:]
f.close()

# Compute action entropy in sliding windows of 32 frames
window = 32
n_segments = len(expert_actions) // window
entropies = []
for seg in range(n_segments):
    segment = expert_actions[seg * window:(seg + 1) * window]
    # Count unique action combos
    unique, counts = np.unique(segment, axis=0, return_counts=True)
    probs = counts / counts.sum()
    entropy = -float(np.sum(probs * np.log2(probs + 1e-10)))
    entropies.append(entropy)

entropies = np.array(entropies)
print(f"  Segmentos analizados: {n_segments} (ventana={window} frames)")
print(f"  Entropia media: {entropies.mean():.2f} bits")
print(f"  Entropia std: {entropies.std():.2f}")
print(f"  Segmentos con entropia < 1 bit (repetitivos): {(entropies < 1.0).sum()}/{n_segments} ({(entropies < 1.0).mean()*100:.1f}%)")
print(f"  Segmentos con entropia > 3 bits (diversos): {(entropies > 3.0).sum()}/{n_segments} ({(entropies > 3.0).mean()*100:.1f}%)")
print(f"  Mediana: {float(np.median(entropies)):.2f}")

# ---- 7. KL DIVERGENCE: expert vs random action distribution ----
print("\n" + "=" * 60)
print("7. DIVERGENCIA KL: experto vs aleatorio")
print("=" * 60)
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

# Action combo distributions
def combo_dist(actions):
    combos, counts = np.unique(actions, axis=0, return_counts=True)
    dist = np.zeros(16)
    for c, cnt in zip(combos, counts):
        idx = int(c[0] * 8 + c[1] * 4 + c[2] * 2 + c[3])
        dist[idx] = cnt
    return dist / dist.sum()

p_expert = combo_dist(expert_actions)
p_random = combo_dist(random_actions)

# KL divergence with smoothing
eps = 1e-8
kl = float(np.sum(p_expert * np.log2((p_expert + eps) / (p_random + eps))))
print(f"  KL(experto || aleatorio) = {kl:.2f} bits")
print(f"  (0 = distribuciones idénticas, > 2 = muy diferentes)")

# Jensen-Shannon divergence (symmetric)
m = 0.5 * (p_expert + p_random)
js = 0.5 * float(np.sum(p_expert * np.log2((p_expert + eps) / (m + eps)))) + \
     0.5 * float(np.sum(p_random * np.log2((p_random + eps) / (m + eps))))
print(f"  JS(experto, aleatorio) = {js:.2f} bits")
