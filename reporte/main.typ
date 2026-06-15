#import "template.typ": *
#import "@preview/tablex:0.0.6": tablex, cellx
#set text(lang:"es", region: "mx", size: 12pt,)

#show: project.with(
  title: "Reinforcement Learning para Juegos de Combate\nAprendizaje Máquina II",
  authors: (
    (name: "Javier André Soto Hernández", email: "0237568@up.edu.mx"),
    (name: "Josué Jyaru Hernández Carmona", email: "0246759@up.edu.mx"),
    (name: "Daniel Alejandro Osornio López", email: "0244685@up.edu.mx"),
    (name: "Edgar Daniel Chacón Amaro", email: "0213679@up.edu.mx"),
  ),
  date: "15 Junio, 2026",
)

#let grayc = gray.lighten(90%)
#let hc(body) = table.cell(fill: grayc, body)

#show figure: f => if f.kind == "EA" {
  align(left, raw("EA" + f.counter.display(f.numbering)))
} else if f.kind == "Indicio" {
  align(left, [== *Indicio #f.counter.display(f.numbering)*])
} else {
  f
}

#let grid2(cols: auto, ..body) = grid(
  columns: cols,
  column-gutter: 1em,
  ..body
)

#show heading: it => {
  if it.level == 1 {
    pagebreak(weak: true)
    it
  } else {
    it
  }
}

#show raw.where(block: true): it => box(
  fill: grayc,
  inset: 1em,
  radius: 5pt,
  width: 100%,
  it
)

#show raw.where(block: false): it => box(
  fill: grayc,
  radius: 5pt,
  it
)

#let E = figure([], kind: "EA", supplement: [Artefacto], gap: 0em, outlined: false, placement: none)
#let I = figure([], kind: "Indicio", supplement: [Indicio], gap: 0em, outlined: false, placement: none)

= Descripción del Problema

La automatización de agentes artificiales en videojuegos competitivos representa un área de investigación activa con implicaciones tanto técnicas como de experiencia de usuario. En géneros como los juegos de pelea o los battle royale — ejemplificados por títulos como *Super Smash Bros.* o *Fortnite* — la integración de bots inteligentes cumple una función dual: reducir los tiempos de emparejamiento (matchmaking) y ofrecer oponentes adaptativos que escalen al nivel de habilidad del jugador.

La ausencia de esta capacidad tiene consecuencias medibles: *Splatoon 3*, que prescinde completamente de bots en sus lobbies en línea, ha recibido críticas recurrentes por sus frecuentes errores de conexión; mientras que en *Super Smash Bros.*, los jugadores de alto nivel carecen de agentes artificiales que repliquen la exigencia técnica del juego competitivo en torneos.

== Descripción del Entorno

*Ultra Mega Smesh* es un juego de plataforma web con referencias explícitas a Super Smash Bros., diseñado originalmente con fines educativos. Su mecánica simplificada — cuatro botones de acción y cinco ataques disponibles, frente a los más de dieciséis ataques por personaje del título original — lo convierte en un entorno controlado e idóneo para experimentación.

Con el objetivo de facilitar su aplicación en aprendizaje automático, se desarrolló un port en Python que abstrae las físicas y comportamientos centrales del juego web, exponiéndolos a través de una interfaz compatible con Gymnasium. Este entorno permite iterar y entrenar modelos de forma eficiente sin la sobrecarga computacional ni la complejidad de acceso que implicaría trabajar directamente sobre el juego original.

Uno de los desafíos centrales durante el desarrollo del juego fue la creación de un agente capaz de reaccionar y adaptarse al estilo de juego del jugador humano, con el fin de ofrecer una dificultad progresiva y genuinamente desafiante. En este contexto, el presente trabajo propone el entrenamiento de un agente mediante aprendizaje por refuerzo (reinforcement learning) sobre el entorno virtualizado de SmeshLite, con el objetivo de superar el desempeño del agente algorítmico actualmente implementado en el proyecto.

== Descripción de Variables

El espacio de observación del entorno consiste en 53 dimensiones continuas que describen el estado completo del juego:

#block(
  radius: 5pt,
  clip: true,
  stroke: white,
  table(
    align: left,
    stroke: white,
    fill: grayc.lighten(50%),
    columns: (3fr, 1fr, 5fr),
    table.header(hc[Variable], hc[Tipo], hc[Descripción]),
    [p0_x, p0_y], [`float`], [Posición del agente (P0) en el escenario],
    [p0_vx, p0_vy], [`float`], [Velocidad del agente],
    [p0_damage], [`float`], [Porcentaje de daño acumulado (0-300%)],
    [p0_facing], [`int`], [Dirección hacia la que mira el agente (1 o -1)],
    [p0_action_state], [`int`], [Estado de acción (idle, running, attacking, etc.)],
    [p0_jumps_left], [`int`], [Saltos restantes],
    [p0_hitstun], [`float`], [Frames restantes de hitstun],
    [p0_is_grounded], [`bool`], [Si el agente está en el suelo],
    [p0_recover_used], [`bool`], [Si el recovery aéreo ya fue usado],
    [p1_x, p1_y], [`float`], [Posición del oponente (P1)],
    [p1_vx, p1_vy], [`float`], [Velocidad del oponente],
    [p1_damage], [`float`], [Porcentaje de daño del oponente],
    [p1_facing], [`int`], [Dirección del oponente],
    [p1_action_state], [`int`], [Estado de acción del oponente],
    [p1_hitstun], [`float`], [Frames de hitstun del oponente],
    [p1_is_grounded], [`bool`], [Si el oponente está en el suelo],
    [stage_width], [`float`], [Ancho del escenario],
    [blast_zone], [`float`], [Límite de eliminación vertical],
  )
)

El espacio de acción es discreto con 4 acciones binarias (izquierda, derecha, arriba, ataque), generando $2^4 = 16$ acciones posibles por paso.

== Variable Objetivo

El objetivo es maximizar la recompensa acumulada, compuesta por señales densas de recompensa que incluyen: daño infligido, knockouts (KO), muertes, aproximación al oponente, proximidad, recompensa de ataque, penalización por tiempo, penalización por no hacer daño, urgencia, presión de borde, combos, presión de hitstun, penalización por fuera del escenario y ataque aéreo.

El criterio final de evaluación es el porcentaje de victorias (_win rate_) contra los agentes de referencia en partidas de 1 y 3 _stocks_.

== Tipo de Problema

Este es un problema de _reinforcement learning_ (RL) en un entorno competitivo de dos jugadores. El agente debe aprender una política $pi(a | s)$ que mapee observaciones continuas a acciones discretas, optimizando la recompensa acumulada a lo largo de episodios de combate.

= Agentes de Referencia

Para validar la capacidad de combate del entorno, se definen dos agentes auxiliares con políticas simples que actúan como puntos de referencia mínimos:

- *Política Aleatoria (`random_bot`)* — ejecuta acciones aleatorias en cada paso, representando el piso absoluto de desempeño.
- *Política Simplificada (`chaser_bot`)* — persigue al oponente sin lógica de combate elaborada, representando un comportamiento reactivo básico.

La comparación contra estos agentes permite verificar que el entorno recompensa el combate estructurado sobre el comportamiento trivial, estableciendo un piso de referencia para los modelos evaluados.

= Baseline (`Smesh_Bot`)

El juego original incorpora un agente algorítmico denominado `SmeshBot`, un _port_ directo de la IA del juego web original (Ultra Mega Smesh). Su arquitectura es una máquina de estados con bloqueos (_blocking-loop state machine_) que alterna entre cuatro comportamientos principales: persecución, ataque/carga, reacción defensiva y recuperación de caída. Todo su comportamiento emerge de reglas programáticas explícitas, sin ningún componente de aprendizaje.

== Arquitectura del Smesh_Bot

El bot opera en un ciclo de decisión por _frame_ con la siguiente lógica jerárquica:

#block(
  radius: 5pt,
  clip: true,
  stroke: white,
  table(
    align: left,
    stroke: white,
    fill: grayc.lighten(50%),
    columns: (2fr, 5fr),
    table.header(hc[Módulo], hc[Descripción]),
    [_React_], [Red de seguridad: retiro ante oponente invulnerable (respawn) o recuperación de caída (up+attack cuando $v_("y") < -2$ y no hay plataforma abajo)],
    [_Pursue_], [Persecución con offset predictivo: camina hacia $x_("opp") + "offset" times "facing"$ con offset re-roll cada _patience_ frames. Usa RaycastSensors para detectar bordes y saltar gaps],
    [_Attack_], [Ataque rápido aéreo cuando $abs("dx"), abs("dy") < 0.6 times "aggr_dist"$],
    [_Charge Attack_], [Carga de ataque: selecciona target de carga (75% si daño del oponente > `ko_hunger`, 50% si no), mantiene carga mientras producto punto $>= 0.5$, libera en _sweetspot_ auto-calibrado],
  )
)

== Hiperparámetros

El bot expone 10 hiperparámetros que controlan su comportamiento de combate:

#block(
  radius: 5pt,
  clip: true,
  stroke: white,
  table(
    align: left,
    stroke: white,
    fill: grayc.lighten(50%),
    columns: (3fr, 1fr, 4fr),
    table.header(hc[Hiperparámetro], hc[Default], hc[Función]),
    [aggressiveness_distance], [150.0], [Distancia para decidir atacar (px)],
    [attack_frequency], [0.80], [Probabilidad de atacar cuando en rango],
    [jump_frequency], [0.50], [Probabilidad de saltar por frame],
    [ko_hunger], [40.0], [Daño del oponente para preferir carga al 75%],
    [likes_charging_up_to], [50.0], [Target de carga por defecto (%)],
    [patience_frames], [90], [Frames entre re-rolls del offset predictivo],
    [attack_cooldown_frames], [25], [Frames de espera entre ataques],
    [groundpoint_exclusion_zone], [60.0], [Distancia del raycast para detectar bordes],
    [max_target_x_offset], [250.0], [Amplitud del jitter predictivo de persecución],
    [barrier_reaction_threshold], [200.0], [Distancia al borde para evitar caer; umbral de recuperación],
  )
)

== Mecanismo de Auto-calibración

Un aspecto notable del `SmeshBot` es su sistema de _sweetspots_ auto-calibrados: cuando libera un ataque cargado, el bot observa durante 10 frames si el daño del oponente aumentó. Si el ataque conectó, actualiza la distancia óptima para ese número de ataque como el promedio entre el valor previo y la distancia observada. Esto le permite ajustar progresivamente el rango de sus ataques sin aprendizaje explícito.

== Limitaciones Estructurales

A pesar de su sofisticación relativa, el agente presenta limitaciones fundamentales derivadas de su naturaleza algorítmica:

- *Rigidez contextual*: el bot asume invariablemente que su ataque aéreo ascendente (up+attack) corresponde a una acción de recuperación, sin considerar el contexto ofensivo. No puede decidir _edge-guarding_ ofensivo.
- *Barrier Reaction Threshold = 200.0*: el bot se niega a acercarse a más de 200px del borde del escenario. Esto implica que durante el 99.7% de los frames de _edge-guarding_ (oponente fuera del escenario), el bot permanece en el centro ($x approx 0$), nunca persiguiendo al oponente al borde.
- *Sin adaptación a largo plazo*: los _sweetspots_ son la única forma de aprendizaje, y solo ajustan distancias de ataque, no estrategia.

Estas limitaciones hacen que, incluso con sus hiperparámetros calibrados para la dificultad máxima, el agente no constituya un desafío significativo para un jugador experimentado. Además, como fuente de datos de experto para clonación de comportamiento, sus deficiencias en _edge-guarding_ se transfieren directamente al modelo entrenado (sección de Interpretabilidad).

= Arquitectura del Modelo

La arquitectura propuesta sigue el paradigma _pretrain-then-finetune_ inspirado en V-JEPA 2-AC, donde un codificador JEPA se preentrena con aprendizaje autosupervisado y luego se congela para entrenar una política de acción sobre sus representaciones latentes.

== JEPA: Joint-Embedding Predictive Architecture

El componente central del sistema es `SmeshJEPA`, una adaptación de la arquitectura JEPA (LeCun, 2023) a datos de baja dimensionalidad. A diferencia de las implementaciones originales orientadas a imágenes, nuestra variante opera directamente sobre las 53 dimensiones de observación del entorno.

El modelo consta de los siguientes componentes:

#block(
  radius: 5pt,
  clip: true,
  stroke: white,
  table(
    align: left,
    stroke: white,
    fill: grayc.lighten(50%),
    columns: (2fr, 1fr, 4fr),
    table.header(hc[Componente], hc[Params], hc[Descripción]),
    [SmeshEncoder], [3,312], [Codificador MLP/GRU: obs $->$ $z$ (dim latente = 16)],
    [SmeshTargetEncoder], [3,312], [Codificador objetivo con actualización EMA ($tau = 0.996$)],
    [SmeshPredictor], [--], [Predictor: $(z_t, a_t) -> z_{t+1}$ (dinámica latente)],
    [AuxiliaryHead], [4,420], [Predicción de acciones P0 desde $z$ (anclaje anti-colapso)],
    [OpponentHead], [--], [Predicción de acciones P1 binarias desde $z$ (84% exactitud)],
    [VICRegLoss], [--], [Regularización varianza-invarianza-covarianza anti-colapso],
  )
)

El modelo total tiene aproximadamente 47,264 parámetros, lo que permite inferencia en tiempo real en CPU.

=== C-JEPA: Enmascaramiento a Nivel de Objeto

Siguiendo la arquitectura C-JEPA (Nam/LeCun, ICML 2026), el vector latente $z$ se divide en $z_("self") + z_("opp")$, y durante el preentrenamiento se enmascara aleatoriamente uno de los dos componentes. Esto fuerza al predictor a razonar contrafactualmente sobre las interacciones entre jugadores.

=== TD-JEPA: Predictor Condicionado por Política

El predictor extendido TD-JEPA (Bagatella et al., ICLR 2026) incorpora un `opp_encoder` que codifica el estilo del oponente: $T(z, a, z_("opp")) -> z'$. Esto permite modelar dinámicas específicas por oponente en el espacio latente.

== Clonación de Comportamiento (BC)

Sobre el codificador JEPA congelado se entrena una cabeza de política (`PolicyHead`) con 4 Bernoullis independientes (uno por botón). El modelo `JEPABCPolicy` soporta descongelamiento parcial del codificador (_unfreeze_last_n_) con tasas de aprendizaje diferenciales.

Resultados de BC con codificador congelado:

#block(
  radius: 5pt,
  clip: true,
  stroke: white,
  table(
    align: left,
    stroke: white,
    fill: grayc.lighten(50%),
    columns: (2fr, 1fr, 1fr, 1fr, 1fr),
    table.header(hc[Modelo], hc[Params], hc[vs Random], hc[vs Smesh], hc[vs Smesh (3s)]),
    [DirectBC MLP], [23,940], [95%], [0%], [0%],
    [DirectBC GRU], [82,948], [--], [--], [--],
    [JEPA+Aux+BC], [--], [97%], [6%], [6%],
  )
)

== A2C: Advantage Actor-Critic

El entrenamiento online utiliza A2C con Generalized Advantage Estimation (GAE). La clave del éxito fue un proceso iterativo de _warm-start_ progresivo, donde cada iteración del agente se inicializa desde el mejor checkpoint de la iteración anterior, incorporando gradualmente más oponentes y técnicas de regularización.

=== Warm-Start Progresivo

La evolución del agente A2C sigue una cadena de warm-starts donde cada fase aborda una debilidad del agente anterior:

#block(
  radius: 5pt,
  clip: true,
  stroke: white,
  table(
    align: left,
    stroke: white,
    fill: grayc.lighten(50%),
    columns: (2fr, 3fr, 2fr),
    table.header(hc[Fase], hc[Descripción], hc[Checkpoint]),
    [1. BC base], [Clonación de comportamiento sobre codificador JEPA congelado], [`jepa_aux_bc_frozen.pt`],
    [2. A2C Smesh-only], [A2C contra Smesh Bot; win rate 92% en 3-stock], [`jepa_aux_bc_frozen.pt`],
    [3. A2C aerial], [Warm-start; añade ataque aéreo + self-play. Supera Smesh y QTable-RR pero no QTable-Smesh], [`online_a2c_aerial/best.pt`],
    [4. A2C aerial+qsmesh], [Añade QTable-Smesh al roster. Vence QTable-Smesh parcialmente (50% 3-stock con BC_reg)], [`online_a2c_aerial_qsmesh/best.pt`],
    [5. A2C all5], [Expone a 5 oponentes simultáneamente. Parcial: 23% vs QTable-RR, 3% vs QTable-Smesh en 3-stock], [`aerial_all5_50/best.pt`],
    [6. A2C + BC_reg], [Añade BC regularización ($lambda = 0.5$) en datos mirror-augmented de SmeshBot. QTable-RR 100%, QTable-Smesh 50%], [`aerial_bc_reg/best.pt`],
    [7. Curriculum+BC_reg], [Curriculum secuencial (Random $->$ Chaser $->$ Smesh $->$ QTable-RR $->$ QTable-Smesh). 100% vs todos en 3-stock], [`best_all_opp.pt`],
  )
)

=== Resultados por Fase (3-Stock)

La siguiente tabla muestra el win rate de cada fase contra todos los oponentes en partidas de 3 stocks:

#block(
  radius: 5pt,
  clip: true,
  stroke: white,
  table(
    align: left,
    stroke: white,
    fill: grayc.lighten(50%),
    columns: (3fr, 1fr, 1fr, 1fr, 1fr, 1fr),
    table.header(hc[Agente], hc[Random], hc[Chaser], hc[Smesh], hc[QT-RR], hc[QT-Smesh]),
    [JEPA+Aux+BC (fase 1)], [--], [--], [6%], [0%], [0%],
    [A2C Smesh-only (fase 2)], [--], [--], [82%], [0%], [0%],
    [A2C aerial warm-start], [100%], [100%], [93%], [100%], [0%],
    [A2C aerial+qsmesh], [100%], [100%], [90%], [100%], [0%],
    [A2C all5], [100%], [100%], [97%], [23%], [3%],
    [A2C + BC_reg], [100%], [100%], [83%], [100%], [50%],
    [*Curriculum+BC_reg*], [*100%*], [*100%*], [*96%*], [*100%*], [*100%*],
  )
)

_Análisis de la progresión_:

- *Fase 1 $->$ 2*: El BC solo logra 6% vs Smesh Bot; A2C contra Smesh Bot eleva a 82%. El salto de offline a online es la mejora más grande.
- *Fase 2 $->$ 3*: Warm-start desde el checkpoint de Smesh-only añade capacidad contra QTable-RR (0% $->$ 100%), pero QTable-Smesh sigue imbatible (0%).
- *Fase 3 $->$ 4*: Incorporar QTable-Smesh al entrenamiento no es suficiente para vencerlo en 3-stock (0%), indicando que entrenar contra un Q-Table bot no implica poder ganarle.
- *Fase 4 $->$ 5*: Entrenamiento con 5 oponentes simultáneos produce un agente más general pero sin dominar a los Q-Table bots en 3-stock (23% y 3%).
- *Fase 5 $->$ 6*: BC regularización estabiliza el aprendizaje: QTable-RR sube a 100% y QTable-Smesh sube a 50%. La BC reg previene que el agente olvide comportamientos de SmeshBot experto.
- *Fase 6 $->$ 7*: Curriculum secuencial (uno a la vez) en lugar de simultáneo permite al agente dominar cada oponente antes de avanzar al siguiente. QTable-Smesh sube de 50% a 100%. Este es el único cambio que completa la conquista.

=== Configuración Final

La configuración del agente campeón combina:

- *Codificador congelado* (paradigma V-JEPA 2-AC)
- *Curriculum de oponentes*: Random $->$ Chaser $->$ Smesh $->$ QTable-RR $->$ QTable-Smesh
- *BC regularización selectiva* ($lambda = 0.5$) con _down-weight_ de frames de _edge-guard_
- *Datos mirror-augmented* de SmeshBot
- _Recompensas anti-stall_: urgencia, penalización por no daño, ataque aéreo

Parámetros del agente: 36,100. Checkpoint: `best_all_opp.pt`.

= Q-Tables

Como segundo modelo de referencia —y primer agente con aprendizaje— se implementó un agente basado en Q-learning tabular puro (`QTableBot`). A diferencia del `SmeshBot`, que opera con reglas programáticas explícitas, el `QTableBot` aprende su política enteramente desde la experiencia, un _tick_ a la vez, sin ninguna lógica de persecución, carga o recuperación _hardcodeada_.

== Arquitectura del Q-Table Bot

El agente discretiza el espacio de observación continuo en 504 estados y selecciona entre 8 acciones posibles:

#block(
  radius: 5pt,
  clip: true,
  stroke: white,
  table(
    align: left,
    stroke: white,
    fill: grayc.lighten(50%),
    columns: (3fr, 1fr, 1fr, 5fr),
    table.header(hc[Dimensión], hc[Bins], hc[Valores], hc[Descripción]),
    [dx bin], [7], [$(-inf, ..., +inf)$], [Offset horizontal al oponente],
    [dy bin], [3], [$(-inf, ..., +inf)$], [Offset vertical al oponente],
    [in_air], [2], [(0, 1)], [Agente en el aire],
    [opp_threat], [2], [(0, 1)], [Oponente en estado ATTACK/SMASH/CHARGING],
    [edge_zone], [3], [(0, 1, 2)], [Borde izquierdo / centro / borde derecho (margen 80px)],
    [hitstun], [2], [(0, 1)], [Agente en hitstun],
  )
)

Espacio de estados: $7 x 3 x 2 x 2 x 3 x 2 = 504$ estados.

Espacio de acciones (8 acciones, combinaciones válidas de {izquierda, derecha, arriba, ataque}):

#block(
  radius: 5pt,
  clip: true,
  stroke: white,
  table(
    align: left,
    stroke: white,
    fill: grayc.lighten(50%),
    columns: (1fr, 2fr, 1fr, 2fr),
    table.header(hc[ID], hc[Acción], hc[ID], hc[Acción]),
    [0], [NONE], [4], [ATTACK],
    [1], [LEFT], [5], [LEFT + ATTACK],
    [2], [RIGHT], [6], [RIGHT + ATTACK],
    [3], [UP], [7], [UP + ATTACK],
  )
)

Se excluyen combinaciones inválidas (left+right, left+up/right+up) para mantener 8 acciones en vez de las 16 teóricamente posibles del espacio binario completo.

== Algoritmo de Entrenamiento

El Q-learning tabular sigue la regla de actualización estándar:

$ Q(s, a) += alpha (r + gamma max_(a') Q(s', a') - Q(s, a)) $

con actualización _online_ cada _tick_, usando la transición del frame anterior como experiencia. Los hiperparámetros del agente son:

#block(
  radius: 5pt,
  clip: true,
  stroke: white,
  table(
    align: left,
    stroke: white,
    fill: grayc.lighten(50%),
    columns: (2fr, 1fr, 5fr),
    table.header(hc[Parámetro], hc[Valor], hc[Descripción]),
    [$alpha$], [0.1], [Tasa de aprendizaje],
    [$gamma$], [0.95], [Factor de descuento],
    [$epsilon$], [0.2], [Probabilidad de exploración ($epsilon$-greedy)],
    [dmg_scale], [0.01], [Peso del daño infligido en la recompensa],
    [ko_reward], [1.0], [Recompensa por KO del oponente],
    [death_penalty], [1.0], [Penalización por perder un stock],
    [time_penalty], [0.0], [Penalización por tick (desactivada por defecto)],
  )
)

La recompensa se calcula incrementalmente cada _tick_ a partir de la diferencia de daño y stocks entre frames consecutivos, replicando la función de recompensa del entorno SmeshLiteEnv.

== Persistencia y Evaluación

La tabla Q persiste entre partidas: una misma instancia de `QTableBot` se reutiliza a lo largo de múltiples enfrentamientos, acumulando experiencia progresivamente. Las tablas entrenadas se serializan como JSON para inspección y reutilización.

== QTableStateOracle

El mapeo de observaciones continuas a estados discretos se expone a través de `QTableStateOracle`, que permite a otros agentes identificar estados explotables o no cubiertos en la tabla Q del oponente. Esto habilita dos capacidades:

- *Inferencia de sesgos*: el agente puede detectar que el oponente Q-Table tiene acciones subóptimas en ciertos estados (ej. nunca ataca en edge_zone=2) y explotarlos.
- *Mirror augmentation*: la función `obs_to_qtable_state_opponent` invierte las coordenadas ($x -> -x$, `facing` -> -`facing`, izquierda <-> derecha), doblando los datos de entrenamiento efectivos para clonación de comportamiento.

== Resultados

El `QTableBot` entrenado supera consistentemente al `SmeshBot` algorítmico (100% de victorias), lo que lo convierte en un oponente de evaluación más exigente. Dos variantes se usan como evaluación:

- *QTable-RR*: entrenado contra Random Bot, con tabla Q explotable.
- *QTable-Smesh*: entrenado contra Smesh Bot, con tabla Q más robusta.

Resultados de A2C vs QTableBot antes y después de curriculum:

#block(
  radius: 5pt,
  clip: true,
  stroke: white,
  table(
    align: left,
    stroke: white,
    fill: grayc.lighten(50%),
    columns: (2fr, 1fr, 1fr),
    table.header(hc[Oponente], hc[A2C (sin curriculum)], hc[A2C (con curriculum)]),
    [Smesh Bot], [74%], [88%],
    [QTable-RR], [0%], [100%],
    [QTable-Smesh], [0%], [100%],
  )
)

= Planificación Latente (MPC)

Se implementó planificación por modelo predictivo en el espacio latente (CEM y gradient-based Dream-MPC), utilizando el `SmeshPredictor` para hacer _rollouts_ y `RewardHead`/`ValueHeadLatent` para evaluar secuencias de acción.

== Resultados MPC

#block(
  radius: 5pt,
  clip: true,
  stroke: white,
  table(
    align: left,
    stroke: white,
    fill: grayc.lighten(50%),
    columns: (2fr, 1fr, 1fr, 1fr),
    table.header(hc[Configuración], hc[vs Random], hc[vs Smesh], hc[vs Smesh (3s)]),
    [MPC H=3 (CEM)], [90%], [70%], [5%],
    [MPC H=5 (CEM)], [60%], [60%], [--],
    [MPC H=3 + OppHead], [--], [20%], [--],
    [MPC H=5 + OppHead], [--], [40%], [--],
    [A2C (referencia)], [100%], [82%], [92%],
  )
)

=== Análisis

- El MPC solo (70% vs Smesh Bot) supera al BC solo (37%) sin entrenamiento online.
- La cabeza de oponente (_OpponentHead_) ayuda con horizonte $H >= 5$ pero perjudica con $H=3$: los errores de predicción (16%) corrompen el _rollout_ más de lo que ayuda la información del oponente a cortos horizontes.
- El MPC basado en gradientes (_Dream-MPC_) es 10x más lento que CEM en CPU, con señal de gradiente débil a través de 3 pasos del predictor.
- A2C sigue siendo superior para estrategia a largo plazo (92% 3-stock vs 5% MPC).

= Optimización de Hiperparámetros

La búsqueda de hiperparámetros se realizó de forma iterativa, combinando exploración manual y evaluación sistemática. Los principales hiperparámetros ajustados fueron:

== Estrategia de Búsqueda

Se utilizó una combinación de búsqueda manual guiada y evaluación empírica con 50 partidas por configuración. Dada la naturaleza secuencial del entrenamiento RL (cada iteración depende de la anterior), la validación cruzada tradicional no es aplicable; en su lugar, se evaluó cada configuración con partidas contra todos los oponentes.

== Hiperparámetros Ajustados

#block(
  radius: 5pt,
  clip: true,
  stroke: white,
  table(
    align: left,
    stroke: white,
    fill: grayc.lighten(50%),
    columns: (2fr, 2fr, 1fr, 3fr),
    table.header(hc[Hiperparámetro], hc[Valores Explorados], hc[Óptimo], hc[Justificación]),
    [Encoder LR], [1e-4, 3e-5, 1e-5], [3e-5], [LR alto destruye representaciones JEPA; bajo es estable],
    [Policy LR], [1e-4, 3e-4, 1e-3], [3e-4], [Equilibrio entre convergencia y estabilidad],
    [BC reg weight ($lambda$)], [0.0, 0.1, 0.3, 0.5, 0.7, 1.0], [0.5], [Previene olvido catastrófico sin limitar A2C],
    [Entropy coeff], [0.0, 0.01, 0.02, 0.05], [0.02], [Exploración suficiente sin destruir política],
    [Training iters], [10, 20, 30, 40, 60, 100], [30], [Más de 40 causa sobreajuste y colapso],
    [Encoder freeze], [frozen, unfrozen], [frozen], [Congelar preserva representaciones; descongelar reduce pico],
    [Curriculum order], [Smesh-first, Random-first, 5-opp], [5-opp], [Order Random->Chaser->Smesh->QTable-RR->QTable-Smesh],
    [A2C gamma ($gamma$)], [0.95, 0.99, 0.995], [0.99], [Descuento estándar para episodios cortos],
  )
)

== Overfitting

Se observó sobreajuste significativo después de ~40 iteraciones de A2C con codificador congelado: la política alcanza 100% en evaluaciones de 10 partidas (alta varianza) pero decae a 35% en evaluación de 50 partidas. La configuración óptima de 30 iteraciones evita este problema manteniendo 82% estable en evaluaciones extensas.

Con codificador descongelado (_joint_), el sobreajuste es menor pero el pico de rendimiento también baja (70% vs 82%), lo que confirma el paradigma V-JEPA 2-AC: congelar el codificador y entrenar solo los parámetros nuevos.

= Interpretabilidad

== Importancia de Características

Las características derivadas de combate (`FightingFeatures`) añaden 9 dimensiones al espacio de observación. Las más relevantes para la política aprendida son:

#block(
  radius: 5pt,
  clip: true,
  stroke: white,
  table(
    align: left,
    stroke: white,
    fill: grayc.lighten(50%),
    columns: (2fr, 1fr, 4fr),
    table.header(hc[Característica], hc[Importancia], hc[Interpretación]),
    [dx_facing], [Alta], [Distancia al oponente en dirección que mira; crítica para alcance de ataque],
    [opp_threat], [Alta], [Indica si el oponente está atacando; determina decisión defensa vs ataque],
    [edge_left / edge_right], [Media], [Distancia al borde del escenario; relevante para edge-guarding],
    [dvx, dvy], [Media], [Velocidad relativa; anticipa movimiento del oponente],
    [self_hitstun], [Baja], [Vulnerabilidad propia; menos informativo que opp_threat],
  )
)

== Análisis de Errores por Segmento

El análisis detallado de las derrotas (14% contra Smesh Bot en 100 partidas) revela que:

- *Todas las derrotas son por timeout*, no por KO directo.
- En el 71% de las derrotas (10/14), el agente no consigue ningún KO (0 KOs).
- El agente inflige entre 150-210% de daño pero no convierte en KO.
- *Patrón*: Smesh Bot se recupera desde fuera del escenario, y el agente falla el _edge-guarding_.

*Causa raíz*: Los datos de BC experto (SmeshBot) contienen 0.3% de frames cerca del borde durante edge-guarding. El experto se queda al centro del escenario (x=0) en 99.7% de estos frames. La BC regularización con estos datos enseña pasividad central durante edge-guarding, no persecución agresiva.

= Comparación de Modelos

Se evaluaron todos los agentes contra todos los oponentes en partidas de 3 stocks y 50 encuentros. Las tablas a continuación reportan win rate (%) como P0 contra cada oponente como P1.

#block(
  radius: 5pt,
  clip: true,
  stroke: white,
  table(
    align: left,
    stroke: white,
    fill: grayc.lighten(50%),
    columns: (2fr, 1fr, 1fr, 1fr, 1fr, 1fr),
    table.header(hc[Agente (P0)], hc[Random], hc[Chaser], hc[Smesh], hc[QTable-RR], hc[QTable-Smesh]),
    [Smesh Bot], [100%], [100%], [--], [2%], [0%],
    [QTable-RR], [100%], [100%], [100%], [--], [100%],
    [QTable-Smesh], [100%], [100%], [100%], [0%], [--],
    [Direct BC (MLP)], [--], [--], [0%], [0%], [0%],
    [JEPA+Aux+BC], [--], [--], [6%], [0%], [0%],
    [A2C aerial warm-start], [100%], [100%], [93%], [100%], [0%],
    [A2C aerial+qsmesh], [100%], [100%], [90%], [100%], [0%],
    [A2C all5], [100%], [100%], [97%], [23%], [3%],
    [A2C + BC_reg], [100%], [100%], [83%], [100%], [50%],
    [*Curriculum+BC_reg*], [*100%*], [*100%*], [*96%*], [*100%*], [*100%*],
  )
)

_Leyenda_: `--` indica combate espejo (mismo agente vs sí mismo). 50 partidas por celda.

=== Composición de Victorias por Stocks Restantes

El win rate por sí solo oculta la _calidad_ de las victorias: un agente que gana con 3 stocks restantes domina al oponente, mientras que uno que gana con solo 1 stock restante sobrevivió por poco (_comeback_). La siguiente tabla descompone las victorias por stocks restantes del agente ganador:

#block(
  radius: 5pt,
  clip: true,
  stroke: white,
  table(
    align: left,
    stroke: white,
    fill: grayc.lighten(50%),
    columns: (2fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr),
    table.header(hc[Agente vs Oponente], hc[WR%], hc[3 stk], hc[2 stk], hc[1 stk], hc[Loss], hc[Dom%]),
    [Smesh Bot vs Random], [100%], [50], [0], [0], [0], [100%],
    [Smesh Bot vs Chaser], [98%], [29], [18], [2], [1], [59%],
    [Smesh Bot vs QTable-RR], [2%], [0], [0], [1], [49], [0%],
    [QTable-RR vs Smesh], [98%], [35], [11], [3], [1], [71%],
    [QTable-RR vs QT-Smesh], [100%], [3], [21], [26], [0], [6%],
    [A2C aerial vs Smesh], [96%], [15], [28], [5], [2], [31%],
    [A2C aerial vs QT-RR], [100%], [0], [0], [50], [0], [0%],
    [A2C all5 vs Smesh], [100%], [23], [21], [6], [0], [46%],
    [A2C all5 vs QT-RR], [22%], [0], [0], [11], [39], [0%],
    [A2C + BC_reg vs Smesh], [94%], [22], [25], [0], [3], [47%],
    [A2C + BC_reg vs QT-RR], [100%], [0], [0], [50], [0], [0%],
    [A2C + BC_reg vs QT-Smesh], [44%], [0], [0], [22], [28], [0%],
    [*Curric+BC_reg vs Smesh*], [*90%*], [*27*], [*18*], [*0*], [*5*], [*60%*],
    [*Curric+BC_reg vs QT-RR*], [*100%*], [*0*], [*0*], [*50*], [*0*], [*0%*],
    [*Curric+BC_reg vs QT-Smesh*], [*100%*], [*0*], [*0*], [*50*], [*0*], [*0%*],
  )
)

_Dominancia_ (Dom%) = victorias con 3 stocks restantes / total de victorias. 100% = nunca pierde un stock; 0% = siempre gana por poco.

*Observaciones clave*:

- *Smesh Bot vs Random/Chaser*: 100% y 59% dominancia -- el bot algorítmico domina a oponentes débiles sin perder stocks.
- *A2C aerial vs QTable-RR*: 100% win rate pero 0% dominancia -- las 50 victorias son con 1 solo stock restante. El agente _sobrevive_ pero no domina.
- *QTable-RR vs QTable-Smesh*: 100% win rate, 6% dominancia -- similarly, el Q-Table solo gana por poco contra su variante.
- *Curric+BC_reg vs Q-Table bots*: 100% win rate, 0% dominancia -- el agente necesita los 3 stocks para ganar.
- *Curric+BC_reg vs Smesh Bot*: 90% win rate, 60% dominancia -- contra Smesh Bot sí domina, ganando la mayoría sin perder stocks.

#figure(
  image("imgs/stock_dominance.svg", width: 100%),
  caption: [Composición de victorias (3 stocks): barras apiladas por stocks restantes (izq.) y dispersión win rate vs dominancia por oponente (der.)],
)

== Análisis por Modelo

*Smesh Bot (baseline algorítmico)*: Supera a Random y Chaser (100%), pero es completamente dominado por ambos Q-Table bots (0-2%). Su `barrier_reaction_threshold` de 200px le impide realizar _edge-guarding_, lo que Q-Table bots explotan agresivamente.

*Q-Table bots (RL tabular)*: QTable-RR derrota a todos los oponentes excepto en espejo (100% vs Random, Chaser, Smesh, QTable-Smesh). QTable-Smesh tiene un desempeño similar pero pierde 100% contra QTable-RR, indicando que entrenar contra Smesh Bot produce una tabla Q menos general que entrenar contra múltiples oponentes. Notablemente, ambos Q-Table bots superan al Smesh Bot algorítmico en todas las configuraciones, confirmando que incluso el Q-learning tabular más simple supera las reglas _hardcodeadas_ cuando tiene suficiente experiencia.

*Direct BC (MLP)*: Sin preentrenamiento, el modelo logra 2% vs Random y 0% contra todo oponente que pueda atacar de vuelta (Smesh, Q-Table). La clonación de comportamiento sin representación aprendida no captura la estructura del combate.

*JEPA+Aux+BC*: El preentrenamiento JEPA mejora de 0% a 6% vs Smesh Bot (3-stock), pero permanece en 0% contra Q-Table bots, que representan un nivel de juego superior. La representación latente ayuda marginalmente contra el baseline pero no contra oponentes fuertes.

*A2C aerial warm-start*: Warm-start desde el mejor checkpoint Smesh-only con ataque aéreo y self-play. Supera a Smesh Bot (93%) y conquista QTable-RR (100%) en 3-stock, pero QTable-Smesh permanece en 0%. La incorporación de ataque aéreo como señal de recompensa y el self-play amplían la estrategia del agente más allá de lo que el entrenamiento contra un solo oponente permite.

*A2C aerial+qsmesh*: Añade QTable-Smesh al roster de entrenamiento. Mantiene 100% vs QTable-RR y 90% vs Smesh, pero QTable-Smesh en 3-stock permanece en 0%. Entrenar _contra_ un Q-Table bot no es suficiente para _vencerlo_ en partidas largas; se necesita regularización adicional.

*A2C all5*: Entrenamiento simultáneo contra 5 oponentes. El mejor resultado contra Smesh Bot (97%) pero débil contra Q-Table bots en 3-stock (23% y 3%). La exposición simultánea a muchos oponentes diluye el aprendizaje: el agente no domina ninguno.

*A2C + BC_reg*: La adición de BC regularización ($lambda = 0.5$) sobre datos mirror-augmented de SmeshBot estabiliza dramáticamente el aprendizaje: QTable-RR sube a 100% y QTable-Smesh sube a 50%. La BC reg previene el olvido catastrófico, manteniendo los comportamientos expertos (aproximación, ataque) mientras A2C añade adaptabilidad.

*Curriculum+BC_reg*: El paso final — reemplazar entrenamiento simultáneo por curriculum secuencial — completa la conquista. QTable-Smesh sube de 50% a 100%. La clave es que el curriculum permite al agente dominar cada oponente _completamente_ antes de avanzar al siguiente, en lugar de dividir su capacidad de aprendizaje entre 5 oponentes a la vez.

En partidas de 1 stock (no mostradas), Curriculum+BC_reg pierde 0% contra Q-Table bots. Esta asimetría se explica porque el curriculum fue diseñado para partidas de 3 stocks: el agente aprende una estrategia de _outlast_ (sobrevida multi-stock) que requiere los 3 stocks para manifestarse. El análisis de dominancia lo confirma: contra Q-Table bots, todas las victorias son con 1 solo stock restante (0% dominancia), mientras que contra Smesh Bot, el 60% de las victorias son con 3 stocks intactos.

=== Jerarquía de Fuerza

Los resultados establecen una jerarquía de fuerza clara:

#block(
  radius: 5pt,
  clip: true,
  stroke: white,
  table(
    align: left,
    stroke: white,
    fill: grayc.lighten(50%),
    columns: (1fr, 2fr, 5fr),
    table.header(hc[Tier], hc[Agente], hc[Descripción]),
    [S], [QTable-RR], [Domina a todos los oponentes. 504 estados + Q-learning online son suficientes],
    [A], [QTable-Smesh], [Supera a Smesh Bot consistentemente, pero pierde vs QTable-RR],
    [B], [Curriculum+BC_reg], [100% vs todos en 3-stock, 0% dominancia vs Q-Table bots],
    [C], [A2C aerial / bc_reg], [Warm-start + BC reg: 100% QTable-RR, 50-0% QTable-Smesh en 3-stock],
    [D], [A2C Smesh-only], [82% vs Smesh, 0% vs Q-Table. Sobreajusta al oponente de entrenamiento],
    [E], [Smesh Bot], [Supera a bots triviales; 2-12% vs Q-Table bots],
    [F], [JEPA+Aux+BC / Direct BC], [6% y 0% vs Smesh Bot; incapaces contra Q-Table],
    [G], [Random/Chaser Bot], [Piso absoluto de desempeño],
  )
)

= Conclusiones

El presente trabajo demuestra que la combinación de preentrenamiento JEPA con fine-tuning A2C constituye una arquitectura efectiva para agentes en entornos de combate competitivos de baja dimensionalidad. Los hallazgos principales son:

- *El paradigma preentrenar-then-finetune (V-JEPA 2-AC) es válido en baja dimensionalidad*: congelar el codificador JEPA y entrenar solo la política con A2C produce resultados superiores a entrenar todo de forma conjunta.

- *El warm-start progresivo es esencial*: cada mejora en el agente requiere inicializarse desde el mejor checkpoint anterior. Entrenar desde cero contra 5 oponentes simultáneos solo produce 3-23% contra Q-Table bots; el warm-start progresivo (7 fases) alcanza 100%.

- *El curriculum de oponentes es determinante*: el paso de 50% a 100% contra QTable-Smesh se logra exclusivamente reemplazando entrenamiento simultáneo por curriculum secuencial. No es un cambio de hiperparámetros sino de estrategia de entrenamiento.

- *La BC regularización estabiliza el aprendizaje multi-oponente*: sin BC reg, el agente olvida comportamientos expertos cuando se expone a oponentes nuevos ($lambda = 0.5$ sobre datos mirror-augmented de SmeshBot previene el olvido catastrófico).

- *El edge-guarding es el cuello de botella principal*: todas las derrotas contra Smesh Bot se deben a fallos en la conversión de daño a KO durante edge-guarding, limitados por la distribución del dato experto.

- *El MPC latente complementa pero no reemplaza a A2C*: MPC logra 70% sin entrenamiento online, pero su incapacidad para planificar a largo plazo (5% en 3-stock) lo hace insuficiente como solución independiente.

== Recomendación Final

El modelo elegido es `Curriculum+BC_reg A2C` con codificador JEPA congelado, 30 iteraciones, y 5 oponentes en curriculum. Este agente (checkpoint `best_all_opp.pt`, 36,100 parámetros) es el único que derrota a todos los oponentes de evaluación en partidas de 3 stocks, con tasas de victoria de 96-100%.
