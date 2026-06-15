#import "template.typ": *
#import "@preview/tablex:0.0.6": tablex, cellx
#import "@preview/fletcher:0.5.8" as fletcher: diagram, node, edge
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

La automatización de agentes artificiales en videojuegos competitivos representa un área de investigación activa con implicaciones tanto técnicas como de experiencia de usuario. En géneros como los juegos de pelea o los battle royale — ejemplificados por títulos como *Súper Smash Bros.* o *Fortnite* — la integración de bots inteligentes reduce los tiempos de emparejamiento (matchmaking) y ofrece oponentes adaptativos que escalan al nivel de habilidad del jugador.

La ausencia de esta capacidad tiene consecuencias medibles. *Splatoon 3*, que prescinde completamente de bots en sus lobbies en línea, ha recibido críticas recurrentes por sus frecuentes errores de conexión. Mientras tanto, en *Súper Smash Bros.*, los jugadores de alto nivel carecen de agentes artificiales que repliquen la exigencia técnica del juego competitivo en torneos.

== Descripción del Entorno

*Ultra Mega Smesh* es un juego de plataforma web con referencias explícitas a Súper Smash Bros., diseñado originalmente con fines educativos. Su mecánica simplificada — cuatro botones de acción y cinco ataques disponibles, frente a los más de dieciséis ataques por personaje del título original — lo convierte en un entorno controlado e idóneo para experimentación.

#grid(
  columns: (1fr, 1fr),
  gutter: 1em,
  [
    Con el objetivo de facilitar su aplicación en aprendizaje automático, se desarrolló un port en Python que abstrae las físicas y comportamientos centrales del juego web, exponiéndolos a través de una interfaz compatible con Gymnasium @brockman2016gym. Este entorno permite iterar y entrenar modelos de forma eficiente sin la sobrecarga computacional ni la complejidad de acceso que implicaría trabajar directamente sobre el juego original.
  ],
  figure(
    image("imgs/juego_original.png", width: 100%),
    caption: [Juego original (Ultra Mega Smesh, plataforma web)],
  ),
  figure(
    image("imgs/juego_lite.png", width: 100%),
    caption: [Port en Python (SmeshLite, entorno Gymnasium)],
  ),
  [
    El entorno virtualizado mantiene las mismas físicas de movimiento, ataque, daño por porcentaje y eliminación por borde (_blast zone_) que el juego original, pero expone el estado completo como un vector de 53 dimensiones y recibe acciones discretas de 4 botones. Esta abstracción permite entrenar agentes de RL sin depender de percepción visual.
  ],
)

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

El objetivo es maximizar la recompensa acumulada, compuesta por señales densas de recompensa que incluyen daño infligido, knockouts (KO), muertes, aproximación al oponente, proximidad, recompensa de ataque, penalización por tiempo, penalización por no hacer daño, urgencia, presión de borde, combos, presión de hitstun, penalización por fuera del escenario y ataque aéreo.

El criterio final de evaluación es el porcentaje de victorias (_win rate_) contra los agentes de referencia en partidas de 1 y 3 _stocks_.

== Tipo de Problema

Este es un problema de _reinforcement learning_ (RL) @sutton2018rl en un entorno competitivo de dos jugadores. El agente debe aprender una política $pi(a | s)$ que mapee observaciones continuas a acciones discretas, optimizando la recompensa acumulada a lo largo de episodios de combate.

== Análisis Exploratorio de Datos

El análisis se realizó sobre los datos de preentrenamiento (`v2_mixed_mirror.h5`, 1.09M frames, 540 episodios) y los datos de comportamiento experto (`smesh_bot_350k.h5`, 350K frames, 163 episodios). Los hallazgos principales son los siguientes.

=== Dimensionalidad efectiva del espacio de observación

Del vector de 53 dimensiones, 23 features son constantes (geometría del escenario, _blast zones_, y _padding_ de ceros). La normalización por z-score anula 21 de estas 53 dimensiones, reduciendo el espacio efectivo a 32 dimensiones con varianza no nula. El encoder MLP opera nominalmente sobre 53 entradas, pero tras la normalización solo 32 transportan señal. Esto implica que la mitad del ancho de la primera capa (128 neuronas) atiende entradas nulas, lo cual es ineficiente pero no perjudicial dado que los pesos correspondientes convergen a cero durante el preentrenamiento.

#figure(
  image("imgs/eda_dimensionalidad.svg", width: 75%),
  caption: [Dimensionalidad efectiva. De 53 features originales, 23 son constantes. La normalización por z-score anula 21 dimensiones, dejando solo 32 efectivas.],
) <fig:eda-dim>

=== Esparsidad de la recompensa

La recompensa nativa del motor es extremadamente esparza. En los datos de juego experto, el 99.0% de los frames tienen recompensa cero, y solo el 0.5% son positivos y el 0.4% negativos. La magnitud media de las recompensas no nulas es de $-0.14$ con desviación estándar de $0.36$. Esta esparsidad extrema justifica directamente el diseño de `DenseReward`, que descompone la señal esparza en 15+ componentes densas (daño infligido, aproximación, presión de borde, combos) para proporcionar gradiente en cada paso.

#figure(
  image("imgs/eda_recompensa.svg", width: 75%),
  caption: [Distribución de la recompensa nativa. El 99% de los frames producen recompensa cero, lo que hace inviable el aprendizaje sin descomposición densa.],
) <fig:eda-reward>

=== Distribución de acciones en datos experto

En juego aleatorio (_random bot_) las 16 combinaciones de acción se distribuyen casi uniformemente (~6.3% cada una), y cada botón se activa el 50% del tiempo. En contraste, el experto (`SmeshBot`) activa ataque solo el 30.9% de los frames y arriba el 39.3%, mientras que izquierda y derecha se mantienen cerca del 50%. El experto es selectivo con el ataque y prioriza el posicionamiento vertical. Esta asimetría entre acción aleatoria y acción experta motiva la `BC regularización` como mecanismo para preservar las estadísticas de acción del experto durante el fine-tuning.

#figure(
  image("imgs/eda_acciones.svg", width: 75%),
  caption: [Frecuencia de activación por botón. El experto es selectivo con ataque (30.9%) y arriba (39.3%) frente al 50% del azar, lo que justifica BC regularización para preservar estas estadísticas.],
) <fig:eda-action>

=== Independencia entre posiciones de jugadores

Las correlaciones cruzadas entre posiciones de ambos jugadores son prácticamente nulas ($r("p0_x", "p1_x") = 0.00$, $r("p0_y", "p1_y") = 0.00$, $r("p0"_"damage", "p1"_"damage") = -0.002$). Esta independencia confirma que el espacio latente puede separar la información propia de la del oponente sin colisión, y que la augmentation mirror (intercambiar p0 y p1) produce observaciones plausibles que no violan la estructura del juego.

#figure(
  image("imgs/eda_correlaciones.svg", width: 80%),
  caption: [Correlaciones cruzadas entre variables simétricas de ambos jugadores. Todos los valores se encuentran en el rango $[-0.01, 0.01]$, confirmando la independencia estadística entre jugadores.],
) <fig:eda-corr>

=== Variabilidad en duración de episodios

Los episodios contra `SmeshBot` tienen longitud media de 2,023 frames ($approx$ 34 segundos a 60 fps) con desviación estándar de 671 y rango de 512 a 5,242 frames. La alta variabilidad implica que el predictor JEPA necesita generalizar sobre horizontes temporales muy distintos, lo cual respalda la elección de multi-step prediction ($k "in" {1, 4, 16}$) sobre predicción de un solo paso.

#figure(
  image("imgs/eda_episodios.svg", width: 75%),
  caption: [Distribución de duración de episodios. La alta variabilidad (std/mean = 0.33) respalda la predicción multi-step ($k "in" {1,4,16}$) sobre predicción de paso único.],
) <fig:eda-ep>

=== Pruebas estadísticas sobre el espacio de observación

Las pruebas de Shapiro-Wilk sobre las 23 features activas ($n = 5000$) rechazan la hipótesis de normalidad en 22 de 23 casos ($p < 0.01$). La única feature que pasa la prueba es `p1_action_state`, cuya distribución se concentra en un único valor constante (estado 3). Este resultado invalida cualquier supuesto gaussiano sobre las observaciones crudas y tiene dos implicaciones directas. Primera, las activaciones GELU @hendrycks2016gelu del encoder son más adecuadas que ReLU, dado que GELU aproxima un suavizado gaussiano sin imponer simetría en la distribución de entrada. Segunda, la pérdida MSE del predictor JEPA opera sobre representaciones latentes normalizadas (z-score), donde la centralidad es más razonable que sobre las observaciones originales.

Todas las features presentan autocorrelación temporal lag-1 superior a 0.81, y 15 de 23 features exceden 0.95. Esto significa que observaciones consecutivas son casi duplicados, lo cual tiene consecuencias importantes para el diseño del modelo. El encoder GRU puede capturar dependencias temporales que el MLP ignora, pero su ventaja se reduce si la señal efectiva cambia lentamente. La predicción multi-step ($k "in" {1, 4, 16}$) mitiga este problema al forzar al predictor a anticipar estados futuros donde las observaciones sí difieren significativamente del presente.

#grid(columns: (1fr, 1fr), gutter: 1em,
  [
    El número de condición de la matriz de features activas es 2,066, muy por encima del umbral de multicolinealidad severa ($kappa > 30$). Solo dos pares de features superan $|r| > 0.5$ (p0_facing con p1_action_state a $r = 0.54$, y p1_hitstun con p1_is_grounded a $r = 0.57$). La multicolinealidad proviene no de correlaciones bivariadas fuertes sino de la extrema autocorrelación temporal que infla la varianza conjunta. Este resultado justifica la compresión a 64 dimensiones del espacio latente JEPA, que opera como un reductor de dimensionalidad que elimina la redundancia temporal sin pérdida de información predictiva.

    La prueba de Kolmogorov-Smirnov entre el primer y segundo tercio de episodios confirma que la mayoría de features son estacionarias ($p > 0.05$ para 9 de 12 features clave). Las excepciones (p0_x, p0_vx, p0_hitstun, p1_y) corresponden a variables de posición y estado transitorio que varían con la dinámica de combate, no con errores de recolección.
  ],
  [
    #figure(
      image("imgs/eda_autocorrelacion.svg", width: 100%),
      caption: [Top 15 features por autocorrelación temporal lag-1 (todas las 23 features activas presentan $r > 0.81$). Las 15 mostradas superan 0.90, con 8 de ellas por encima de 0.95.],
    ) <fig:eda-ac>
  ],
)

=== Divergencia entre distribuciones de acción

#grid(columns: (1fr, 1fr), gutter: 1em,
  [
    La divergencia KL entre la distribución de acción experta y aleatoria es de 1.34 bits, y la divergencia `JS` (simétrica) es de 0.39 bits. Estos valores indican una diferencia moderada pero significativa. El experto no genera una distribución radicalmente distinta del azar, sino que restringe selectivamente dos botones (ataque 30.9% vs 50%, arriba 39.3% vs 50%) mientras mantiene izquierda y derecha cerca del 50%. Esta asimetría es la que la BC regularización preserva durante el fine-tuning.

    La entropía media de los segmentos de acción experta (ventanas de 32 frames) es de 4.28 bits sobre un máximo teórico de 4 bits por botón, con el 100% de los segmentos por encima de 3 bits. Esto indica que los datos expertos no contienen segmentos puramente repetitivos, y que el problema de sesgo no es la monotonia temporal sino el desbalance de clase por botón (ataque ON 31% vs OFF 69%).
  ],
  [
    #figure(
      image("imgs/eda_divergencia.svg", width: 100%),
      caption: [Comparación porcentual de activación por botón entre experto y aleatorio. La divergencia `JS` global es de 0.39 bits, concentrada en ataque ($-19.1$ pp) y arriba ($-10.7$ pp).],
    ) <fig:eda-kl>
  ],
)

= Agentes de Referencia

Para validar la capacidad de combate del entorno, se definen dos agentes auxiliares con políticas simples que actúan como puntos de referencia mínimos:

- *Política Aleatoria (`random_bot`)* — ejecuta acciones aleatorias en cada paso, representando el piso absoluto de desempeño.
- *Política Simplificada (`chaser_bot`)* — persigue al oponente sin lógica de combate elaborada, representando un comportamiento reactivo básico.

La comparación contra estos agentes permite verificar que el entorno recompensa el combate estructurado sobre el comportamiento trivial, estableciendo un piso de referencia para los modelos evaluados.

= Baseline (`Smesh_Bot`)

El juego original incorpora un agente algorítmico denominado `SmeshBot`, un _port_ directo de la IA del juego web original (Ultra Mega Smesh). Su arquitectura es una máquina de estados con bloqueos (_blocking-loop state machine_) que alterna entre persecución, ataque/carga, reacción defensiva y recuperación de caída. Todo su comportamiento emerge de reglas programáticas explícitas, sin ningún componente de aprendizaje.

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
    [_React_], [Red de seguridad. Retiro ante oponente invulnerable (respawn) o recuperación de caída (up+attack cuando $v_("y") < -2$ y no hay plataforma abajo)],
    [_Pursue_], [Persecución con offset predictivo. Camina hacia $x_("opp") + "offset" times "facing"$ con offset re-roll cada _patience_ frames. Usa RaycastSensors para detectar bordes y saltar gaps],
    [_Attack_], [Ataque rápido aéreo cuando $abs("dx"), abs("dy") < 0.6 times "aggr_dist"$],
    [_Charge Attack_], [Carga de ataque. Selecciona target de carga (75% si daño del oponente > `ko_hunger`, 50% si no), mantiene carga mientras producto punto $>= 0.5$, libera en _sweetspot_ auto-calibrado],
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
    [groundpoint_exclusión_zone], [60.0], [Distancia del raycast para detectar bordes],
    [máx_target_x_offset], [250.0], [Amplitud del jitter predictivo de persecución],
    [barrier_reaction_threshold], [200.0], [Distancia al borde para evitar caer. Umbral de recuperación],
  )
)

== Mecanismo de Auto-calibración

Un aspecto notable del `SmeshBot` es su sistema de _sweetspots_ auto-calibrados. Cuando libera un ataque cargado, el bot observa durante 10 frames si el daño del oponente aumentó. Si el ataque conectó, actualiza la distancia óptima para ese número de ataque como el promedio entre el valor previo y la distancia observada. Esto le permite ajustar progresivamente el rango de sus ataques sin aprendizaje explícito.

== Limitaciones Estructurales

A pesar de su sofisticación relativa, el agente presenta limitaciones fundamentales derivadas de su naturaleza algorítmica:

- *Rigidez contextual*. El bot asume invariablemente que su ataque aéreo ascendente (up+attack) corresponde a una acción de recuperación, sin considerar el contexto ofensivo. No puede decidir _edge-guarding_ ofensivo.
- *Barrier Reaction Threshold = 200.0*. El bot se niega a acercarse a más de 200px del borde del escenario. Esto implica que durante el 99.7% de los frames de _edge-guarding_ (oponente fuera del escenario), el bot permanece en el centro ($x approx 0$), nunca persiguiendo al oponente al borde.
- *Sin adaptación a largo plazo*. Los _sweetspots_ son la única forma de aprendizaje, y solo ajustan distancias de ataque, no estrategia.

Estas limitaciones hacen que, incluso con sus hiperparámetros calibrados para la dificultad máxima, el agente no constituya un desafío significativo para un jugador experimentado. Además, como fuente de datos de experto para clonación de comportamiento, sus deficiencias en _edge-guarding_ se transfieren directamente al modelo entrenado (sección de Interpretabilidad).

= Arquitectura del Modelo

La arquitectura propuesta sigue el paradigma _pretrain-then-finetune_ inspirado en V-JEPA 2-AC @assran2025vjepa2, donde un codificador JEPA se preentrena con aprendizaje autosupervisado y luego se congela para entrenar una política de acción sobre sus representaciones latentes.

#let ntxt(size: 7pt, bold: false, fill: rgb("37474F"), body) = text(size: size, weight: if bold { "bold" } else { "regular" }, fill: fill, hyphenate: false, body)
#let nsub(body) = text(size: 5.5pt, fill: rgb("546E7A"), hyphenate: false, body)
#let nd(name, subtext) = box(inset: 3pt, align(center + horizon, {
  ntxt(bold: true)[#name]
  linebreak()
  nsub[#subtext]
}))

El sistema opera en dos fases secuenciales. La @fig:jepa muestra la Fase 1, donde tres entradas ---la observación actual $o_t$, la acción ejecutada $a_t$ y la observación futura $o_(t+1)$--- alimentan dos codificadores paralelos. El encoder online produce la representación latente $z_t$, mientras el target encoder (cuyos pesos se actualizan por EMA del online @grill2020byol) genera $z_(t+1)$ con stop-gradient. El predictor recibe $z_t$ y $a_t$ como condición y debe reconstruir $z_(t+1)$, minimizando la pérdida MSE entre predicción y objetivo. Dos cabezas auxiliares (Aux+Opp) con pérdida BCE anclan el espacio latente y previenen el colapso representacional junto con VICReg @bardes2022vicreg. La conexión EMA entre ambos codificadores garantiza que el target siga al online sin retropropagación directa.

#figure(
  align(center)[
    #text(size: 10pt, weight: "bold", fill: rgb("E65100"))[FASE 1: Preentrenamiento JEPA (autosupervisado)]

    #diagram(
      spacing: (2.2cm, 1.3cm),
      node-stroke: 0.8pt + rgb("37474F"),
      node-corner-radius: 6pt,

      node((0,0), nd([$o_t$], [obs 53-dim]), fill: rgb("C8E6C9")),
      node((1,0), nd([$a_t$], [action 8-dim]), fill: rgb("C8E6C9")),
      node((2,0), nd([$o_{t+1}$], [obs 53-dim]), fill: rgb("C8E6C9")),

      node((0,1), nd([Encoder], [online 3.3K]), fill: rgb("FFE0B2")),
      node((2,1), nd([Target Enc], [EMA tau=0.996]), fill: rgb("FFE0B2")),

      node((0,2), nd([$z_t$], [64-dim]), fill: rgb("E1BEE7")),
      node((2,2), nd([$z_{t+1}$], [stop-grad 64-dim]), fill: rgb("E1BEE7")),

      node((1,3), nd([Predictor], [23K multi-step]), fill: rgb("BBDEFB")),
      node((1,4), nd([MSE Loss], [reconstruction]), fill: rgb("F8BBD0")),

      node((3,1), nd([Aux+Opp Heads], [BCE 8.4K]), fill: rgb("BBDEFB")),
      node((3,2), nd([BCE Loss], [anchoring]), fill: rgb("F8BBD0")),

      edge((0,0), (0,1)),
      edge((2,0), (2,1)),
      edge((0,1), (0,2)),
      edge((2,1), (2,2), "->", stroke: (dash: "dashed", paint: rgb("78909C")), label: text(size: 6pt, fill: rgb("78909C"))[sg]),
      edge((1,0), (1,3), label: text(size: 6pt, fill: rgb("78909C"))[cond]),
      edge((0,2), (1,3), label: text(size: 6pt, fill: rgb("78909C"))[$z_t$]),
      edge((2,2), (1,3), label: text(size: 6pt, fill: rgb("78909C"))[target]),
      edge((1,3), (1,4)),
      edge((0,1), (2,1), "->", stroke: (dash: "dashed", paint: rgb("78909C")), label: text(size: 6pt, fill: rgb("78909C"))[EMA]),
      edge((0,2), (3,1), "--", label: text(size: 6pt, fill: rgb("78909C"))[shared]),
      edge((3,1), (3,2)),
    )
  ],
  caption: [Fase 1. Preentrenamiento JEPA autosupervisado. El encoder online (MLP 53>128>128>64, 3,312 params) mapea $o_t$ a $z_t$, el target encoder (EMA, tau=0.996) produce $z_(t+1)$ con stop-gradient, y el predictor (23K, multi-step k en {1,4,16}) condicionado en $z_t, a_t$ predice $z_(t+1)$ minimizando MSE. Las heads auxiliares (Aux+Opp, BCE) y VICReg anti-colapso anclan el espacio latente.],
) <fig:jepa>

La @fig:a2c muestra la Fase 2, donde el encoder preentrenado se congela por completo y solo se entrenan dos cabezas nuevas. La observación $o_t$ fluye por el encoder congelado hacia la `PolicyHead`, que produce $pi(a|s)$ como cuatro Bernoullis independientes (uno por botón). En paralelo, la `ValueHead` recibe la observación cruda (no el latente) y estima $V(s)$. Tres mecanismos complementarios guían el aprendizaje online: la recompensa densa (`DenseReward`) alimenta la señal de ventaja al crítico, la regularización BC previene el olvido catastrófico contra los datos expertos de `SmeshBot`, y el currículum secuencial expande progresivamente el conjunto de oponentes.

#figure(
  align(center)[
    #text(size: 10pt, weight: "bold", fill: rgb("1565C0"))[FASE 2: Fine-tuning A2C (encoder congelado)]

    #diagram(
      spacing: (2.2cm, 1.3cm),
      node-stroke: 0.8pt + rgb("37474F"),
      node-corner-radius: 6pt,

      node((0,0), nd([$o_t$], [obs 53-dim]), fill: rgb("C8E6C9")),
      node((0,1), nd([Encoder], [FROZEN 3.3K]), fill: rgb("FFE0B2")),
      node((2,1), nd([ValueHead], [53>64>1, 3.5K]), fill: rgb("BBDEFB")),
      node((0,2), nd([$z_t$], [64-dim]), fill: rgb("E1BEE7")),
      node((1,2), nd([PolicyHead], [64>64>4, 4.4K]), fill: rgb("BBDEFB")),
      node((1,3), nd([$pi(a|s)$], [4 Bernoullis]), fill: rgb("E1BEE7")),
      node((2,3), nd([$V(s)$], [estimación de valor]), fill: rgb("E1BEE7")),
      node((3,2), nd([DenseReward], [15+ signals]), fill: rgb("F8BBD0")),
      node((3,3), nd([BC Reg], [lambda=0.5]), fill: rgb("F8BBD0")),
      node((3,4), nd([Currículum], [5 opponents]), fill: rgb("F8BBD0")),

      edge((0,0), (0,1)),
      edge((0,0), (2,1), "--", label: text(size: 6pt, fill: rgb("78909C"))[obs raw]),
      edge((0,1), (0,2), label: text(size: 6pt, fill: rgb("78909C"))[frozen]),
      edge((0,2), (1,2), label: text(size: 6pt, fill: rgb("78909C"))[$z_t$]),
      edge((1,2), (1,3)),
      edge((2,1), (2,3)),
      edge((3,2), (2,3), "--", label: text(size: 6pt, fill: rgb("78909C"))[$r_t$]),
      edge((3,3), (1,2), "--", label: text(size: 6pt, fill: rgb("78909C"))[BC loss]),
      edge((3,4), (3,3)),
    )
  ],
  caption: [Fase 2. Fine-tuning A2C con encoder congelado. La `PolicyHead` (64>64>4, 4,420 params) produce $pi(a|s)$ como 4 Bernoullis, la `ValueHead` (53>64>1, 3,521 params) estima $V(s)$ desde la observación cruda, BC regularización ($lambda$=0.5) estabiliza sobre datos mirror-augmented de `SmeshBot`, dense reward (15+ señales) alimenta el crítico, y el currículum secuencial (5 oponentes) guía el entrenamiento progresivo.],
) <fig:a2c>

== JEPA: Joint-Embedding Predictive Architecture

El componente central del sistema es `SmeshJEPA`, una adaptación de la arquitectura JEPA @lecun2022path a datos de baja dimensionalidad. A diferencia de las implementaciones originales orientadas a imágenes @assran2023ijepa @bardes2024vjepa, la variante propuesta opera directamente sobre las 53 dimensiones de observación del entorno.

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
    table.header(hc[Componente], hc[Parámetros], hc[Descripción]),
    [SmeshEncoder], [3,312], [Codificador MLP/GRU: obs $->$ $z$ (dim latente = 64)],
    [SmeshTargetEncoder], [3,312], [Codificador objetivo con actualización EMA ($tau = 0.996$)],
    [SmeshPredictor], [23,432], [Predictor: $(z_t, a_t) -> z_{t+1}$ (dinámica latente, 72 $->$ 128 $->$ 128 $->$ 64)],
    [AuxiliaryHead], [4,228], [Predicción de acciones P0 desde $z$ (anclaje anti-colapso, 64 $->$ 32 $->$ 4)],
    [OpponentHead], [4,228], [Predicción de acciones P1 binarias desde $z$ (84% exactitud, 64 $->$ 32 $->$ 4)],
    [VICRegLoss], [--], [Regularización varianza-invarianza-covarianza anti-colapso],
  )
)

El modelo total tiene aproximadamente 101,892 parámetros en preentrenamiento (incluyendo target encoder y predictor), lo que permite inferencia en tiempo real en CPU.

=== Flujo de Preentrenamiento

El preentrenamiento JEPA opera sobre secuencias de trayectorias grabadas de partidas reales. Para cada paso temporal $t$ en la secuencia:

1. *Codificación online*. El encoder online (MLP de 3 capas: 53 $->$ 128 $->$ 128 $->$ 64 con activaciones GELU @hendrycks2016gelu) mapea la observación normalizada $o_t$ al espacio latente $z_t in RR^64$.

2. *Codificación objetivo*. El target encoder (misma arquitectura, pesos actualizados por EMA con $tau = 0.996$) codifica la observación siguiente $o_{t+1}$ con stop-gradient, produciendo el _target_ $z_{t+1} = s g("TargetEncoder")(o_{t+1})$.

3. *Predicción multi-step*. El predictor (MLP: $(z_t, a_t) -> z_{t+1}^"pred"$ donde $a_t in RR^8$ son las acciones de ambos jugadores) hace _rollout_ autoregresivo para predecir $z_{t+k}$ para $k in {1, 4, 16}$. Cada paso se pondera con pesos decrecientes $w_k$.

4. *Anclaje anti-colapso*. VICReg @bardes2022vicreg previene que todas las representaciones colapsen a un solo punto. La AuxiliaryHead (predicción de acciones P0 desde $z_t$ con BCE) y la OpponentHead (predicción de acciones P1) anclan el espacio latente a información funcionalmente relevante.

5. *Pérdida total*. $L = w_("pred") sum_k w_k ||z_{t+k}^("pred") - "sg"(z_{t+k})||^2 + w_("vicreg") L_("VICReg") + w_("aux") L_("aux") + w_("opp") L_("opp")$

=== Congelamiento y Transferencia

Tras el preentrenamiento, el encoder online se congela completamente (`requires_grad = False`). Solo los parámetros nuevos entrenados en la Fase 2 son actualizables. Este congelamiento sigue el paradigma V-JEPA 2-AC @assran2025vjepa2. Preservar las representaciones aprendidas durante el preentrenamiento mientras se adapta la política al entorno interactivo produce resultados superiores a entrenar todo de forma conjunta.

El target encoder y el predictor se descartan. Solo se conserva el encoder online (3,312 params) como extractor de características estático.

=== C-JEPA: Enmascaramiento a Nivel de Objeto

Siguiendo la arquitectura C-JEPA @nam2026cjepa, el vector latente $z$ se divide en $z_("self") + z_("opp")$, y durante el preentrenamiento se enmascara aleatoriamente uno de los dos componentes. Esto fuerza al predictor a razonar contrafactualmente sobre las interacciones entre jugadores.

=== TD-JEPA: Predictor Condicionado por Política

El predictor extendido TD-JEPA @bagatella2026tdjepa incorpora un `opp_encoder` que codifica el estilo del oponente: $T(z, a, z_("opp")) -> z'$. Esto permite modelar dinámicas específicas por oponente en el espacio latente.

== Clonación de Comportamiento (BC) @pomerleau1989alvinn @ross2010imitation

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
    table.header(hc[Modelo], hc[Parámetros], hc[vs Random], hc[vs Smesh], hc[vs Smesh (3s)]),
    [`DirectBC` MLP], [23,940], [95%], [0%], [0%],
    [`DirectBC` GRU], [82,948], [--], [--], [--],
    [JEPA+Aux+BC], [--], [97%], [6%], [6%],
  )
)

== A2C: Advantage Actor-Critic

El entrenamiento online utiliza A2C @mnih2016a3c con Generalized Advantage Estimation (GAE) @schulman2016gae. La clave del éxito fue un proceso iterativo de _warm-start_ progresivo, donde cada iteración del agente se inicializa desde el mejor checkpoint de la iteración anterior, incorporando gradualmente más oponentes y técnicas de regularización.

=== Flujo de Fine-tuning A2C

En cada iteración de entrenamiento A2C, el agente juega partidas reales contra un oponente en el entorno SmeshLiteEnv con los wrappers NormalizeObs y DenseReward. El ciclo de entrenamiento por iteración es:

1. *Recolección de episodios*. El agente (inicializado desde el checkpoint anterior) juega $N$ partidas contra el oponente actual. Cada episodio se almacena como una secuencia de transiciones $(o_t, a_t, r_t)$.

2. *Cómputo de ventajas*. Para cada transición, se calcula la ventaja GAE $A_t = sum_(l=0)^(T-t-1) (gamma lambda)^l delta_{t+l}$ donde $delta_t = r_t + gamma V(s_{t+1}) - V(s_t)$ es el error TD, con $gamma = 0.99$ y $lambda = 0.95$.

3. *Actualización de política*. La PolicyHead (64 $->$ 64 $->$ 4, 4,420 params) produce logits para 4 Bernoullis independientes. La pérdida del actor es $L_"actor" = -1/N sum_t A_t log pi(a_t | s_t) + 0.02 H(pi)$ donde $H$ es la entropía que mantiene exploración.

4. *Actualización de valor*. La ValueHead (53 $->$ 64 $->$ 1, 3,521 params) opera sobre la observación cruda (no sobre el latente) y se entrena con MSE contra los retornos descontados $G_t = sum_{l=0} r_{t+l} gamma^l$.

5. *BC regularización selectiva*. Con $lambda = 0.5$, la pérdida total incluye BCE contra los datos mirror-augmented de SmeshBot, $L = L_"actor" + L_"critic" + 0.5 L_"BC"$. Los frames de edge-guard se _down-weight_ por un factor de 0.1 para no reforzar la pasividad central del experto.

6. *Evaluación*. Se juegan 50 partidas para medir el win rate. Si el WR supera al checkpoint anterior, se guarda como nuevo mejor checkpoint.

La recompensa densa (DenseReward) descompone la señal esparza del motor (KO/death) en 15+ términos continuos: daño infligido/recibido, recompensa por KO, penalización por muerte, proximidad al oponente, recompensa de ataque, penalización por no daño, urgencia creciente, presión de borde, combos, presión de hitstun, penalización por fuera del escenario, ataque aéreo, edge-guarding, penalización por persecución fuera del escenario, urgencia de recuperación y control de vuelo.

=== Warm-Start Progresivo

La evolución del agente A2C sigue una cadena de warm-starts donde cada hito aborda una debilidad del anterior:

#block(
  radius: 5pt,
  clip: true,
  stroke: white,
  table(
    align: left,
    stroke: white,
    fill: grayc.lighten(50%),
    columns: (2fr, 3fr, 2fr),
    table.header(hc[Hito], hc[Descripción], hc[Checkpoint]),
    [1. BC base], [Clonación de comportamiento sobre codificador JEPA congelado], [`jepa_aux_bc_frozen.pt`],
    [2. A2C `Smesh-only`], [A2C contra Smesh Bot. Win rate 93% en 3-stock], [`online_a2c_aerial/best.pt`],
    [3. ``A2C currículum` (GRU)`], [Codificador GRU + currículum vs Smesh y Q-Table. 100% dominancia vs QT-RR, pero 20% vs Smesh], [`v2_a2c_gru_curriculum/best.pt`],
    [4. `Curriculum+BC_reg` (MLP)], [Currículum secuencial (5 oponentes) + BC reg. 100% vs todos en 3-stock], [`best_all_opp.pt`],
  )
)

=== Resultados por Hito (3-Stock)

#block(
  radius: 5pt,
  clip: true,
  stroke: white,
  table(
    align: left,
    stroke: white,
    fill: grayc.lighten(50%),
    columns: (2fr, 1fr, 1fr, 1fr, 1fr, 1fr),
    table.header(hc[Agente], hc[Random], hc[Chaser], hc[Smesh], hc[QT-RR], hc[QT-Smesh]),
    [JEPA+Aux+BC (hito 1)], [--], [--], [6%], [0%], [0%],
    [A2C `Smesh-only` (hito 2)], [100%], [100%], [93%], [100%], [0%],
    [`A2C currículum` (GRU, hito 3)], [90%], [100%], [20%], [100%], [0%],
    [*`Curriculum+BC_reg` (hito 4)*], [*100%*], [*100%*], [*96%*], [*100%*], [*100%*],
  )
)

_Análisis de la progresión_:

- *Hito 1 $->$ 2*. El BC solo logra 6% vs Smesh Bot. A2C contra Smesh Bot eleva a 93%. El salto de offline a online es la mejora más grande. Sin embargo, el agente solo vence a un oponente a la vez (0% vs QTable-Smesh).
- *Hito 2 $->$ 3*: El codificador GRU captura dependencias temporales y logra 100% dominancia vs QTable-RR (todas las victorias con 3 stocks intactos), pero es débil vs Smesh Bot (20%). El MLP es mejor vs Smesh (93% vs 20%). El GRU es mejor vs QT-RR (100% dominancia vs 0%). Son perfiles complementarios.
- *Hito 3 $->$ 4*. La combinación de BC regularización + currículum secuencial sobre el MLP completa la conquista. QTable-Smesh sube de 0% a 100%. Cada oponente se domina _completamente_ antes de avanzar al siguiente.

=== Configuración Final

La configuración del agente campeón combina:

- *Codificador congelado* (paradigma V-JEPA 2-AC)
- *Currículum de oponentes*. Random $->$ Chaser $->$ Smesh $->$ QTable-RR $->$ QTable-Smesh
- *BC regularización selectiva* ($lambda = 0.5$) con _down-weight_ de frames de _edge-guard_
- *Datos mirror-augmented* de SmeshBot
- _Recompensas anti-stall_. Urgencia, penalización por no daño, ataque aéreo

Parámetros del agente: 36,100. Checkpoint `best_all_opp.pt`.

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
    table.header(hc[`ID`], hc[Acción], hc[`ID`], hc[Acción]),
    [0], [NONE], [4], [ATTACK],
    [1], [LEFT], [5], [LEFT + ATTACK],
    [2], [RIGHT], [6], [RIGHT + ATTACK],
    [3], [UP], [7], [UP + ATTACK],
  )
)

Se excluyen combinaciones inválidas (left+right, left+up/right+up) para mantener 8 acciones en vez de las 16 teóricamente posibles del espacio binario completo.

== Algoritmo de Entrenamiento

El Q-learning tabular sigue la regla de actualización estándar @sutton2018rl:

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

La tabla Q persiste entre partidas. Una misma instancia de `QTableBot` se reutiliza a lo largo de múltiples enfrentamientos, acumulando experiencia progresivamente. Las tablas entrenadas se serializan como JSON para inspección y reutilización.

== QTableStateOracle

El mapeo de observaciones continuas a estados discretos se expone a través de `QTableStateOracle`, que permite a otros agentes identificar estados explotables o no cubiertos en la tabla Q del oponente. Esto habilita dos capacidades:

- *Inferencia de sesgos*. El agente puede detectar que el oponente Q-Table tiene acciones subóptimas en ciertos estados (ej. nunca ataca en edge_zone=2) y explotarlos.
- *Mirror augmentation*: la función `obs_to_qtable_state_opponent` invierte las coordenadas ($x -> -x$, `facing` -> -`facing`, izquierda <-> derecha), doblando los datos de entrenamiento efectivos para clonación de comportamiento.

== Resultados

El `QTableBot` entrenado supera consistentemente al `SmeshBot` algorítmico (100% de victorias), lo que lo convierte en un oponente de evaluación más exigente. Dos variantes se usan como evaluación:

- *QTable-RR*. Entrenado contra Random Bot, con tabla Q explotable.
- *QTable-Smesh*. Entrenado contra Smesh Bot, con tabla Q más robusta.

Resultados de A2C vs `QTableBot` antes y después de currículum:

#block(
  radius: 5pt,
  clip: true,
  stroke: white,
  table(
    align: left,
    stroke: white,
    fill: grayc.lighten(50%),
    columns: (2fr, 1fr, 1fr),
    table.header(hc[Oponente], hc[A2C (sin currículum)], hc[A2C (con currículum)]),
    [Smesh Bot], [74%], [88%],
    [QTable-RR], [0%], [100%],
    [QTable-Smesh], [0%], [100%],
  )
)

= Planificación Latente (MPC)

Se implementó planificación por modelo predictivo en el espacio latente (CEM @rubinstein1999cem y gradient-based Dream-MPC @hafner2020dreamer), utilizando el `SmeshPredictor` para hacer _rollouts_ y `RewardHead`/`ValueHeadLatent` para evaluar secuencias de acción.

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

Se utilizó una combinación de búsqueda manual guiada y evaluación empírica con 50 partidas por configuración. Dada la naturaleza secuencial del entrenamiento RL (cada iteración depende de la anterior), la validación cruzada tradicional no es aplicable. En su lugar, se evaluó cada configuración con partidas contra todos los oponentes.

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
    [Encoder LR], [1e-4, 3e-5, 1e-5], [3e-5], [LR alto destruye representaciones JEPA. Bajo es estable],
    [Policy LR], [1e-4, 3e-4, 1e-3], [3e-4], [Equilibrio entre convergencia y estabilidad],
    [BC reg weight ($lambda$)], [0.0, 0.1, 0.3, 0.5, 0.7, 1.0], [0.5], [Previene olvido catastrófico sin limitar A2C],
    [Entropy coeff], [0.0, 0.01, 0.02, 0.05], [0.02], [Exploración suficiente sin destruir política],
    [Training iters], [10, 20, 30, 40, 60, 100], [30], [Más de 40 causa sobreajuste y colapso],
    [Encoder freeze], [frozen, unfrozen], [frozen], [Congelar preserva representaciones. Descongelar reduce pico],
    [Currículum order], [Smesh-first, Random-first, 5-opp], [5-opp], [Order Random->Chaser->Smesh->QTable-RR->QTable-Smesh],
    [A2C gamma ($gamma$)], [0.95, 0.99, 0.995], [0.99], [Descuento estándar para episodios cortos],
  )
)

== Overfitting

Se observó sobreajuste significativo después de ~40 iteraciones de A2C con codificador congelado. La política alcanza 100% en evaluaciones de 10 partidas (alta varianza) pero decae a 35% en evaluación de 50 partidas. La configuración óptima de 30 iteraciones evita este problema manteniendo 82% estable en evaluaciones extensas.

Con codificador descongelado (_joint_), el sobreajuste es menor pero el pico de rendimiento también baja (70% vs 82%), lo que confirma el paradigma V-JEPA 2-AC @assran2025vjepa2. Congelar el codificador y entrenar solo los parámetros nuevos produce resultados superiores.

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
    [dx_facing], [Alta], [Distancia al oponente en dirección que mira. Crítica para alcance de ataque],
    [opp_threat], [Alta], [Indica si el oponente está atacando. Determina decisión defensa vs ataque],
    [edge_left / edge_right], [Media], [Distancia al borde del escenario. Relevante para edge-guarding],
    [dvx, dvy], [Media], [Velocidad relativa. Anticipa movimiento del oponente],
    [self_hitstun], [Baja], [Vulnerabilidad propia. Menos informativo que opp_threat],
  )
)

== Análisis de Errores por Segmento

El análisis detallado de las derrotas (14% contra Smesh Bot en 100 partidas) revela que:

- *Todas las derrotas son por timeout*, no por KO directo.
- En el 71% de las derrotas (10/14), el agente no consigue ningún KO (0 KOs).
- El agente inflige entre 150-210% de daño pero no convierte en KO.
- *Patrón*. Smesh Bot se recupera desde fuera del escenario, y el agente falla el _edge-guarding_.

*Causa raíz*. Los datos de BC experto (SmeshBot) contienen 0.3% de frames cerca del borde durante edge-guarding. El experto se queda al centro del escenario (x=0) en 99.7% de estos frames. La BC regularización con estos datos enseña pasividad central durante edge-guarding, no persecución agresiva.

= Comparación de Modelos

Se evaluaron los agentes más representativos de cada familia de modelos contra todos los oponentes en partidas de 3 stocks y 50 encuentros. Los resultados se reportan como win rate (%) del agente (P0) contra cada oponente (P1).

== Hitos

Cada _hito_ representa el mejor resultado alcanzado por cada familia de modelos antes de avanzar a la siguiente:

#block(
  radius: 5pt,
  clip: true,
  stroke: white,
  table(
    align: left,
    stroke: white,
    fill: grayc.lighten(50%),
    columns: (2fr, 1fr, 1fr, 1fr, 1fr, 1fr),
    table.header(hc[Agente], hc[Random], hc[Chaser], hc[Smesh], hc[QT-RR], hc[QT-Smesh]),
    [Smesh Bot], [100%], [100%], [--], [2%], [0%],
    [QTable-RR], [100%], [100%], [100%], [--], [100%],
    [JEPA+Aux+BC], [--], [--], [6%], [0%], [0%],
    [A2C `Smesh-only` (MLP)], [100%], [100%], [93%], [100%], [0%],
    [``A2C currículum` (GRU)`], [90%], [100%], [20%], [100%], [0%],
    [*`Curriculum+BC_reg` (MLP)*], [*100%*], [*100%*], [*96%*], [*100%*], [*100%*],
  )
)

_Leyenda_. `--` indica combate espejo. 50 partidas por celda.

=== Progresión entre Hitos

- *Smesh Bot $->$ QTable-RR*: Incluso el Q-learning tabular más simple supera las reglas _hardcodeadas_. El Q-Table domina a Smesh Bot (100%), confirmando que el aprendizaje online desde experiencia supera la programación explícita.
- *QTable-RR $->$ JEPA+Aux+BC*: La clonación de comportamiento sin entrenamiento online es incapaz de replicar el desempeño del Q-Table. El BC solo logra 6% vs Smesh Bot (vs 100% del Q-Table). La ventaja del Q-Table es que aprende _durante_ el juego. El BC solo imita pero no adapta.
- *JEPA+BC $->$ A2C `Smesh-only`*: El paso de offline a online es el salto más grande: 6% $->$ 93% vs Smesh Bot. El fine-tuning A2C sobre el codificador JEPA congelado añade adaptabilidad que el BC solo no tiene. Sin embargo, el agente solo vence a un oponente a la vez (0% vs Q-Table bots).
- *A2C `Smesh-only` $->$ ``A2C currículum` (GRU)`*: El codificador GRU captura dependencias temporales y logra 100% vs QTable-RR con dominancia total (3 stocks restantes), pero es débil vs Smesh Bot (20%). El MLP es mejor vs Smesh (93% vs 20%). El GRU es mejor vs QTable-RR (100% dominancia vs 0%). Son perfiles complementarios.
- *A2C $->$ `Curriculum+BC_reg` (MLP)*. La combinación de BC regularización + currículum secuencial sobre el MLP completa la conquista. El agente vence a los 5 oponentes, incluyendo QTable-Smesh (0% $->$ 100%). Cada oponente se domina _completamente_ antes de avanzar al siguiente.

=== Composición de Victorias por Stocks Restantes

El win rate por sí solo oculta la _calidad_ de las victorias. Un agente que gana con 3 stocks restantes domina al oponente (_dominancia_), mientras que uno que gana con solo 1 stock restante sobrevivió por poco (_comeback_).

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
    [QTable-RR vs Smesh], [98%], [35], [11], [3], [1], [71%],
    [QTable-RR vs QT-Smesh], [100%], [3], [21], [26], [0], [6%],
    [A2C (MLP) vs Smesh], [96%], [15], [28], [5], [2], [31%],
    [A2C (GRU) vs QT-RR], [100%], [30], [0], [0], [0], [100%],
    [*`Curric+BC_reg` vs Smesh*], [*90%*], [*27*], [*18*], [*0*], [*5*], [*60%*],
    [*`Curric+BC_reg` vs QT-RR*], [*100%*], [*0*], [*0*], [*50*], [*0*], [*0%*],
    [*`Curric+BC_reg` vs QT-Smesh*], [*100%*], [*0*], [*0*], [*50*], [*0*], [*0%*],
  )
)

_Dominancia_ (Dom%) = victorias con 3 stocks restantes / total de victorias. 100% equivale a nunca perder un stock. 0% equivale a ganar siempre por poco.

*Observaciones clave*:

- *Smesh Bot vs Random*. 100% dominancia. El bot algorítmico domina a oponentes débiles sin perder stocks.
- *A2C (GRU) vs QT-RR*. 100% win rate _y_ 100% dominancia. El GRU destruye al Q-Table, nunca pierde un stock. Contrasta con el MLP que también gana 100% pero con 0% dominancia (todas las victorias con 1 stock).
- *`Curric+BC_reg` vs Q-Table bots*. 100% win rate, 0% dominancia. El agente necesita los 3 stocks para ganar. Contra Smesh Bot, en cambio, domina (60%).

#figure(
  image("imgs/stock_dominance.svg", width: 100%),
  caption: [Composición de victorias (3 stocks). Barras apiladas por stocks restantes del agente ganador, agregado sobre todos los oponentes],
)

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
    [S], [QTable-RR], [Domina a todos. 504 estados + Q-learning online son suficientes],
    [A], [`Curriculum+BC_reg`], [100% vs todos en 3-stock, 0% dominancia vs Q-Table bots],
    [B], [A2C `GRU currículum`], [100% dominancia vs QT-RR, pero 20% vs Smesh Bot],
    [C], [A2C `Smesh-only` (MLP)], [93% vs Smesh, 100% vs QT-RR (0% dom), 0% vs QT-Smesh],
    [D], [Smesh Bot], [Supera a bots triviales. 0-2% vs Q-Table bots],
    [E], [JEPA+Aux+BC], [6% vs Smesh Bot. Incapaz contra Q-Table],
    [F], [Random/Chaser Bot], [Piso absoluto de desempeño],
  )
)

= Conclusiones

El presente trabajo demuestra que la combinación de preentrenamiento JEPA con fine-tuning A2C constituye una arquitectura efectiva para agentes en entornos de combate competitivos de baja dimensionalidad. Los hallazgos principales son:

- *El paradigma preentrenar-then-finetune (V-JEPA 2-AC) @assran2025vjepa2 es válido en baja dimensionalidad*. Congelar el codificador JEPA y entrenar solo la política con A2C produce resultados superiores a entrenar todo de forma conjunta.

- *El warm-start progresivo es esencial*. Cada mejora en el agente requiere inicializarse desde el mejor checkpoint anterior. Entrenar desde cero contra 5 oponentes simultáneos solo produce 3-23% contra Q-Table bots. El warm-start progresivo (7 fases) alcanza 100%.

- *El currículum de oponentes es determinante*. El paso de 50% a 100% contra QTable-Smesh se logra exclusivamente reemplazando entrenamiento simultáneo por currículum secuencial. No es un cambio de hiperparámetros sino de estrategia de entrenamiento.

- *La BC regularización estabiliza el aprendizaje multi-oponente*. Sin BC reg, el agente olvida comportamientos expertos cuando se expone a oponentes nuevos ($lambda = 0.5$ sobre datos mirror-augmented de SmeshBot previene el olvido catastrófico).

- *El edge-guarding es el cuello de botella principal*. Todas las derrotas contra Smesh Bot se deben a fallos en la conversión de daño a KO durante edge-guarding, limitados por la distribución del dato experto.

- *El MPC latente complementa pero no reemplaza a A2C*. MPC logra 70% sin entrenamiento online, pero su incapacidad para planificar a largo plazo (5% en 3-stock) lo hace insuficiente como solución independiente.

== Recomendación Final

El modelo elegido es `Curriculum+BC_reg A2C` con codificador JEPA congelado, 30 iteraciones, y 5 oponentes en currículum. Este agente (checkpoint `best_all_opp.pt`, 36,100 parámetros) es el único que derrota a todos los oponentes de evaluación en partidas de 3 stocks, con tasas de victoria de 96-100%.

#bibliography("refs.bib", style: "ieee")
