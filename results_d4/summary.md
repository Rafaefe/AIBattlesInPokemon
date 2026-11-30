# Resultados Deliverable 4

- Modelo base (todos los agentes): `Qwen/Qwen2.5-1.5B-Instruct`, cuda Tesla T4 torch.float32; Analista ajustado: adaptador `rafaefe/qwen2.5-1.5b-gen1-type-analyst-lora` @ `0de62cdead`
- Conjuntos: holdout (semilla 20260927, n=50), orig (semilla 20260830, n=50), test4 (semilla 20261128, n=50)
- Correcto = la accion coincide con max(potencia x precision x STAB x efectividad Gen I), igual que D1-D3

## 1. Exactitud (mismos estados, mismo criterio)

| Sistema | holdout | orig | test4 | all | llamadas/estado | s/estado |
|---|---:|---:|---:|---:|---:|---:|
| D1 B0 prompt directo (baseline) | 40.0% [28–54] | 28.0% [18–42] | 42.0% [29–56] | 36.7% [29–45] | 1.0 | 0.39 |
| H sin modelo (ignora tipos) | 76.0% [63–86] | 54.0% [40–67] | 66.0% [52–78] | 65.3% [57–72] | 0.0 | 0.0 |
| D2 S2 descomposicion | 58.0% [44–71] | 48.0% [35–62] | 48.0% [35–62] | 51.3% [43–59] | 5.15 | 0.37 |
| D3 agentes con recuperacion y Verificador | 80.0% [67–89] | 74.0% [60–84] | 84.0% [72–92] | 79.3% [72–85] | 52.18 | 6.03 |
| Control D4: Analista base de memoria | 52.0% [38–65] | 36.0% [24–50] | 50.0% [37–63] | 46.0% [38–54] | 6.95 | 0.97 |
| D4: Analista ajustado (LoRA) | 84.0% [72–92] | 80.0% [67–89] | 90.0% [79–96] | 84.7% [78–90] | 6.95 | 0.35 |

## 2a. Tests pareados, all (McNemar exacto)

- D4: Analista ajustado (LoRA) vs Control D4: Analista base de memoria: gana 63, pierde 5, p = 7.65e-14
- D4: Analista ajustado (LoRA) vs D3 agentes con recuperacion y Verificador: gana 14, pierde 6, p = 0.115
- D4: Analista ajustado (LoRA) vs D2 S2 descomposicion: gana 60, pierde 10, p = 8e-10
- D4: Analista ajustado (LoRA) vs D1 B0 prompt directo (baseline): gana 76, pierde 4, p = 2.76e-18
- D4: Analista ajustado (LoRA) vs H sin modelo (ignora tipos): gana 39, pierde 10, p = 3.85e-05
- D3 agentes con recuperacion y Verificador vs D1 B0 prompt directo (baseline): gana 69, pierde 5, p = 1.83e-15
- Control D4: Analista base de memoria vs D1 B0 prompt directo (baseline): gana 32, pierde 18, p = 0.0649

## 2b. Tests pareados, test4 (McNemar exacto)

- D4: Analista ajustado (LoRA) vs Control D4: Analista base de memoria: gana 21, pierde 1, p = 1.1e-05
- D4: Analista ajustado (LoRA) vs D3 agentes con recuperacion y Verificador: gana 4, pierde 1, p = 0.375
- D4: Analista ajustado (LoRA) vs D2 S2 descomposicion: gana 22, pierde 1, p = 5.72e-06
- D4: Analista ajustado (LoRA) vs D1 B0 prompt directo (baseline): gana 25, pierde 1, p = 8.05e-07
- D4: Analista ajustado (LoRA) vs H sin modelo (ignora tipos): gana 14, pierde 2, p = 0.00418
- D3 agentes con recuperacion y Verificador vs D1 B0 prompt directo (baseline): gana 22, pierde 1, p = 5.72e-06
- Control D4: Analista base de memoria vs D1 B0 prompt directo (baseline): gana 11, pierde 7, p = 0.481

## 3. El Analista solo: 196 pares, prompt del sistema (no visto en el entrenamiento)

| Analista | correctos | x2 | x1 | x0.5 | x0 | respuestas |
|---|---:|---:|---:|---:|---:|---|
| base | 63/196 (32.1%) | 2/36 | 52/120 | 9/34 | 0/6 | {'normal damage': 97, 'not very effective': 89, 'super effective': 9, 'no effect': 1} |
| finetuned | 190/196 (96.9%) | 31/36 | 120/120 | 33/34 | 6/6 | {'normal damage': 120, 'not very effective': 38, 'super effective': 32, 'no effect': 6} |

Responder siempre 'normal damage' acierta 61.2%.
Errores del Analista ajustado (6): Grass->Rock: 'not very effective' (Gen I x2); Electric->Water: 'not very effective' (Gen I x2); Fighting->Rock: 'not very effective' (Gen I x2); Ground->Rock: 'not very effective' (Gen I x2); Flying->Electric: 'super effective' (Gen I x0.5); Bug->Psychic: 'not very effective' (Gen I x2)

## 4. Diagnostico por agente (150 estados)

| Sistema | hechos ok | siempre x1 | plan incompleto | final != calculadora | llamadas |
|---|---:|---:|---:|---:|---:|
| D3 agentes con recuperacion y Verificador | 91.0% | 66.9% | 28 | 14 | 52.18 |
| Control D4: Analista base de memoria | 40.2% | 66.9% | 28 | 17 | 6.95 |
| D4: Analista ajustado (LoRA) | 97.7% | 66.9% | 28 | 8 | 6.95 |

Ajustado vs control (mismos hechos): corrige 437, daña 10.
Hechos erroneos por tipo defensor: D3 agentes con recuperacion y Verificador: {'Water': 29, 'Ghost': 11, 'Ground': 8, 'Psychic': 7, 'Fighting': 5, 'Fire': 5, 'Bug': 2}; Control D4: Analista base de memoria: {'Psychic': 73, 'Rock': 46, 'Ghost': 45, 'Grass': 43, 'Electric': 40, 'Water': 37, 'Fighting': 29, 'Ice': 29, 'Poison': 26, 'Ground': 25, 'Bug': 19, 'Fire': 18, 'Flying': 13, 'Normal': 1}; D4: Analista ajustado (LoRA): {'Rock': 6, 'Water': 6, 'Electric': 4, 'Psychic': 1}

## 5. Fallos del sistema ajustado (23; control: 81)

- holdout:14 (EASY): eligio MOVE_2, correcto MOVE_3, regret 0.5833 — el Coordinador no eligió el máximo de la calculadora
- holdout:27 (MEDIUM): eligio MOVE_3, correcto MOVE_2, regret 0.311 — plan incompleto
- holdout:35 (HARD): eligio MOVE_2, correcto MOVE_1, regret 0.0104 — plan incompleto
- holdout:11 (EASY): eligio MOVE_4, correcto MOVE_2, regret 0.6131 — hecho de tipo incorrecto: Electric->Water: dijo 'not very effective', Gen I x2
- holdout:39 (HARD): eligio MOVE_4, correcto MOVE_2, regret 0.1667 — el Coordinador no eligió el máximo de la calculadora
- holdout:41 (HARD): eligio MOVE_4, correcto MOVE_1, regret 0.1111 — plan incompleto
- holdout:21 (MEDIUM): eligio MOVE_3, correcto MOVE_1, regret 0.6875 — el Coordinador no eligió el máximo de la calculadora
- holdout:30 (MEDIUM): eligio MOVE_4, correcto MOVE_3, regret 0.2857 — hecho de tipo incorrecto: Grass->Rock: dijo 'not very effective', Gen I x2
- orig:3 (EASY): eligio MOVE_2, correcto MOVE_1, regret 0.5446 — hecho de tipo incorrecto: Electric->Water: dijo 'not very effective', Gen I x2
- orig:50 (HARD): eligio MOVE_2, correcto MOVE_1, regret 0.5625 — el Coordinador no eligió el máximo de la calculadora
- orig:8 (EASY): eligio MOVE_3, correcto MOVE_1, regret 0.5833 — plan incompleto
- orig:29 (MEDIUM): eligio MOVE_4, correcto MOVE_1, regret 0.35 — el Coordinador no eligió el máximo de la calculadora
- orig:38 (HARD): eligio MOVE_3, correcto MOVE_1, regret 0.125 — hecho de tipo incorrecto: Electric->Water: dijo 'not very effective', Gen I x2
- orig:43 (HARD): eligio MOVE_1, correcto MOVE_4, regret 0.7581 — el Coordinador no eligió el máximo de la calculadora
- orig:16 (EASY): eligio MOVE_1, correcto MOVE_4, regret 0.4737 — hecho de tipo incorrecto: Electric->Water: dijo 'not very effective', Gen I x2
- orig:18 (MEDIUM): eligio MOVE_4, correcto MOVE_1, regret 0.2 — plan incompleto
- orig:36 (HARD): eligio MOVE_2, correcto MOVE_1, regret 0.15 — plan incompleto
- orig:10 (EASY): eligio MOVE_1, correcto MOVE_2, regret 0.7173 — hecho de tipo incorrecto: Electric->Water: dijo 'not very effective', Gen I x2
- test4:25 (MEDIUM): eligio MOVE_1, correcto MOVE_2, regret 0.5833 — hecho de tipo incorrecto: Flying->Electric: dijo 'super effective', Gen I x0.5
- test4:33 (MEDIUM): eligio MOVE_1, correcto MOVE_4, regret 0.4345 — el Coordinador no eligió el máximo de la calculadora
- test4:4 (EASY): eligio MOVE_2, correcto MOVE_1, regret 0.6154 — plan incompleto
- test4:5 (EASY): eligio MOVE_2, correcto MOVE_1, regret 0.4444 — plan incompleto
- test4:13 (EASY): eligio MOVE_2, correcto MOVE_4, regret 0.6991 — el Coordinador no eligió el máximo de la calculadora
