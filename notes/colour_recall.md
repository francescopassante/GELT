# Memoria di colore: dove l'attention ha un vantaggio costitutivo, e l'esperimento che lo mostra

Scritta il 2026-12-23, emendata lo stesso giorno scrivendo il codice (§5.2). Continua `attention_edge_principles.md`.
**Fase A eseguita il 2026-12-25: R-COST, l'esito pieno (§5.4).** I numeri di §2–§3 sono del pilota da laptop
(`notes/raw/attention_edge_probes/recall/`). **Il controllo senza reti della fase B ha detto GO (§5.5)**; le reti della fase B sono pronte e non
ancora corse.
Marcatori: [M] misurato, [D] dimostrato, [A] argomentato. Codice della fase A: `gelt/recall.py`,
`scripts/colour_recall.py`, `scripts/colour_recall_readings.py`, `scripts/colour_recall_batch.sh`, `tests/test_recall.py`.

> Una rete statica può avere **capacità** (distinguere molti candidati) oppure **trasferimento** (usare la regola a
> distanze mai viste), non entrambi. L'attention li ha entrambi. In una teoria di gauge non se ne esce allargando le
> chiavi, perché la covarianza ne fissa la dimensione a n_c² − 1.

## 1. Perché l'attention ha vinto altrove

| dominio | che cosa ha deciso | in LGT |
|---|---|---|
| testo, traduzione | il partner si riconosce dal contenuto, a distanza variabile | serve un'etichetta che sopravviva alla distanza: il **colore** |
| audio, allineamento | due sequenze senza coordinate comuni | i link danno già la corrispondenza |
| immagini | poco di costitutivo: a parità di ricetta le convoluzioni pareggiano | è il caso dello 0⁺⁺: locale, con gap |

Il reticolo è già una tabella indicizzata per **posizione**: tutto ciò che si trova per posizione, la convoluzione lo trova
gratis. In pura gauge l'unico contenuto ricco che non sia una posizione è l'orientazione di colore.

## 2. La legge

Un sito ha chiave di colore n(x); tra N candidati trasportati uno solo è il suo partner; si vuole l'etichetta ±1 del partner.

- **Aggregazione statica.** Σ_δ ω_δ s_δ (n·ñ_δ) somma il segnale e N − 1 disturbi. Per il lemma di Schur ogni disturbo ha
  varianza 1/(n_c² − 1), per qualunque orbita con un solo invariante aggiunto [D]:

      R² = 1 / (1 + (N − 1)/(n_c² − 1))

  Nessun parametro libero; verificata per SU(2), SU(3), SU(4) e N = 2…64 [M]. Un'orbita generica di SU(3) ha *due* vettori
  aggiunti indipendenti (N e la parte senza traccia di N²): chi li usa entrambi raddoppia n_c² − 1 [D, M].
- **Perché qui non si rimedia come nel testo.** Di solito si alza la dimensione delle chiavi. Qui ciò che si costruisce in y deve
  trasformare nell'aggiunta per poter essere trasportato, e in SU(2) ogni funzione covariante di un vettore k è k·f(|k|) [D]:
  la chiave resta a 3 componenti. Il softmax ne esce perché è non lineare **prima** della somma.
- In altre parole: la L-CNN è una memoria di Hopfield lineare, GELT una moderna, entrambe nell'aggiunta.

**Limite della legge.** Vale per una lettura lineare di una sola aggregazione. Una statica con molti canali, uno per
gruppo di distanze, e un decodificatore non lineare la supera: 0.88 contro 0.21 a N = 12 [M]. Ma quei canali sono legati alle distanze viste.

## 3. Capacità o trasferimento [M]

Modello giocattolo, N = 12 tra 40 posizioni; il partner non sta mai in 10 di esse durante l'addestramento:

| braccio | parametri | R², distanze viste | R², mai viste |
|---|---|---|---|
| statica, 128 canali (3 semi) | 251k | 0.93 | −0.27 … −0.29 |
| statica, pesi uguali a ogni distanza | 89k | 0.30 | 0.30 |
| attention, solo contenuto (2 semi) | 171 | 0.97 | 0.97 |
| attention, con bias di posizione (2 semi) | 171 | 0.98 | 0.68, 0.69 |

La statica larga va *sotto zero*. **Correzione**: non è perché «cancella» quei siti, come diceva la prima versione, ma perché ha
imparato che il partner non sta lì. È un'inferenza giusta sui dati di training: scommettere sull'etichetta media delle cariche vicine,
senza guardare il colore, dà da solo +0.35 a distanza 1–3 e −0.40 a 4–5 nella geometria della tabella qui sotto [M].
Il test misura quindi un **bias induttivo**: una rete ottimale sui dati di training avrebbe il diritto di fallirlo.

**Classi del repo**, SU(2) 2D, L = 12, R = 5, 10 coppie in singoletto, addestrate con il partner a distanza 1–3, un minuto l'una:

| braccio | DOF | viste (1–3) | mai viste (4–5) |
|---|---|---|---|
| **GELT, RoPE spento** (3 semi) | 3.1k | 0.91, 0.82, 0.89 | **0.91, 0.85, 0.89** |
| GELT com'è | 3.1k | 0.93 | 0.68 |
| GELT, α congelato | 2.2k | 0.64 | −0.18 |
| L-CNN (2 semi) | 18k | 0.80, 0.71 | −0.53, −0.41 |
| L-CNN larga | 102k | 0.64 | −0.35 |
| L-CNN addestrata su 1–5 | 18k | 0.42 | 0.32 |

L'ultima riga è il controllo: vedendo quelle distanze, la L-CNN le impara. È quindi il trasferimento a mancare, non la portata.
Tutti questi addestramenti sono corti (90–770 passi): i valori sulle distanze viste sono provvisori.

**Reticolo più grande, stessi pesi** (L = 20, R = 8, 2.4× candidati, partner a 6–8): GELT 0.50 e 0.58. Trasferisce, ma perde.

## 4. Dove cade in LGT

1. **Più di n_c² − 1 candidati coerenti nel raggio.** Per SU(2) più di 3; lo 0⁺⁺ ne ha 1–3, e infatti è un pareggio. In QCD la soglia
   è 8: lì l'attention dovrebbe servire *meno*.
2. **Etichette magnetiche, non elettriche** [A]. Due cariche in singoletto nella rappresentazione R condividono al più log₂ dim R
   bit, quindi si seleziona tra al più dim R candidati: n_c per i quark, n_c² − 1 per i gluoni, cioè mai sopra la soglia. Le olonomie
   (flussi, vortici non abeliani) sono etichette classiche e non hanno questo tetto.
3. **Un mezzo che conserva il colore** (sonda superata dal §5.3, che usa 2I). Teoria di gauge 3D con gruppo 2T, coppie separate da 6 passi nel campo termico, lettore
   ideale [M]: attention 0.14 e statica lineare 0.04 a β = 3.2; 0.90 e 0.22 a β = 4.0. Il divario si accende con la fase congelata.
   Tra 3.5 e 3.6 partenze fredde e calde differiscono: la transizione è lì vicino ma non è localizzata.
4. **Distanze che cambiano tra addestramento e uso**: volumi piccoli → grandi, lunghezza di correlazione che cresce.

## 5. L'esperimento

### 5.1 Fase A, il meccanismo (codice pronto)

2D, L = 16, R = 6, links di pura gauge Haar, 18 coppie in singoletto N(y) = −T†N(x)T con etichetta ±1, cioè 12 candidati in media.
Addestramento con il partner a distanza 1–3; test a 1–3, a 4–6, a 4 e 24 candidati, e a L = 32, R = 12 (partner a 7–12) con gli stessi pesi.

| braccio | DOF | ruolo |
|---|---|---|
| `gelt0` | 3.1k | GELT con le frequenze del RoPE fissate a 0: legge solo il colore |
| `gelt` | 3.1k | GELT com'è |
| `frozen` | 2.1k | α congelato |
| `lcnn_s`, `lcnn_l` | 3.1k, 103k | la L-CNN del repo, 4 strati, K = 2 |
| `static` | 251k | una aggregazione, 128 kernel liberi, MLP su tutti gli invarianti: il rivale statico più forte |
| `uniform` | 87k | la stessa a pesi uguali: la statica che può trasferire, cioè il tetto delle letture |
| `rule`, `blind` | 0 | la regola di una riga; il solo prior di distanza |

20 000 passi, dati sempre nuovi, checkpoint scelto sulle distanze *viste*; tre rate per braccio al seme 0, poi i semi 1 e 2.

    PARTS=gate    bash scripts/colour_recall_batch.sh   # minuti; stampa le ore per corsa
    PARTS=scout   bash scripts/colour_recall_batch.sh   # 3 corse; si ferma se una statica trasferisce
    PARTS=sweep,main bash scripts/colour_recall_batch.sh
    python scripts/colour_recall_readings.py
    PARTS=su3,density bash scripts/colour_recall_batch.sh   # riportate, non lette

**Letture** (SU(2), 12 candidati, «mai viste» = 4–6; le applica `colour_recall_readings.py`):
- **Validità**. V1: alle distanze viste la miglior statica supera `uniform` di almeno 0.20, cioè ha davvero capacità. V2: addestrata su 1–6,
  la stessa guadagna almeno 0.30 a 4–6, cioè non le manca la portata. Se una delle due fallisce il confronto non si legge.
- **R-COST, vantaggio costitutivo**: `gelt0` ≥ 0.90 in 3 semi su 3; ogni statica ≤ `uniform` dello stesso seme + 0.05 in 3 su 3, e così la
  migliore con il doppio dei passi.
- **R-EFF, solo efficienza**: una statica supera 0.50. L'enunciato in testa a questa nota è falso.
- **R-0**: un seme di `gelt0` sotto 0.70. Tutto il resto: riportato, non letto.
- **Gate** (senza addestramento): la lettura lineare segue la legge entro 0.03. Valori attesi a 12 candidati: 0.22 in SU(2); in SU(3) 0.42 con N,
  0.59 con N e N².

### 5.2 Emendamenti, prima di ogni corsa di produzione

1. **SU(3)**: la chiave del pilota (3zz† − 1) tradisce il partner, perché Tr N³ ha segni opposti sui due membri. È la stessa fuga che
   aveva invalidato il primo pre-flight dei flussi. Ora la chiave è di tipo (1, 0, −1), per cui ogni Tr Nᵏ è uguale su tutte le cariche (un test).
2. **L-CNN a 4 strati**: con 3 e K = 2 non vede 12 degli 84 siti, tra cui (3,3) e (1,5), e avrebbe perso per portata. Nel pilota
   (R = 5) il problema non c'era.
3. **Il doppio dei passi**: la prima versione chiedeva che il valore «non salisse di più di 0.05», e sarebbe fallita anche per un passaggio
   da −0.5 a −0.3. Ora si confronta con `uniform`.
4. **V1 e V2** sono nuove, e rendono la lettura più severa. Nuovi anche i bracci `static`, il rivale più forte, e `blind`.

### 5.3 Fase B, la fisica (riscritta il 2026-12-25; controllo eseguito, §5.5)

**Domanda.** Il vantaggio dell'attention si accende nella fase in cui il colore è coerente, e solo lì?

**Sistema.** Teoria di gauge 3D euclidea con gruppo 2I (120 elementi), azione di Wilson, tempo sull'asse 0. A β piccolo confina, a β grande è
in una fase congelata, topologicamente ordinata. La coppia nasce τ = 2 slice nel passato: i due colori sono legati dal cammino
giù per 2 link temporali, lungo la slice t − 2, e di nuovo su. **La rete vede solo la slice t.** Il colore che recupera è quello
originale ruotato da un loop chiuso r × τ, e la sovrapposizione media è il **loop di Wilson aggiunto** (un test lo verifica sito per sito).
Quanto colore sopravvive è quindi una proprietà della fase, non del lettore. Le reti restano quelle 2D della fase A, allo stesso costo.

**Che cosa è cambiato rispetto alla prima versione, prima di ogni corsa sulla V100**:
1. *La soglia «GELT meno la miglior statica ≥ 0.40» non era raggiungibile*: alle distanze viste le statiche arrivano a 0.98 (§5.4). Il divario
   si legge alle distanze **mai viste**, contro l'unica statica che trasferisce.
2. *Il cammino della coppia non sta più nella slice che la rete legge*: lì si sarebbe potuto enumerare.
3. *Le chiavi stanno su un'unica orbita del gruppo*, i 30 assi binari. Con chiavi continue il partner si riconosce perché la sua chiave è una
   delle 60 immagini ruotate, qualunque sia l'olonomia. Prezzo: due cariche estranee possono avere lo stesso colore, e il tetto di R² è ≈ 0.84.
4. *2I al posto di 2T*: con i 6 colori di 2T il tetto è 0.46 e il divario non supera ≈ 0.2.

**Controllo senza reti**, `scripts/thermal_recall_gate.py`. Due lettori con uno o due numeri fittati a distanza 1–3 e letti a 4–6: «attention»
(softmax con una pendenza) e «lineare» (una somma statica a pesi uguali). Divario = differenza dei loro R². Si procede solo se valgono tutte:
- **E**: a β = 9 e β = 12 partenza fredda e calda concordano sulla densità di flusso (3σ oppure 0.01).
- **T**: le partenze miste localizzano la transizione, dal 10% al 90% di catene congelate in Δβ ≤ 0.4.
- **S**: divario ≤ 0.15 a β = 9 e, tolto lo 0.09 che la rete `uniform` guadagnava sulla lineare in fase A, ≥ 0.40 a β = 12.
- **J**: almeno metà della variazione da β = 9 a 12 avviene attraverso la transizione. Altrimenti è rumore che cala in modo regolare, non un
  segnale della fase.

      python scripts/thermal_recall_gate.py              # V100; si interrompe e riprende
      python scripts/thermal_recall_gate.py --mode=read  # solo il verdetto

**Che cosa si sa già** (sonda da laptop, 4 catene, `notes/raw/attention_edge_probes/recall/thermal_probe_2026-12-25.txt`), a distanza 4–6 e τ = 2:

| β | densità di flusso | colore sopravvissuto | attention | lineare |
|---|---|---|---|---|
| 9 | 0.46 | 0.18 | 0.09 | −0.01 |
| 10 (partenza fredda) | 0.04 | 0.91 | 0.58 | 0.17 |
| 12 | 0.004 | 0.99 | 0.79 | 0.21 |

Le partenze miste mettono la transizione tra 9.6 e 9.8. Gruppo, τ e griglia sono stati scelti **dopo** aver visto questi numeri: il controllo
sulla V100 li conferma con statistica vera, non è una previsione alla cieca. J è il solo criterio non ancora sondato.

**Le reti**: §5.5.

**Stime soggettive, prima delle corse**: R-COST ≈ 85%; fase B, data A, ≈ 65%; battere la regola classica ≈ 0.

### 5.4 Esito della fase A (V100, 2026-12-25): R-COST

Verbatim in `notes/raw/colour_recall_readout_2026-12-25.txt`. SU(2), 12 candidati, tre semi, media ± dispersione tra semi:

| braccio | DOF | viste (1–3) | **mai viste (4–6)** | L = 32, partner a 7–12 |
|---|---|---|---|---|
| `gelt0`, GELT senza RoPE | 3.1k | 1.000 | **1.000 ± 0.000** | 0.999 |
| `gelt`, GELT com'è | 3.1k | 1.000 | **0.994 ± 0.008** | 0.814 ± 0.083 |
| `frozen`, GELT con α congelato | 2.3k | 0.933 | −0.948 ± 0.146 | – |
| `lcnn_s` | 3.1k | 0.978 | −0.425 ± 0.081 | (non vede oltre 8) |
| `lcnn_l` | 103k | 0.997 | −0.501 ± 0.185 | (non vede oltre 8) |
| `static` | 273k | 0.983 | −0.608 ± 0.062 | – |
| `uniform`, il tetto di chi trasferisce | 87k | 0.311 | 0.301 | 0.051 |
| `rule` | 0 | 1.000 | 1.000 | 1.000 |

- **Capacità o trasferimento** regge su quattro famiglie statiche fino a 90 volte i parametri: chi ha capacità non trasferisce, e chi
  trasferisce (`uniform`) si ferma a 0.30. Raddoppiare i passi della migliore non cambia nulla (−0.577 rispetto a `uniform`).
- **La causa è il peso dipendente dal contenuto.** `frozen` è la stessa rete di `gelt`, con la sola α resa fissa: da 0.994 a −0.948.
- **Il RoPE non toglie il risultato.** Il pilota dava 0.68 per GELT com'è, ma era addestramento corto. A distanza 6 perde l'1%, sul reticolo
  grande scende a 0.81. Quindi non è solo «per costruzione»: questa versione *può* leggere la distanza.
- **Controllo di portata (V2), un seme.** La L-CNN addestrata su 1–6 arriva a 0.86 a distanza 4–6: impara, ma con tutti gli esempi resta sotto
  GELT che quelle distanze non le ha mai viste.
- **Contro la regola di una riga è un pareggio**, come previsto.

Da tenere presente:
- Rate non racchiusi per `frozen`, `lcnn_s`, `static` e `uniform`. Il verdetto non ne dipende: alle distanze mai viste ogni statica con capacità è
  negativa a **tutti** i rate provati, e per `frozen` un rate più alto migliora le viste e peggiora le altre.
- A rate 3e-2 entrambe le GELT raggiungono ≈ 0.999 e poi **collassano a zero** prima della fine; le salva la scelta del checkpoint. La L-CNN larga a
  1e-2 finisce in nan. Nessuna delle due è stabile a rate alto.
- Tre semi contro tre, intervalli disgiunti: il test di permutazione esatto non scende comunque sotto p = 0.10 per coppia di bracci.
- SU(3) e le altre densità di addestramento non sono state corse.

### 5.5 Fase B: il controllo dice GO, e le reti (letture fissate il 2026-12-25, prima di ogni addestramento)

**Controllo** (V100, verbatim in `notes/raw/thermal_recall_gate_2026-12-25.txt`), τ = 2, partner a 4–6:

| β | partenza | densità di flusso | colore sopravvissuto | attention | lineare |
|---|---|---|---|---|---|
| 9.0 | fredda / calda | 0.458 / 0.458 | 0.20 | 0.07 | −0.01 |
| 9.6 | mista | 0.327 | 0.35 | 0.08 | 0.03 |
| 9.8 | mista | 0.060 | 0.88 | 0.55 | 0.18 |
| 12.0 | fredda / calda | 0.006 / 0.009 | 0.99 | 0.81 / 0.77 | 0.21 |

La transizione sta tra 9.7 (6% di catene congelate) e 9.8 (100%). Tutti e quattro i criteri passano; J è al 63%.

**Correzione al criterio, che il risultato rende più netto.** La media delle etichette di *tutti* i candidati, senza guardare il colore, dà da sola
R² = 1/N ≈ 0.09 a ogni distanza [M]. Il lettore lineare non la contiene. Nella fase confinata il lettore «attention» fa 0.07–0.08, cioè **non più di
chi ignora il colore**: lì il vantaggio da colore è nullo, non 0.08. La rete `uniform` contiene già quel fondo (è lo 0.09 in più della fase A) ed è
il termine di paragone giusto.

**Le reti.** Stesso script della fase A (`colour_recall.py --group=2I --beta=…`), stesse reti, loss, batch e test. Differenze:
- i campi sono 2I in equilibrio, 64 catene indipendenti per training, validazione e test, con cariche sempre nuove;
- `gelt` e le L-CNN vedono anche **P − 𝟙** della slice. Con P, che vale ≈ 𝟙 ovunque, la L-CNN esplodeva in 20 passi: sarebbe stato un rivale azzoppato;
- β = 9, **9.6**, 9.8, 12. Il controllo proponeva 9.7, ma lì 2 catene su 32 sono già congelate: non è una fase sola;
- rate presi dalla fase A, senza sweep; 8000 passi;
- in più il **lettore** classico a due numeri (pendenza e guadagno, fittati a 1–3).

**Letture**, alle distanze mai viste, in ogni seme su tre; Δ = R²(`gelt0`) − R²(`uniform`):
- **OFF**: Δ ≤ 0.10 a β = 9 e 9.6.
- **ON**: Δ ≥ 0.20 a β = 9.8 e ≥ 0.40 a β = 12.
- **JUMP**: almeno metà della variazione da 9 a 12 cade tra 9.6 e 9.8 (medie sui semi).
- **STATIC**: nessun'altra statica supera `uniform` + 0.05, a nessuna β.
- Tutte e quattro → **R-PHASE**: il vantaggio dell'attention si accende con la fase in cui il colore è coerente. Altrimenti si dice quale manca.

Riportato e fuori dal verdetto: GELT contro il lettore classico, appaiato sulle stesse slice. Se GELT fosse avanti a ≥ 3σ in ogni seme, il passo
successivo sarebbe **rafforzare il lettore** (trasporto per cammini separati, pesi sul flusso), non annunciare un vantaggio: è lo schema di
`flux_decoding.md` §7 e di S0.

    PARTS=fields,scout bash scripts/thermal_recall_batch.sh   # si ferma se a β = 12 GELT non impara
    PARTS=main         bash scripts/thermal_recall_batch.sh
    python scripts/thermal_recall_readings.py

**Attese, dai numeri del controllo**: Δ ≈ 0 a 9 e 9.6, ≈ 0.29 a 9.8, ≈ 0.50 a 12; JUMP ≈ 60%, il criterio con meno margine. Probabilità
soggettiva di R-PHASE ≈ 70%.

**Che cosa vorrebbe dire.** Il segnale è il loop di Wilson aggiunto, che un fisico misura direttamente: la rete non scopre la transizione. Direbbe
*quando* l'attention serve in una teoria di gauge: quando il mezzo conserva il colore. Il gruppo è discreto; SU(2) pura non ha questa fase.

## 6. Che cosa non dice

- **Contro il metodo classico è un pareggio nel migliore dei casi**: la regola di una riga fa 1.000 nel pilota. Il doppio vantaggio resta chiuso.
- Per `gelt0` metà del risultato è per costruzione: senza RoPE, i pesi non leggono la distanza. La parte empirica è che GELT *impara* la
  regola, che la impara anche con il RoPE (§5.4), e che una L-CNN larga e ben addestrata non trova una via d'uscita.
- Chi fallisce alle distanze mai viste non sbaglia: usa un prior vero sui dati di training (§3). R-COST dice quale architettura porta la
  regola fuori da quei dati, non quale li descrive meglio.
- Una rete a messaggi con un MLP sugli invarianti di coppia prima della somma trasferirebbe anche lei: è attention senza softmax. Il
  vantaggio è della **non linearità di coppia**, non del softmax.
- In profondità «capacità o trasferimento» è un argomento, non un teorema: il pilota prova L-CNN a 3 strati.
- Il compito è costruito, come le sorgenti statiche: misura un meccanismo, non un osservabile della tesi.
