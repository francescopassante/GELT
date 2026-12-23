# Memoria di colore: dove l'attention ha un vantaggio costitutivo, e l'esperimento che lo mostra

Scritta il 2026-12-23, emendata lo stesso giorno scrivendo il codice (§5.2). Continua `attention_edge_principles.md`.
**Nessuna corsa di produzione esiste**: i numeri sono di un pilota da laptop (`notes/raw/attention_edge_probes/recall/`).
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
3. **Un mezzo che conserva il colore.** Teoria di gauge 3D con gruppo 2T, coppie separate da 6 passi nel campo termico, lettore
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

### 5.3 Fase B, la fisica (da scrivere, solo se A passa)

3D, gruppo 2T, β da 3.2 a 4.0, partenze fredde e calde, coppie create in un sito e separate da un cammino casuale nel campo termico.
Domanda: il vantaggio dell'attention si comporta come un segnale della fase in cui il colore è coerente?
Lettura: a 6 passi, GELT meno la miglior statica ≤ 0.15 a β = 3.2 e ≥ 0.40 a β = 4.0.

**Stime soggettive**: R-COST ≈ 85%; fase B, data A, ≈ 65%; battere la regola classica ≈ 0.

## 6. Che cosa non dice

- **Contro il metodo classico è un pareggio nel migliore dei casi**: la regola di una riga fa 1.000 nel pilota. Il doppio vantaggio resta chiuso.
- Metà del risultato è per costruzione: senza RoPE, i pesi di GELT non leggono la distanza. La parte empirica è che GELT *impara* la
  regola, e che una L-CNN larga e ben addestrata non trova una via d'uscita.
- Chi fallisce alle distanze mai viste non sbaglia: usa un prior vero sui dati di training (§3). R-COST dice quale architettura porta la
  regola fuori da quei dati, non quale li descrive meglio.
- Una rete a messaggi con un MLP sugli invarianti di coppia prima della somma trasferirebbe anche lei: è attention senza softmax. Il
  vantaggio è della **non linearità di coppia**, non del softmax.
- In profondità «capacità o trasferimento» è un argomento, non un teorema: il pilota prova L-CNN a 3 strati.
- Il compito è costruito, come le sorgenti statiche: misura un meccanismo, non un osservabile della tesi.
