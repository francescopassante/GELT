# Dove può servire l'attention in LGT: formalizzazione, principi primi, esperimenti

Scritta il 2026-12-23. Continua `attention_edge_search.md` e `flux_decoding.md`.

**Aggiornamento, stesso giorno: S0 è fallito (E1). La ricerca del doppio vantaggio è chiusa.**

**Terzo giro, stesso giorno: §8. Il dilemma regge anche spinto al massimo; il vincolo che non si supera è la rete statica, non il metodo classico.**

**Risposta.** Non ho trovato nessun ambito in cui l'attention sia insieme migliore del metodo classico e
della convoluzione. Prima di S0 le stime più alte erano intorno al 5%. Ho trovato però *perché*, in una forma che si può
verificare, e un regime in cui il vantaggio sulla convoluzione è grande e prevedibile.

> L'attention batte i pesi statici solo se l'evidenza è **lontana, sparsa, coerente sotto trasporto e
> dell'arità dei suoi token**. All'equilibrio, in LGT di pura gauge, quell'evidenza non c'è. Quando c'è, lo
> score che la legge è una funzione di pochi numeri, e quella funzione *è* il metodo classico.

**Come leggere i numeri.** Ogni affermazione è marcata [M] misurata, [D] dimostrata, [A] argomentata, [L] letteratura.
I probe nuovi sono da laptop, sotto il minuto e quasi sempre con un seme: bastano a scartare un'idea, non a
citare un numero in tesi. Script e output: `notes/raw/attention_edge_probes/principles/`. Le probabilità sono stime
soggettive. Il lavoro è stato fatto con otto sotto-agenti in due giri: sei angoli indipendenti, poi un agente
sull'unico buco rimasto e un referee ostile.

---

## 1. Che cosa è stato ottenuto finora

**Definizioni.** Un layer aggrega i vicini trasportati, W̃_j(x,δ) = T_δ(x) W_j(x+δ) T_δ†(x), con pesi:

- *statici* (L-CNN): costanti ω_{ijδ}, più gate su tracce locali;
- *attention* (GELT): α_δ(x) = softmax_δ Re Tr[Q†(x) K̃(x,δ)], cioè dipendenti dalla configurazione e **relazionali**
  (leggono insieme x e x+δ).

Per un compito, sia R l'errore del miglior rappresentante di ciascuna famiglia a parità di risorse. Servono entrambi:
**E_S = R(statica) − R(attention) > 0** e **E_C = R(classico) − R(attention) > 0**.

| compito | contro la statica | contro il classico | che cosa chiude il caso |
|---|---|---|---|
| 0⁺⁺, K = 1 | pari: \|corr\| 0.985, ΔL = −0.0032 ± 0.0012 | dietro `shapes_sm` di 0.018 ± 0.004 (4 livelli); pari a `full` con 7 livelli | ottimo lineare |
| 0⁺⁺*, K = 8 | pari: ΔΣÊ = −0.009 ± 0.017 | dietro `full` di 0.085–0.103 | ottimo lineare |
| funzionale d'onda del vuoto | pari; L-CNN avanti di 0.0003 ± 0.0001 | **avanti**: ε da 0.020 a 0.007 | loop a coefficienti costanti |
| W⁴ˣ⁴ in 1+1D | **dietro** di 16× in MSE | – (formula esatta) | forma fissa |
| vortici Z₂; trasferimento in β | pari (−0.073 ± 0.051); nullo | avanti sull'algoritmo locale | etichetta unica |
| log det, SU(2) 2D | **dietro** (0.602 contro 0.488) | avanti su 20 loop | sviluppo in loop |
| smearing contro HYP | pari o poco avanti | avanti sul criterio di HYP, nulla a valle | – |
| precondizionatore di Dirac | pari con statica più forte | – | la deflazione è già attention |
| decodifica di flussi D(G) | **avanti** (0.59 contro 0.26) | pari alla regola a mano | evidenza a coppie |
| sincronizzazione SU(2) | **molto avanti** (solo laptop) | avanti di 0.3–2.2° a IRLS con 12 partenze, dietro a IRLS con più partenze e al Monte Carlo | ricerca globale (E1) |
| codice torico, Z₃₁ | pari o dietro | **avanti** sul matching | errori vicini |
| target costruito T2 | **avanti** sul frozen, 6/6 | – | costruito apposta |
| code della distribuzione, 20k configurazioni | avanti: 0/5 contro 5/7 fallimenti, p = 0.027, post hoc | più puro del GEVP a 4 livelli, non di `full` | attribuzione aperta |

Nessuna riga ha i due segni positivi in modo solido. La sola che li ha sulla carta è l'ultima: è post hoc e non si sa
se il merito sia dell'attention o della normalizzazione.

---

## 2. Perché: cinque enunciati

**P1. Informazione sul partner [D, con le ipotesi scritte].** Azione positiva per riflessione tra slice vicine, vuoto
unico. Sia a un'etichetta covariante con K valori nella slice 0 al sito x, e B tutto ciò che sta a distanza temporale ≥ r,
trasportato lungo la linea retta. Allora

  I(a; B) ≤ log(1 + χ²),  χ² ≤ (K−1) e^(−2Mr),

con M l'energia minima, sopra il vuoto, di una sorgente statica nelle rappresentazioni portate dall'etichetta
(per SU(N) l'aggiunta: il gluelump, ≈ 0.87 GeV cioè ≈ 0.23 fm [L, 2306.09902]). Vale anche per evidenza *collettiva*.
- Controllo esatto su S₃ e Q₈: il limite regge in 25 punti su 25 [M].
- **Limiti.** Per etichette continue K−1 va sostituito dalla somma sulle rappresentazioni. Non copre le medie sui cammini
  né lo smearing lungo la separazione. Se si condiziona alla presenza di un flusso raro diventa log(1 + χ²/P(flusso)),
  molto più debole.

**P2. Misura in SU(2) 4D [M].** Bit che la direzione aggiunta in x porta su quella del vicino trasportato
(8⁴, 6 configurazioni, un solo piano di placchetta):

| link, geometria | r = 1 | r = 2 | r = 3 | r = 4 |
|---|---|---|---|---|
| sottili, β = 2.4, nel piano / trasversa | 0.004 / 0.011 | 0 / 0 | 0 / 0 | 0 / 0 |
| APE6, β = 0 (Haar) | 0.63 / 0.60 | 0.04 / 0.03 | 0.001 | 0 |
| APE6, β = 2.3 | 1.29 / 1.60 | 0.19 / 0.35 | 0.01 / 0.06 | 0 / 0.008 |
| APE6, β = 2.4 | 1.35 / 1.78 | 0.21 / 0.45 | 0.01 / 0.10 | 0 / 0.02 |

Lo zero è entro ≈ 4·10⁻⁴ bit. Sui link sottili anche una regressione su 42 placchette lontane dà R² ≤ 10⁻⁴ da r = 2:
manca pure l'informazione lineare collettiva. Con lo smearing l'informazione arriva a r ≈ 3, ma sta tutta dentro
l'impronta dello smearing; quanta sia fisica resta non risolto.

**P3. L'ottimo è uno sviluppo in loop con coefficienti costanti [A].** Per smearing, control variate, flussi
trivializzanti e attese condizionate l'oggetto ideale è il risolvente di un generatore locale L, e
L W_C = −c|C| W_C + β Σ(±)W_{C∘p} + splitting: i coefficienti dipendono dalla forma del loop, mai dalla configurazione.
È ciò che rappresenta una L-CNN. Nel sampling con azione locale il selettore ottimale è una softmax su pesi *noti in
forma chiusa* (heat-bath, proposte locally-balanced): non c'è nulla da imparare.

**P4. Arità [M in un modello giocattolo, A in generale].** Se l'evidenza è a coppie, una testa la legge. Se è a terne
(abc = 1), ogni coppia presa da sola è indipendente per etichette Haar, e la prima softmax è cieca. Recupero del dato
del partner tra 16 candidati, accuratezza, un seme:

| evidenza | attention sui siti | 2 strati | attention sulle *coppie* | statica forte |
|---|---|---|---|---|
| a coppie | **0.997** | 0.970 | 0.603 | 0.816 |
| a terne | 0.635 | 0.650 | **0.992** (513 par.) | 0.600 |

Vince l'attention i cui token hanno l'arità dell'evidenza. Quella testa è la regola di enumerazione classica.

**P5. Il vantaggio sulla statica è efficienza, non espressività [M + A].** Una rete statica con un canale per offset
contiene la soluzione, e la profondità sostituisce la larghezza. In pratica impara peggio: servono almeno 2–6 volte più
campioni [M]. In un altro pilota, allargare un'aggregazione statica generica da 8 a 512 canali non la migliora
(≈ 0.55 con 64 candidati, contro 0.99 dell'attention): a quel budget il limite è l'addestramento.

**La curva che riassume tutto [M].** Stesso compito a coppie, con rumore sull'etichetta. Ogni riga ha la sua informazione
per coppia e il suo limite di Bayes (per individuare un partner su 16 servono ≈ 4 bit):

| bit per coppia | Bayes | attention | statica forte | vantaggio |
|---|---|---|---|---|
| 8.15 | 0.990 | 0.987 | 0.759 | 0.23 |
| 4.26 | 0.892 | 0.896 | 0.699 | 0.20 |
| 1.92 | 0.723 | 0.726 | 0.663 | 0.06 |
| 0.21 | 0.615 | 0.609 | 0.610 | 0 |

L'attention **satura il limite di Bayes** senza conoscere la legge del rumore, e il vantaggio si spegne con i bit.
È coerente con i successi (flussi, sincronizzazione) e con i pareggi all'equilibrio. Lì i bit sono zero da r = 2 sui link
sottili; sugli input smeared, quelli dello 0⁺⁺, ne restano a r ≤ 3, ma non c'è una folla di candidati tra cui scegliere
(stima euristica: 1–3 al massimo in D = 2–4). Spiega anche perché il metodo classico non si batte: con legge nota il
classico *è* il limite di Bayes.

---

## 3. Mappa dei domini esaminati

| dominio | perché cade | base |
|---|---|---|
| **Sampling, freezing** | selettore ottimale già in forma chiusa; con i fermioni l'oracolo guadagna solo ×1.4 (Schwinger, L = 12) | M |
| flussi, blocchi condizionati | la proposta ottimale dipende solo dal bordo; coefficienti costanti | A |
| cluster, worm | scelta locale più algebra lineare; per SU(N) nessun candidato | A |
| **Rumore**: control variate, contorni, multilevel | P3; il guadagno c'è ma è statico | A, M in U(1) |
| importance sampling delle sorgenti, contrazioni di Wick | guadagno O(1); varianza ≈ n!(π/4)ⁿ | A |
| **Segno**: θ, densità finita, tempo reale | fase estensiva e locale, oppure informazione dentro il cono di luce | A |
| **Materia, stati quantistici neurali** | il partner è scritto nelle stringhe; pesi statici ≥ softmax su J1-J2 (2405.18874); L-CNN ≤ ViT in energia su Z₂ con materia, 2.8σ sommando (2602.13192) | L, M piccolo |
| barioni Z₃ (niente Pfaffiano) | il filtro ED *non* chiude: a J = 1 solo 0.58–0.74 del peso ha triplette leggibili (Z₂: 0.76–0.84), e il segno conta il 12–18%. Ma è evidenza a terne: P4 dice che l'attention non aiuta | M, A |
| **Parole di Wilson**, equazioni dei loop | il partner è «stesso sito», relazione nota: grafo a mano 0.81, attention 0.62; idea già pubblicata (2510.24494) | M, L |
| potenziali a molte sorgenti | pochi token, abbinamento minimo | A |
| **Inferenza**: terne di flussi | l'enumerazione trova il 97% delle terne a σ = 0.1 | M |
| tracking di flussi con letture rumorose | conoscere i tassi vale ≤ 0.07 su un EM di poche righe | M |
| surface code, qLDPC | la convoluzione batte l'attention (2604.08358) | L |
| **Funzionali costosi**: azione di punto fisso | risposta fissa: una sola mappa spiega il 99.9% (β = 6), 90% (β = 2) | M |
| modi bassi di Dirac | sparsi e mobili, ma basta più portata statica; 20 passi di Lanczos danno 0.94 contro 0.76 | M |
| log det con topologia (U(1) 2D) | risposta densa; la carica non aggiunge nulla ai bilineari statici | M |
| gauge fixing globale | ricerca vetrosa, come la sincronizzazione | A |

---

## 4. Esperimenti

### E1. Il doppio vantaggio: l'ultima porta — ESEGUITO, FALLITO (2026-12-23)

    PARTS=gate,scout bash scripts/sync_batch.sh

È lo scout S0 di `attention_edge_search.md` §8, con letture già fissate lì. È il solo caso in cui il verdetto dipende
ancora dalla durata dell'addestramento. S0 passa con probabilità ≈ 25%; un SÌ completo (avanti a `loops`, `lcnn` e
`starts12`) ≈ 5%. **Se S0 fallisce, la ricerca del doppio vantaggio si chiude.**

**Esito: S0 FAILED** (V100; output in `notes/raw/sync_s0_readout_2026-12-23.txt`, tabella in `attention_edge_search.md` §8).
Le medie dell'attention sono avanti a `starts12` (−0.3°, −2.2°, −5.4° a p = 0.60, 0.65, 0.70), ma la soglia dei 3σ non è
raggiunta a entrambi i p. E il margine a p alto non è un vantaggio: un classico che cerca di più, senza conoscere né la
verità né la legge del rumore, guadagna altrettanto (72 varianti: −1.1, −3.1, −5.4) o di più (con 40 ripartenze: −1.8, −4.3,
−10.3; verifica post hoc su 400 grafi). La parte `main` non si esegue.

**Correzione al §2.** Qui l'ostacolo non è che la regola «usa già tutta l'evidenza»: attention e `starts12` sono entrambe lontane
dal limite (12.0 e 22.6 contro 8.0 e 11.4). Manca la **ricerca globale**, che si compra con ripartenze o Monte Carlo e che
l'attention non fornisce.

### E2. La curva «vantaggio contro bit» su un vero campo di gauge (il risultato da costruire)

Porta la tabella finale del §2 dal modello giocattolo al reticolo. Dimostra il vantaggio sulla **convoluzione** e ne
misura la causa. Non promette di battere il classico: prevede che lo eguagli.

- **Sistema.** Materia aggiunta n(x) ∈ S² su N_c siti casuali della palla L1; link = pura gauge Haar × exp(iσ n·τ) su ogni
  link. Il partner di x è n(y) = −Ad(T†)n(x), fissato prima del rumore. Lungo un cammino di r link ⟨P_ℓ(cos)⟩ ≈ exp(−2ℓ(ℓ+1)σ²r):
  I(r, σ) e il limite di Bayes si calcolano, a geometria e N_c fissi. È la manopola più pulita: densità dei flussi o
  riequilibrio locale cambiano insieme coerenza, numero di candidati ed esistenza del partner.
- **Bracci.** GELT; GELT con α congelato; L-CNN e aggregazioni statiche con K = N_c, V, 3V canali (V = offset); una
  statica profonda; la regola di Bayes. Stesso numero di cammini per tutti.
- **Piano.** 4 σ × 4 bracci × 3 semi = 48 addestramenti brevi; il costo si legge dal primo. Poi il blocco di arità: terne con
  etichette Haar, attention sui siti, attention sulle coppie, statica, enumerazione.
- **Metrica.** Cross entropy in nat sopra Bayes, contro il numero di campioni.
- **Letture, fissate ora.**
  - *Meccanismo*: GELT entro il 5% di Bayes a ogni σ, 3 semi su 3.
  - *Vantaggio*: con I ≥ log₂N_c la miglior statica ha almeno 2× l'eccesso di GELT a pari campioni. Se la statica con K ≥ V
    arriva entro il 5%, il risultato è «efficienza campionaria» e si cita il rapporto.
  - *Legge*: il divario è monotono in I e nullo per I → 0.
  - *Arità*: a terne, GELT = statica entro gli errori e attention sulle coppie ≈ Bayes.
  - **Falsificata** se GELT resta avanti alla statica con I ≈ 0, o se batte la statica a terne senza token di coppia.
- **Probabilità** che meccanismo, vantaggio (anche solo campionario) e legge passino: ≈ 65%.

### E3. L'ancora all'equilibrio: α congelato sullo 0⁺⁺ (script pronto)

    bash scripts/frozen_alpha_batch.sh

È l'ablazione diretta dell'attention sul risultato fisico della tesi e non è mai stata fatta. Previsione da P1–P3: **nulla**.
Con E2 mette sulla stessa figura il punto di equilibrio. Se invece GELT vincesse a ≥ 3σ, P1–P3 non
coprirebbero il caso fisico e la ricerca si riaprirebbe da lì. Letture già nello script.

### E4. Di chi sono le code pulite? (≈ 32 h, facoltativo)

L'unico vantaggio misurato su una quantità fisica (L31). Prima la L-CNN con e senza pre-norm covariante, 8 addestramenti per
braccio, stratificati per ensemble, tutti su una catena nuova da 20k. 0/8 contro 5/8 fallimenti dà p = 0.026. Se la norma
cura le code, il merito è della normalizzazione e il punto si chiude; solo altrimenti si passa a GELT congelato contro GELT.
Va ancora scritta l'opzione pre-norm in `gelt/lcnn.py`. Attesa: è la norma.

### Fuori dal tema, ma con guadagno reale: control variate di Stein a strati (senza attention)

Per ⟨A(0)B(Δ)⟩ si sottraggono immagini di Stein di loop costruite solo con link vicini a B che A non tocca (e viceversa):
stimatore esatto, applicabile a ensemble già salvati. In U(1) 3D, con 45 coefficienti, Var scende a 0.28 (β = 1.5) e 0.06
(β = 2.2), quanto un multilevel da ≈ 5 e ≈ 19 sotto-sweep [M]. **SU(2) non è provato.** Filtro: rapporto di varianza su ens0
con strato di 3–4 slice; > 0.5 si ferma, ≤ 0.2 si misura il correlatore. In pura gauge il multilevel resta probabilmente
migliore; interessa con i fermioni. Precedente vicino: 2603.02984.

**Non proposti**: barioni Z₃ (P4), selezione di parole per il bootstrap reticolare (3–5%, ma prima serve una settimana di
codice), tracking di flussi, azione di punto fisso.

---

## 5. Il filtro, prima di scrivere codice di addestramento

Fermarsi al primo «sì». Ogni passo costa minuti.

1. Ridge o GEVP su un piccolo span raggiunge già la precisione? → ottimo lineare.
2. L'errore satura con una finestra di raggio ≈ 2? → locale.
3. La risposta |∂f/∂U_y| è densa, o una mappa fissa la spiega? → pesi statici.
4. La rilevanza di y si legge da y da solo, o basta più portata statica? → gate o convoluzione.
5. L'informazione relazionale è sotto log₂N_c bit alla distanza del partner? → niente da selezionare.
6. L'evidenza coinvolge tre o più oggetti? → l'attention sui siti è cieca.
7. L'oracolo guadagna meno di 2–3× sulla miglior regola in forma chiusa, oppure una regola fittata arriva al 90% del
   limite? → il classico ha già vinto.

I passi 5–7 avrebbero previsto l'esito dei flussi prima di addestrare. Quello della sincronizzazione no: lì la regola è lontana
dal limite, e la domanda giusta era un'altra. **8. Il classico migliora cercando di più (partenze, sweep)?** → rafforzarlo prima
del confronto.

## 6. Che cosa può dire la tesi

- «Attention e convoluzione coincidono sugli osservabili di equilibrio perché lo score covariante non ha un partner da
  selezionare»: sostenuto da P1, P2 e da ogni riga di equilibrio del §1. L'ablazione diretta (E3) manca ancora.
- «Dove l'informazione c'è, l'attention impara da sola la regola ottimale»: oggi solo nel modello giocattolo; E2 lo decide.
- Da **non** dire: che l'attention serva allo 0⁺⁺, o che batta un metodo classico.

## 7. Limiti e correzioni

- Nei piloti di P4–P5 il trasporto è banale, le reti non sono equivarianti e l'addestramento dura 10–40 s. «Statica forte» è un
  MLP con un ingresso per offset e gli invarianti di coppia già calcolati, non una L-CNN convergente.
- P3 è un argomento, non un teorema. «Nessun ambito» vale per i ≈ 30 casi esaminati, non è un'impossibilità generale.
- Letteratura: i titoli di 17 identificativi arXiv sono stati controllati; molti numeri vengono da riassunti automatici degli
  agenti. **Rileggere prima di citare**: 2405.18874, 2602.13192, 2604.08358, 2306.09902, 2603.02984.
- 2610.37656 (*Attention as Lattice Gauge Theory*) si sovrappone in parte: la forma dello score per le terne è già loro.
- Correzione a `flux_decoding.md` §3: i sei elementi a traccia nulla di Q₈ formano **tre** classi di coniugio (±i, ±j, ±k), non
  una. L'asse è un'etichetta che non richiede trasporto, e il controllo sulla traccia non lo vede. Le letture su 2Ic e
  SU2c non cambiano; Q₈ non va usato come gradino intermedio di F3.

---

## 8. Terzo giro: spingere sull'intersezione (2026-12-23)

Il nodo: **dove serve selezionare vince l'attention, ma lì la regola è semplice; dove la regola è debole, il compito è
locale.** Cinque direzioni scelte per cadere nell'intersezione, più una rassegna della letteratura di fisica. Probe da laptop,
uno o due semi, addestramenti da 20–60 s; i numeri bastano a scartare, non a citare. Script in
`notes/raw/attention_edge_probes/principles/r3/`, con il ragionamento di partenza in `THEORY3.md`.

### 8.1 Protezione = semplicità [A]

Un'informazione relazionale sopravvive a distanza solo se la dinamica la conserva: classi di olonomia, cariche topologiche,
cariche della legge di Gauss. In una teoria di gauge queste sono note in forma chiusa, quindi la parte lontana dello score
ottimale è una formula. L'informazione non protetta decade (P1). Ne restano quattro uscite: **X1** selezioni accoppiate tra
loro (etichetta efficace che dipende dagli altri oggetti, gruppi di arità ≥ 3); **X2** posteriori locali complesse (da sole
pareggiano con un ibrido convoluzione + integrale esatto + matching); **X3** token senza località (molti corpi, parole);
**X4** informazione transitoria fuori equilibrio.

### 8.2 Esiti

| direzione | uscita | rete contro classico | attention contro statica (stessi token) | perché si chiude |
|---|---|---|---|---|
| flussi densi e rumorosi, peeling | X1 | **sì**: ricircolo appreso +0.05 / +0.13 configurazioni sul ricircolo a mano; pari al miglior peeling a 20 ripartenze, in 6–13× meno tempo | **no**: −0.008 ± 0.003 coppie (σ = 0.10), −0.002 ± 0.002 (σ = 0.03), 2 semi | il peeling scompone l'evidenza collettiva in fusioni a coppie certificabili: si torna ad arità 2 |
| flussi densi, link puliti | X1 | il classico risolve: 0.97 (16 coppie), 0.96 (24) in 1–2 ms | – | ricerca più profonda, nessun limite visibile |
| Hubbard SU(3) attrattivo, tripletti | X1 + X3 | **sì**: rete statica 2–25× meglio di Pfaffiano e tripletti a pari tempo (U = 5, V = 4) | **no**: avanti 1 caso su 4 per i siti, 1–2 su 4 per le coppie; dispersione 5× | una rete statica a due corpi eguaglia l'ansatz che enumera i gruppi; con N = 2 per colore i gruppi sono 4 |
| bootstrap: scelta delle parole | X3 | la scelta per istanza vale 0.2–0.6 decadi sulle parole scelte a mano | non addestrata | vince l'algebra lineare: sottospazi duali di altri accoppiamenti, −2.43 contro −2.23 delle parole ricotte (NG1) |
| trecce più corte (loop di Chern–Simons) | X3 | ricottura al 2% dal miglior noto in 22 ms | non addestrata | una rete ha ≈ 12 passaggi nello stesso tempo |
| smearing a pesi di contenuto | UV | sul criterio di HYP sì; a valle nulla, picchi di forza peggiori | +3–4% sul taste splitting addestrando su quello, un seme di test | la regola a mano che emerge (un numero) dà *più* peso alle staple dissenzienti, non è robustezza; due passi di HYP: −42% |
| codici quantistici non locali | – | – | – | agente fermato da un filtro di sicurezza; direzione non ripresa |

Nota sul peeling: il risultato del pre-flight che lo dava in peggioramento (`notes/raw/flux_preflight_2026-12-21.txt`,
SU2c 0.604 → 0.521 su 48 configurazioni) non si riproduce; la causa non è stata trovata. Fatto con ribbon operator e
profondità crescente, migliora. A 16 coppie e σ = 0.05 il classico rinforzato (connessione piatta proiettata + peeling) decodifica
0.65–0.70 contro 0.43 della regola e 0.38 di GELT del §7 di quella nota (configurazioni diverse, non appaiate).

### 8.3 La letteratura di fisica [L]

Rassegna su jet, assegnazione di jet ai partoni, AlphaFold, potenziali interatomici, stati quantistici neurali, LGT hamiltoniana,
decoder, PDE e TSP (identificativi nel rapporto dell'agente; letti dai paper salvo dove segnato). Sintesi:

- **Le vittorie doppie documentate sono due, piccole e senza budget appaiato**: Psiformer contro FermiNet (≈ 10–20 mHa) e i
  transformer su JetClass (≈ 0.8%, solo a 100M jet; a 1.2M vince PELICAN, aggregazione statica su invarianti di coppia).
- Condizioni comuni: **posizioni dinamiche** dei token, **molti token nella lunghezza di correlazione** senza gap, **legge
  sconosciuta o simulata**, **moltissimi dati**. Sul reticolo mancano le prime tre per costruzione.
- **Con geometria fissa e gap la statica è ≥ attention in ogni caso**: J1-J2 (2405.18874), Z₂ con materia (L-CNN sotto il ViT a
  ogni accoppiamento, 2602.13192), SU(2) hamiltoniana (2509.12323), decoder del surface code (2604.08358).
- **X1 non vince mai a parità di tempo**: TSP (una testa scritta a mano eguaglia le mappe apprese, 2406.03503), assegnazione di
  jet (rete statica su ipergrafo sopra SPA-Net, 2402.10149), AlphaFold (il guadagno a tre corpi è della moltiplicazione
  triangolare, un bilineare statico; 2510.18870, 2511.14781).

### 8.4 Risposta alla domanda «chi è l'avversario vero»

Il metodo classico si batte spesso: in questo giro tre volte su cinque, sempre con la rete statica. **Quello che non si è mai
battuto, in nessun compito dove le reti battono il classico, è la rete statica con i token giusti.** Il dilemma va quindi
riformulato: *dove la regola è debole, una rete statica con l'arità giusta basta; dove serve selezionare, la selezione è una
regola*. Non è un teorema: ne sono indizi indipendenti P1 (limite informazionale), circa 50 probe, S0 sulla V100 e la
letteratura.

### 8.5 Le leve non ancora provate

- **Dati.** Nei jet il vantaggio compare solo a 100M esempi. Nessun test in LGT ha superato ~10⁶ campioni indipendenti
  (lo 0⁺⁺ ne aveva 1400). Esperimento: attention − statica con token di coppia contro dimensione del training, da 10⁴ a 10⁷
  configurazioni fresche, sui flussi rumorosi (§8.2, dove entrambe battono il classico). *Lettura*: positivo a ≥ 3σ alla taglia
  massima, 3 semi su 3, e crescente → la leva esiste; altrimenti chiuso. Ore di V100, codice da adattare. Probabilità ≈ 10%.
- **Token-particella per LGT fermionica a densità finita** (2+1D, Z₂ o U(1), 6×6): attention sulle particelle, attention congelata,
  L-CNN NQS, contro DMRG. È l'unico caso di reticolo che soddisfa almeno in parte le condizioni dell'8.3. Progetto di settimane;
  probabilità ≈ 5–10%, e anche se vince il margine atteso è dell'ordine dell'1%.

---

## 9. La proposta dell'autore: un campo di attention su tutto il reticolo (2026-12-23)

**L'idea.** Uscire dalla geometria fissa: prendere l'intero reticolo e selezionare siti a distanza arbitraria, così che i token
abbiano posizioni che dipendono dalla configurazione, come le particelle nei jet.

**Che cosa ci si aspetta, prima di misurare.**
- *Selezione unaria* (lo score legge un sito): equivale a un gate più un pooling non lineare (log-sum-exp), che una rete statica fa.
  Sui modi bassi di Dirac l'attention globale non ha aggiunto nulla (KL 0.72 contro 0.70 della convoluzione; §3 e il rapporto del
  secondo giro); 20 passi di Lanczos catturano 0.94 della massa del modo.
- *Selezione relazionale* (lo score confronta due siti lontani): è ciò che solo l'attention fa, ma P1 vale per qualunque
  architettura. Sui siti selezionati il rivale statico esiste comunque: kernel che dipendono solo dalla geometria della coppia più gli
  invarianti di coppia (PELICAN nei jet).
- Il limite P1 riguarda l'informazione *nei dati*. Un bersaglio *deterministico* che dipende da coppie lontane non ne è coperto: serve
  un bersaglio così, costoso o implicito, perché la formula non vinca per definizione.

**Il bersaglio scelto.** log|det D_W| di fermioni di Wilson in U(1) 2D, L = 12, β = 2.0, m₀ = −0.15 (leggero), esatto, con topologia
e olonomie casuali. È l'unico caso misurato con un margine reale sopra la formula statica e con una parte lontana:

| formula (ridge, CV su 12k configurazioni) | R², m₀ = −0.15 | R², m₀ = 0.05 |
|---|---|---|
| coseni locali | 0.392 | 0.776 |
| + tutte le coppie statiche sin F(x) sin F(x+r) | 0.702 | 0.940 |
| + loop di Polyakov | 0.709 | 0.941 |
| + coppie cos, olonomia × \|Q\| (78 termini) | **0.722** | **0.959** |

A massa leggera resta scoperto il 28% della varianza. Le coppie con r > 2 valgono circa il 9% (0.611 → 0.704 nel probe del
secondo giro). *Correzione*: una prima versione usava come «olonomie» le somme trasverse dei link, che in gauge di Coulomb danno
solo lo shift costante. I loop di Polyakov veri, controllati contro il flusso tra linee vicine (1.8·10⁻⁶), spiegano lo 0.7%.

**L'esperimento.** `scripts/global_attention_logdet.py` e `scripts/global_attention_batch.sh` (V100, ≈ 3 h). Cinque bracci con lo stesso
stem, la stessa testa e gli stessi ingressi (sin F, cos F, loop di Polyakov sito per sito, invarianti globali):
- C, convoluzione dilatata;
- CL, convoluzione con pooling ad attention unaria;
- GA, attention globale su tutti i 144 siti;
- GF, la stessa congelata, solo bias per spostamento;
- SEL, i 16 siti scelti da uno score diventano token.

Tre semi, 600 s ciascuno, 96k configurazioni di training; scaling coi dati a 12k e 36k (riportato, non letto). I rivali statici hanno
*più* parametri (C 71k, GA 56k), quindi un vantaggio dell'attention sarebbe conservativo. Le letture sono nel docstring e le applica
`--mode=readout`: **R-YES** se GA o SEL battono C, CL e GF di ≥ 3σ (appaiato) in ogni seme e la formula di ≥ 0.02 in R².

**Limiti, detti ora.** A L = 12 il determinante esatto costa ≈ 1 ms: è un test del meccanismo, non un surrogato utile. Un solo
accoppiamento e una sola taglia. La previsione da P1–P3 è R-NO o R-HALF (le reti battono la formula, l'attention non batte la
statica). Probabilità di R-YES: ≈ 10–15%. Smoke test locale passato; nessun numero di produzione esiste.
