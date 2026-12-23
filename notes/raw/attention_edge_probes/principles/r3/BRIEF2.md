# Brief, round 3 — push the intersection: attention > convolution AND > classical, in (generalised) lattice gauge theory

Read first: scratchpad/BRIEF.md (architectures, closed cases, output discipline) and the repo note
/Users/francescopassante/Desktop/Tesi/GELT/notes/attention_edge_principles.md (what 8 agents + a V100 run concluded). Scratchpad root:
/private/tmp/claude-501/s/730608232883/scratchpad/ . The repo is READ ONLY. Write only in your own folder scratchpad/r3/<yours>/.

## Where we stand
Two rivals, and they fail in DIFFERENT places:
- networks beat hand methods where the target is a complicated collective function (vacuum wavefunctional, fixed-point action, toric-code decoding, log det):
  there static weights are enough;
- attention beats static weights where a far partner is selected by content (fluxes, synchronisation): there the selecting score is a few-number rule.
The INTERSECTION is what we want: selection is needed, and the best selection is not a cheap hand rule.
Deep reason it is rare: universality. In a renormalisable theory microscopic richness is irrelevant, so long-distance laws are low-dimensional and
hand-writable. Biology and language have no universality; that is why attention + no rule works there (AlphaFold). So look where universality does not
simplify: lattice-scale (UV) structure, many-body states with competing groupings, hard SEARCH, man-made structure (codes, words, algorithms).

## Three levers the previous rounds did not use. Use them.
1. ARITY. Tokens must have the arity of the evidence. Toy pilot, 16 candidates: evidence in triples: attention on sites 0.64, static 0.60, attention on
   PAIR tokens 0.99. (AlphaFold's pair representation with triangle updates; on a gauge field: link/edge tokens, composition of transporters.)
2. EQUAL TIME. A classical solver that searches more eventually wins on small instances with a known law. The honest and useful question is the
   accuracy-versus-time frontier (and its scaling with size), not accuracy at unlimited search. State times measured on the same machine, batched alike.
3. RECYCLING / iterated refinement and link updates (the net may rewrite the connection), i.e. learned search, not a single pass.

## Rules
- The classical side gets its best version: strengthen it BEFORE comparing (restarts, peeling, known laws, more sweeps). Yesterday an apparent win of attention
  over a 12-start solver vanished with 72 starts.
- The static side gets the same tokens, same arity, same iterations and parameters; ONLY the content dependence of the relational weight is removed
  (frozen/uniform weights and local gates allowed).
- Measure the HEADROOM first (information limit or best-known value versus best classical at equal time). No headroom: stop and say so.
- Then, if there is headroom, train small nets and report the sign. One-minute nets are fine if you say so; use 2 seeds for anything you call positive.
- Report honestly, including how the result could be an artefact. A clean kill is a good outcome. No inflated probabilities.

## Compute (strict; 8 GB laptop shared by several agents and by its owner)
CPU only, OMP_NUM_THREADS=2, one process at a time per agent, each run <= 60 s, < 700 MB, at most ~12 runs. python:
/Users/francescopassante/Desktop/Tesi/GELT/.venv/bin/python (torch, numpy, scipy, networkx). No installs. Do not save paper texts on disk.
Literature: WebSearch via ToolSearch("select:WebSearch"); give arXiv ids; mark what you read and what you only saw in a search summary.

## Final message (max ~800 words)
(1) Headroom: numbers, times. (2) Attention vs same-arity static vs classical: table, seeds. (3) Verdict on BOTH signs, with the strongest objection.
(4) If alive: the decisive V100 experiment (arms, metric, gate < 1 h, readings fixed in advance, probability). (5) Why it matters for gauge theory, in two sentences.
(6) Prior art. (7) Files.
