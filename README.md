# matchmaker-core

Runnable proof-of-work for the design doc *AI Matchmaker: The Logic*,
built as part of a technical evaluation for Edison (AI recruiter startup).

The doc explains the reasoning. This repo runs the reasoning. Every core
mechanism in the design (retrieval that avoids the N×N blow-up, the
preference-nudge flywheel, the congestion discount, the confidence gate)
executes here on synthetic data and prints an observable result. No API
keys, no network, one command.

## Run

```
pip install -r requirements.txt
python3 matchmaker_sim.py
```

Runs in under a second. Output looks like:

```
======================================================================
DEMO 1: cold-start match (no accept/pass history yet)
======================================================================
Seeker A#0 (age 29, Mumbai)
  hard-filtered pool: 139 candidates
  brute-force pairwise would need ~19321 comparisons; ANN retrieval scored only 8 after one query
  best match: B#198  score=0.234  SURFACED

======================================================================
DEMO 2: stated vs revealed preference, the nudge in action
======================================================================
  effective vector starts identical to stated vector (cosine = 1.000)
  after 5 accepts on a profile outside their stated type:
    similarity to ORIGINAL STATED preference dropped to 0.492
    similarity to what they actually kept choosing rose to 0.929
  So: the effective vector now encodes revealed behavior, not the claimed type.
```

Full sample output is in `demo_output.txt`.

## What each demo proves

**Demo 1: retrieval avoids the N×N blow-up.** Prints the pool size after the
hard-constraint filter, the pair count a brute-force approach would need,
and confirms that ANN-style top-k retrieval only scores a handful of
candidates per query.

**Demo 2: stated vs revealed preference.** Simulates a user repeatedly
accepting matches outside their stated type. The effective-preference
vector measurably drifts toward what they actually choose. This is the
flywheel mechanism, executing on real numbers.

**Demo 3: congestion discount.** Same candidate, same raw similarity. Match
weight decreases as they get over-surfaced. This is the attention-allocation
logic that stops the few "best" profiles from being shown to everyone.

**Demo 4: confidence gate.** Runs 30 seekers through the full pipeline. The
system declines to force a match when the score is below threshold, rather
than always returning its best guess.

## What is simulated vs what is production-real

| Piece | Here | Production |
|---|---|---|
| Embeddings | random unit vectors in clusters | OpenAI / Gemini embedding API |
| Vector search | brute-force top-k over a small array | pgvector / Pinecone with an HNSW index |
| LLM rerank + explanation | not included (needs a live model call) | Claude / GPT over the shortlist |
| Hard-tag filter, nudge update, reciprocity + congestion scoring, confidence gate | real logic, same as production | same |

The point of this split: only the parts that require infrastructure are
left out. The actual decision-making logic is production code fed synthetic
data, not a mock.

## Files

- `matchmaker_sim.py` : the simulation
- `demo_output.txt`   : captured output of a clean run
- `requirements.txt`  : just `numpy`
- `README.md`         : this file
- `LICENSE`           : MIT

## Author

Joshua Vaz  ·  github.com/joshjv11
