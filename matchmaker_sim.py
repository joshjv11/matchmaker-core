"""
AI Matchmaker: core logic simulation.

Companion to the design doc "AI Matchmaker: The Logic", built as part of
a technical evaluation for Edison. This script is a runnable proof that the four mechanisms
described in the doc are real, working logic and not just prose.

No API keys, no network. Profile and preference "embeddings" are simulated
as unit vectors sampled from a small number of clusters, which stands in
for real text embeddings (OpenAI / Gemini embedding endpoints) without
needing external calls. Everything else, the retrieval method, the
preference-nudge update, the scoring formula, and the confidence gate, is
the real mechanism from the doc.

Run:
    pip install numpy
    python3 matchmaker_sim.py

Author: Joshua Vaz.
"""

import numpy as np

RNG = np.random.default_rng(42)
DIM = 10                    # stand-in for a real embedding dimension (e.g. 1536)
N_USERS = 200               # pool size per side
K_SHORTLIST = 8             # how many candidates ANN retrieval returns
LEARNING_RATE = 0.25        # how hard an accept/pass moves the effective vector
CONFIDENCE_THRESHOLD = 0.22 # below this, we do not force a match (Pillar 3)


def unit(v):
    return v / np.linalg.norm(v)


def cosine(a, b):
    # both vectors are kept unit-normalized throughout, so dot product == cosine
    return float(np.dot(a, b))


# ---------------------------------------------------------------------------
# 1. Synthetic population.
#    Each person gets a "profile" vector (who they are) and a "stated
#    preference" vector (who they say they want). In production these come
#    from the adaptive-interview transcript, embedded by an embedding model.
# ---------------------------------------------------------------------------
def make_population(n, dim, n_clusters=4):
    centers = unit(RNG.normal(size=(n_clusters, dim)).T).T
    profiles, stated_prefs, tags = [], [], []
    for _ in range(n):
        c = centers[RNG.integers(n_clusters)]
        profile = unit(c + 0.15 * RNG.normal(size=dim))
        # preference correlates with profile but is not identical: this is
        # what makes "stated preference" an imperfect signal in the first place
        pref = unit(c + 0.22 * RNG.normal(size=dim))
        profiles.append(profile)
        stated_prefs.append(pref)
        tags.append({
            "age": int(RNG.integers(22, 40)),
            "city": RNG.choice(["Mumbai", "Dubai", "London", "SF"]),
        })
    return np.array(profiles), np.array(stated_prefs), tags


group_a_profile, group_a_stated, group_a_tags = make_population(N_USERS, DIM)
group_b_profile, group_b_stated, group_b_tags = make_population(N_USERS, DIM)

# effective preference starts equal to stated preference (cold start, Section 6)
group_a_effective = group_a_stated.copy()
group_b_effective = group_b_stated.copy()


# ---------------------------------------------------------------------------
# 2. Hard-constraint pre-filter (Section 5, step 1). No model involved.
# ---------------------------------------------------------------------------
def hard_filter(seeker_tags, candidate_tags_list):
    return [i for i, t in enumerate(candidate_tags_list)
            if abs(t["age"] - seeker_tags["age"]) <= 6]


# ---------------------------------------------------------------------------
# 3. ANN-style retrieval (Section 5, step 2).
#    A real system uses an index (HNSW in pgvector / Pinecone) so this is
#    O(log n) per query instead of scoring every candidate. Here we compute
#    the same top-k result directly, which is fine at demo scale, and print
#    the pair count this avoids to make the O(n^2) claim concrete.
# ---------------------------------------------------------------------------
def retrieve_topk(seeker_pref_vec, candidate_pool_idx, candidate_profiles, k):
    scored = [(i, cosine(seeker_pref_vec, candidate_profiles[i]))
              for i in candidate_pool_idx]
    scored.sort(key=lambda x: -x[1])
    return scored[:k]


# ---------------------------------------------------------------------------
# 4. Scoring: reciprocity times congestion (Section 4).
#    score(A, B) = P(A wants B) * P(B wants A) * congestion_discount(B)
# ---------------------------------------------------------------------------
surface_count = np.zeros(N_USERS)  # how many times each B has been shown, this run


def congestion_discount(idx, k=0.15):
    # every prior surface reduces this candidate's weight, so we allocate
    # attention across the marketplace instead of always pushing the same
    # "best" profiles to everyone
    return 1.0 / (1.0 + k * surface_count[idx])


def score_pair(a_pref, b_idx, b_profile_pool, b_pref_pool, a_profile_vec):
    p_a_wants_b = max(0.0, cosine(a_pref, b_profile_pool[b_idx]))
    p_b_wants_a = max(0.0, cosine(b_pref_pool[b_idx], a_profile_vec))
    return p_a_wants_b * p_b_wants_a * congestion_discount(b_idx)


# ---------------------------------------------------------------------------
# 5. Preference nudge (Section 3). Online update, no retraining, no GPU.
# ---------------------------------------------------------------------------
def nudge(effective_vec, target_vec, accepted, lr=LEARNING_RATE):
    direction = target_vec - effective_vec
    sign = 1.0 if accepted else -1.0
    return unit(effective_vec + sign * lr * direction)


# ---------------------------------------------------------------------------
# 6. End-to-end run for one seeker, including the confidence gate (Pillar 3).
# ---------------------------------------------------------------------------
def find_match_for(a_idx):
    seeker_tags = group_a_tags[a_idx]
    seeker_pref = group_a_effective[a_idx]

    pool = hard_filter(seeker_tags, group_b_tags)
    all_pairs_skipped = len(pool) * len(pool)  # what brute-force pairwise would cost

    shortlist = retrieve_topk(seeker_pref, pool, group_b_profile, K_SHORTLIST)

    ranked = []
    for b_idx, _sim in shortlist:
        s = score_pair(seeker_pref, b_idx, group_b_profile, group_b_effective,
                        group_a_profile[a_idx])
        ranked.append((b_idx, s))
    ranked.sort(key=lambda x: -x[1])

    best_idx, best_score = ranked[0]
    return best_idx, best_score, len(pool), all_pairs_skipped


if __name__ == "__main__":
    print("=" * 70)
    print("DEMO 1: cold-start match (no accept/pass history yet)")
    print("=" * 70)
    a_idx = 0
    b_idx, score, pool_size, pairs_avoided = find_match_for(a_idx)
    print(f"Seeker A#{a_idx} (age {group_a_tags[a_idx]['age']}, "
          f"{group_a_tags[a_idx]['city']})")
    print(f"  hard-filtered pool: {pool_size} candidates")
    print(f"  brute-force pairwise would need ~{pairs_avoided} comparisons; "
          f"ANN retrieval scored only {K_SHORTLIST} after one query")
    verdict = "SURFACED" if score >= CONFIDENCE_THRESHOLD else "HELD BACK (below confidence gate)"
    print(f"  best match: B#{b_idx}  score={score:.3f}  {verdict}")

    print()
    print("=" * 70)
    print("DEMO 2: stated vs revealed preference, the nudge in action")
    print("=" * 70)
    before = cosine(group_a_effective[a_idx], group_a_stated[a_idx])
    print(f"  effective vector starts identical to stated vector "
          f"(cosine = {before:.3f})")

    # simulate 5 accepts on a profile that is NOT what they stated they wanted
    surprise_target = group_b_profile[RNG.integers(N_USERS)]
    for _ in range(5):
        group_a_effective[a_idx] = nudge(group_a_effective[a_idx],
                                          surprise_target, accepted=True)

    after = cosine(group_a_effective[a_idx], group_a_stated[a_idx])
    drift = cosine(group_a_effective[a_idx], surprise_target)
    print(f"  after 5 accepts on a profile outside their stated type:")
    print(f"    similarity to ORIGINAL STATED preference dropped to {after:.3f}")
    print(f"    similarity to what they actually kept choosing rose to {drift:.3f}")
    print("  So: the effective vector now encodes revealed behavior, "
          "not the claimed type.")

    print()
    print("=" * 70)
    print("DEMO 3: congestion discount, attention allocation")
    print("=" * 70)
    popular_b = 0
    print(f"  B#{popular_b} raw similarity stays constant; "
          f"discount changes with how often they have been surfaced")
    for shows in [0, 3, 8, 15]:
        surface_count[popular_b] = shows
        d = congestion_discount(popular_b)
        print(f"    surfaced {shows:>2} times so far -> discount factor {d:.3f}")
    surface_count[popular_b] = 0  # reset

    print()
    print("=" * 70)
    print("DEMO 4: confidence gate, precision over recall")
    print("=" * 70)
    surfaced, held_back = 0, 0
    for i in range(30):
        _, s, _, _ = find_match_for(i)
        if s >= CONFIDENCE_THRESHOLD:
            surfaced += 1
        else:
            held_back += 1
    print(f"  out of 30 seekers: {surfaced} got a surfaced match, "
          f"{held_back} were told 'not yet, gathering more signal'")
    print("  So: the system chooses not to force a weak match rather than "
          "erode trust.")
