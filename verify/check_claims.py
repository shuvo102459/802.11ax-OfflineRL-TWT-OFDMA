#!/usr/bin/env python3
"""
check_claims.py -- assert what the RENDERED paper does and does not say.

Checks the pdftotext output, not the .tex sources, because what matters is what
a reviewer reads. Two earlier false alarms are the reason:

  * IEEEtran sets table captions in SMALL CAPS, so a source string is absent
    from a naive grep of the rendered text in the case you searched for;
  * the PDF renders "->" as the arrow glyph and "\\rho" as Greek rho, so ASCII
    search strings silently fail.

Both are handled by normalising the text below. The ABSENT list is as important
as the PRESENT one: it pins claims that were wrong and must not come back.

Usage:  python3 check_claims.py [../paper/main.pdf]
"""
import hashlib, os, re, subprocess, sys

PRESENT = [
    ("hold: changes at 10/20/30/40",      "changes only at decisions 10, 20, 30 and"),
    ("hold: signal 0.38 vs 0.0002",       "0.38 under it and 0.0002 without"),
    ("hold: redraw every tenth decision", "draws a uniform action every tenth decision and holds it"),
    ("propensity: ~4.2 draws per episode","about 4.2 independent draws"),
    ("IQL inert: 104.8 J byte-identical", "104.8 j in both runs; all 50 outputs are byte-identical"),
    ("hand-designed 293.9 -> 224.6 J",    "293.9"),
    ("margin sweep completion counts",    "50, 49, 6, 6 and 0 completed"),
    ("FQE Spearman rho",                  "1.000"),
    ("FQE disjoint validation seeds",     "90200"),
    ("per-class: starves no class",       "starves no class"),
    ("per-class satisfaction figures",    "67.5"),
    ("fairness defect: reaches -0.067",   "0.067"),
    ("fairness: below 1/n on 6.9 %",      "below 1/n on 6.9"),
    ("reward: per-station r_i given",     "0.12 tanh"),
    ("active defined by demand",          "demand is positive, never by whether it was served"),
    ("network spec: expectile",           "expectile regression at"),
    ("FQE config: target refresh",        "target refresh every 200 steps"),
    # Two entries, because the paper now discloses TWO deviations from
    # Kostrikov: the argmax extraction, and the two Polyak copies being on
    # the opposite sides from that work. The second was true of the code
    # from the start and went undescribed until a line-by-line audit of
    # _step_iql against the paper. Pin both, so neither can quietly go.
    ("IQL extraction is a variant",       "these are variants, not equivalents"),
    ("IQL argmax rather than AWR",        "instead of by advantage-weighted cloning"),
    ("IQL target/online swap disclosed",  "the two polyak copies sit on the opposite sides"),
    ("awake set: at most four of eight",  "at most four of the eight awake stations"),
    ("PHY energy across three states",    "across three states, not one"),
    ("fixed-schedule arithmetic 40.3 %",  "40.3 % less"),
    ("oracle p hedged as retrospective",  "retrospective choice still supports no confirmatory claim"),
    ("fit variance scoped to ten fits",   "across the ten fits trained here"),
    ("intro: can reduce under conditions","can reduce station energy under suitable conditions"),
    ("fig 1: remain awake throughout",    "remain awake throughout"),
    ("fig 2: seeds identified",           "environment seed 90000"),
    ("Alg 1: draw every 10th decision",   "every 10th decision draw"),
    ("density: no learned policy at 32/64","no learned policy was retrained or re-evaluated"),
    ("760 encodings -> 400 configs",      "760 encodings therefore realise 400"),
    ("retrain: three of five win",        "three of the five methods beat"),
    ("retrain: IQL 103.8 J / -37.7 %",    "37.7"),
    ("retrain: CQL variants cross over",  "+15.9 -> -12.1"),
    ("retrain: 2,406 stationary episodes","2,406 stationary episodes"),
    ("retrain: worst IQL fit still wins", "108.2"),
]

# SECON 2027: nine pages maximum, counting figures, references and appendices.
PAGE_LIMIT = 9

# SECON 2027 is double-blind, and "papers that do not conform to our
# double-blind submission policies will be rejected without review". These are
# the strings that identify the authors. Maksud and Carvalho are NOT here: they
# are cited in the third person, which the policy asks for, and the citation has
# to survive. The author block, the affiliation, the e-mail domain and the
# repository name are what must not appear.
IDENTIFYING = [
    ("no author block",       "ahmed selim anwar"),
    ("no first-person self-citation", "our earlier work"),
    ("no affiliation",        "texas state university"),
    # Marcelo corrected this four times in his v7 annotations: the unit is the
    # Ingram School of Engineering. Both strings are forbidden, the current one
    # because it identifies the authors and the old one so it cannot come back.
    ("no school line",        "ingram school of engineering"),
    ("no stale department line", "department of electrical engineering"),
    ("no e-mail domain",      "txstate.edu"),
    ("no repository owner",   "shuvo102459"),
]

ABSENT = [
    ("the unsupported 155.9 J claim",     "155.9"),
    ("'every arm reported here is aligned'","every arm reported here is aligned"),
    ("'uniform at every decision'",       "uniform at every decision"),
    ("the 18 %-of-OFDMA-share formula",   "18 % of its ofdma share"),
    ("'half the awake set' was unreachable","half the awake set"),
    ("'which fit you deploy does not matter'","does not matter"),
    ("cross-family 'all 2,380 episodes'", "all 2,380 episodes ran"),
    ("stale 'provisional pending re-evaluation'", "provisional pending re-evaluation"),
    ("stale 'four of five methods lose'", "four of five methods lose"),
    ("stale 'four of the five methods lose'", "four of the five methods lose"),
    # NOTE 2026-11-15: "107.3" alone can no longer be forbidden -- the isolation
    # result legitimately prints "107.3 -> 107.2" to show the setting is inert
    # for IQL. The stale *headline* is caught by "107.3 +/- 2.6" instead.
    ("stale IQL 107.3 J headline",        "107.3 \u00b1 2.6"),
    # The 2026-11-09 isolation run measured what these three sentences guessed
    # at. The estimate was wrong by 5.5x (a sixth, not 92-95 %), so all three
    # must stay out: a retracted bound is worse than no bound.
    ("retracted hedge 'cannot apportion'", "this run cannot apportion them"),
    ("retracted bound 'about a sixth'",   "covers about a sixth"),
    ("retracted projection 'near 186 J'", "near 186"),
    # the same retraction survived in conclusion.tex in different words
    # until 2026-11-16; the audit grep for "apportion" could not see it.
    ("stale conclusion limit 'two move together'", "the two move together"),
    ("stale conclusion 'changed two things at once'", "changed two things at once"),
    ("stale 92 % share (derived from rounded inputs)", "95 and 92"),
    ("stale 'would measure it' promise",  "corrected setting would measure it"),
    # 2026-11-17: recomputed the DDQN paragraph from the curve npz. Two
    # off-by-one errors: 4 of the 10 seeds reach 95 % of the clip at epoch
    # 39, not 38, and the mean validation reward is still +0.057 at epoch
    # 34 (it turns negative at 35). Both retracted wordings stay out.
    ("retracted 'by epoch 38 in all ten'", "of the bound by epoch 38"),
    ("retracted 'crosses zero at epoch 34'", "crosses zero at epoch 34"),
    # NOTE 2026-11-08: this guard used to search for "35.6 \\%", a LaTeX-escaped
    # string that pdftotext output can never contain, so it passed vacuously --
    # the same false-confidence failure the dataset guards below were added for.
    # The paper now legitimately prints "-35.6 -> -37.7 %" as a before/after in
    # Validation, so the guard has to forbid the stale *headline* phrasing only.
    ("stale 35.6 % headline phrasing",    "by 35.6"),
    # The 2026-11-08 audit found Table I, the intro and all of the Methods
    # dataset paragraph still describing the PUBLISHED dataset while the
    # abstract and Table II reported the matched one -- a direct
    # self-contradiction that the previous 47 checks did not test for, because
    # they only looked for strings someone had thought to list. Every figure
    # that distinguishes the two datasets is now guarded.
    ("stale dataset size 100,235",        "100,235"),
    # The review template for the abstract quoted 35.6 % energy and 8.0 %
    # throughput, both from the withdrawn v7 draft. 35.6 is covered above by
    # "by 35.6"; 8.0 appears nowhere in the current paper, so ban it outright
    # in the throughput phrasings the template used.
    ("stale 8.0 % throughput (v7 abstract)", "8.0 % more traffic"),
    ("stale 8.0 % throughput, alt phrasing", "8.0 % higher throughput"),
    ("stale episode count 2,404",         "2,404"),
    ("stale train split 85,210",          "85,210"),
    ("stale holdout split 15,025",        "15,025"),
    ("stale train episodes 2,043",        "2,043"),
    ("stale truncation claim (83 short episodes)", "end before the 42nd decision"),
    ("stale '1,973 of 1,974' hold count", "1,973 of 1,974"),
]

# Numbers that MUST be present, paired so a half-applied edit cannot pass:
# each is a figure of the matched dataset that Table II is trained on.
PRESENT_DATASET = [
    ("matched dataset 101,052 transitions", "101,052"),
    ("matched 2,406 episodes",              "2,406"),
    ("matched train split 85,890",          "85,890"),
    ("matched holdout split 15,162",        "15,162"),
    ("matched train episodes 2,045",        "2,045"),
    ("per-fit separation 153.0 vs 193.5",   "153.0"),
]

# The 2026-11-08 additions: the mechanism results that answer the two questions a
# reviewer reaches first -- "why is OFDMA off in the baseline?" and "why is IQL's
# share zero?".  Each is load-bearing, so each is pinned: the win decomposition,
# the survival of the penalty after the logging overcharge is removed, the
# episode-scale switching, the bound on the configuration's share of the
# crossover, and the density trend's reading.
PRESENT_MECHANISM = [
    ("decomposition: bit is not most of it", "nor is that bit most of the saving"),
    ("decomposition: 23.5 J bit vs 71.5 J schedule", "23.5 j and the schedule"),
    ("decomposition: none of the margin is the bit", "none of the margin is the bit"),
    ("projection validated on the random arm",  "within 2.5 % of the measured random-joint"),
    ("penalty survives: 70.6 % before",        "70.6 % in the original logs"),
    ("penalty survives: 33.9 % after",         "33.9 % in the"),
    ("penalty survives: 0.79 sd reward gap",   "0.79 standard deviations below the ofdma-off mean"),
    ("shares are episode-scale, not diluted",  "not uniform dilution"),
    ("episode counts 105 / 138",               "sets the bit in 105"),
    ("DDQN inside [0.14, 0.88]",               "inside [0.14, 0.88]"),
    ("density: linear fit crosses near 160",   "near 160 stations"),
    ("density: no break-even claimed",         "not a break-even"),
    ("density-dependence motivates scheduling the bit",
                                               "density-dependent is the case for scheduling"),
]


# The 2026-11-09 isolation run (published checkpoints, UNCHANGED data, corrected
# setting) and the 2026-11-14 reward ablation (same data and setting, reward
# swapped). Both overturned text that was in the paper, so both are pinned
# number by number: the apportionment, the IQL inertness check, the sign flip on
# the two losers, and -- for the ablation -- that the reward is a SECOND
# necessary condition, which is the claim a reviewer will press hardest.
# RETIRED 2026-12-15, for the SECON page limit, by the author's decision.
#
# The isolation run apportioned the change in our own earlier Table II between
# the evaluation setting (95 and 91 %) and the matched data. Only a reader of
# that earlier draft would ask the question, so the figure and the paragraph
# came out when the reviewer-requested MDP section and training-split panel
# went in. Nothing here was found to be wrong.
#
# The result itself still ships: results/tables/table2_published_reeval.*,
# results/raw-evaluations/seeds10_published_reeval/ (2,500 evaluations), and
# figures/new/fig_decomposition.* which make_figures.py still draws.
#
# These are checked for ABSENCE, not presence. A sentence that mentions the
# 95/91 split without the figure and the analysis behind it would be a claim
# the paper no longer supports, and that is the failure mode worth catching.
RETIRED_ISOLATION = [

    ("isolation: DQN+CQL 193.0 -> 148.6",  "193.0 -> 148.6"),
    ("isolation: Dueling 194.1 -> 149.6",  "194.1 -> 149.6"),
    # NOTE 2026-11-15 audit: this read "95 and 92". The 92 was computed from the
    # ROUNDED table values (194.1-149.6)/(194.1-145.5); at full precision it is
    # (194.1-149.6168)/(194.1-145.4544) = 91.44 %. Deriving a figure from numbers
    # that were already rounded for display is how all three of that day's errors
    # were made.
    ("isolation: config is 95 and 91 %",   "95 and 91"),
    ("isolation: IQL 107.3 -> 107.2",      "107.3 -> 107.2"),
    ("isolation: inert to a tenth of a J", "inertness to a tenth of a joule"),
    ("isolation: IQL whole 3.5 J is data", "3.5 j is the data"),
    ("isolation: data adds 2.2 and 4.2 J", "2.2 and 4.2"),
    ("isolation: data effect signed",      "method-dependent in sign"),
    ("isolation: costs DDQN 34.3 / BC 45.5","34.3 and bc 45.5"),
    ("isolation: share is trajectory, not weights",
                                           "not a fixed attribute of the weights"),
    ("isolation: shares move with no retraining", "with no retraining at all"),
]

PRESENT_PARETO = [
    ("pareto: saving is not traded throughput", "nor is\nthe saving throughput given away".replace("\n", " ")),
    ("pareto: all three carry more traffic",  "carry more traffic than the"),
    ("pareto: the three throughputs",         "21.13, 20.07 and 19.88 against 19.22"),
    ("pareto: each dominates the controller", "pareto-dominates it"),
    ("pareto: per carried bit 100.7 -> 57.1", "100.7 -> 57.1"),
    ("pareto: -43.3 % vs -37.7 % on energy",  "-43.3 % against the -37.7 %"),
]

# The 2026-11-16 training-curve figure surfaced the mechanism behind DDQN's last
# place: its fitted value saturates at the target clip in every seed. Pinned
# because it is the paper's only direct evidence that the ranking is a property
# of the methods and not of our checkpoint rule.
PRESENT_DDQN = [
    ("ddqn: value reaches 49.96 vs the clip", "49.96"),
    ("ddqn: saturates in all ten seeds",      "in all ten seeds"),
    ("ddqn: 95 % of the bound by epoch 39",   "of the bound by epoch 39"),
    ("ddqn: val reward turns negative ep35", "turns negative at epoch 35"),
    ("ddqn: nothing else approaches it",      "largest value either\ncql variant reaches is 8.12".replace("\n", " ")),
    ("ddqn: not a checkpoint-rule artefact",  "no snapshot of that run was healthy to select"),
]

# Added 2026-12-15, for the reviewer comments on the v7 draft. Each of these is
# a claim the review asked for that did not exist before, so nothing older
# protects it. The epoch numbers are the ones that make the train/test split
# worth plotting at all: if the training loss did point at the right snapshot,
# the three-panel figure and this subsection would both be unnecessary.
PRESENT_REVIEW = [
    ("mdp: stated as a finite-horizon MDP", "finite-horizon mdp"),
    ("mdp: joint action is the point",      "putting b inside the action"),
    ("mdp: transition never queried",       "never written down and never queried while learning"),
    ("mdp: offline throughout",             "learning is offline throughout"),
    ("abstract: OFDMA penalty has a number","tested, by 62.8"),
    ("abstract: throughput gain 10.0 %",    "10.0 % more traffic"),
    ("checkpoint: 40 of 50 fits disagree",  "forty of them"),
    ("checkpoint: loss minimum comes late", "epoch 189 or later"),
    ("checkpoint: held-out peaks early",    "peaked by epoch 24"),
    ("fig 5: caption names training split", "the only quantity measured on the"),
    # "held-out split" is drawn INTO fig_training.pdf as the middle panel's own
    # axis title by make_results_figures.py, so this needle is satisfied by the
    # figure, not by the caption. Found by negative test: perturbing the caption
    # left it passing. Keep it (the panel label is the stronger evidence) and
    # guard the caption separately, with a phrase only the caption has.
    ("fig 5: panel titled held-out split",  "held-out split"),
    ("fig 5: caption names held-out panels","middle and bottom"),
    ("fig 5: reward legend uses Eq. 2",     "eq. (2)"),
    ("system: offered load is baseline",    "baseline aggregate load before the mid-episode"),
    ("sensitivity: percentage summaries distinguished", "paired per-seed mean; sec. via uses arm means"),
    ("protocol: threshold pair distinction", "table ii retunes them to 3100/2200"),
    ("protocol: one IQL fit identified",    "one iql fit (training seed 42)"),
    ("config: current units included",      "tx/rx 232/66 ma"),
    ("config: disabled gate identified",    "convergence gate"),
    ("conclusion: service guarantees limited", "no hard per-class service or tail-latency guarantees"),
]

PRESENT_REWARD = [
    ("ablation: Eq.2 best for every user", "best on energy for every method that uses the reward"),
    ("ablation: IQL 103.8 vs 108.9/111.0/120.1", "iql is 103.8 j against 108.9"),
    ("ablation: DQN+CQL 146.4 vs 178.8",   "is 146.4 j against 178.8"),
    ("ablation: Dueling 145.5 vs 180.3",   "is 145.5 j against 180.3"),
    ("ablation: only IQL wins under alternatives",
                                           "only iql beats the controller"),
    ("ablation: reward is a 2nd condition","requires the reward as well as the"),
    ("ablation: saturation span 0.9976",   "0.9976"),
    ("ablation: 'energy' weighting worst on energy", "is the worst on energy"),
    ("ablation: BC is the control",        "behaviour cloning is the control"),
    ("ablation: BC spans 2.6 J",           "spans 2.6"),
]

def source_text(pdf):
    """The flattened text of the files main.tex actually \\inputs.

    A float placed at the top of a column lands between the two halves of a
    paragraph that spans the column break, and pdftotext reads top to bottom,
    so the figure's tick labels end up inside the sentence. No extraction mode
    avoids it: -layout and -raw split it in the same place. The claim is in the
    paper and a reader sees it whole, so a guard must not fail on it.

    This is a FALLBACK only, and a match here is reported differently, because
    matching the source alone would pass a claim that never reached the PDF.
    """
    root = os.path.dirname(os.path.abspath(pdf))
    main = os.path.join(root, "main.tex")
    if not os.path.exists(main):
        return ""
    body = open(main, errors="ignore").read()
    out = [body]
    for rel in re.findall(r"\\input\{([^}]+)\}", body):
        f = os.path.join(root, rel if rel.endswith(".tex") else rel + ".tex")
        if os.path.exists(f):
            inner = open(f, errors="ignore").read()
            out.append(inner)
            for rel2 in re.findall(r"\\input\{([^}]+)\}", inner):
                f2 = os.path.join(root, rel2 if rel2.endswith(".tex") else rel2 + ".tex")
                if os.path.exists(f2):
                    out.append(open(f2, errors="ignore").read())
    t = "\n".join(out)
    t = re.sub(r"(?<!\\)%.*", " ", t)          # drop comments, keep \%
    t = t.replace("\\%", "%").replace("\\,", " ").replace("\\&", "&")
    t = re.sub(r"\\(emph|textit|textbf|mathrm|text)\{([^{}]*)\}", r"\2", t)
    t = re.sub(r"\\[a-zA-Z]+\*?", " ", t)      # remaining macros
    t = re.sub(r"[{}$~]", " ", t)
    t = re.sub(r"[\u2010-\u2015\u2212]", "-", t)
    return re.sub(r"\s+", " ", t).lower()


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    pdf = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "paper", "main.pdf")
    if not os.path.exists(pdf):
        sys.exit(f"no such pdf: {pdf}\nRun ../build.sh first.")
    try:
        txt = subprocess.run(["pdftotext", pdf, "-"], capture_output=True, text=True,
                             check=True).stdout
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        sys.exit(f"pdftotext failed ({e}); install poppler-utils")

    # normalise what IEEEtran/pdftotext do to the source text
    t = txt
    t = re.sub(r"[‐-―−]", "-", t)   # every dash variant -> '-'
    t = t.replace("→", "->").replace("←", "<-")
    t = re.sub(r"\s+", " ", t).lower()

    src = source_text(pdf)

    # pdftotext drops the hyphen when a compound breaks across a line, so
    # "advantage-weighted" is extracted as "advantageweighted". Reflowing any
    # paragraph can therefore break a guard whose claim never changed, and can
    # equally hide a retracted phrase from an absence check. Keep a
    # hyphen-blind view of every pdf-extracted text and test against it too.
    nohy = lambda x: x.replace("-", "")
    t_nh = nohy(t)

    def present(label, needle):
        """In the PDF, or split across a float but provably rendered."""
        nonlocal npass, nfail
        n = needle.lower()
        if n in t:
            npass += 1
            print(f"{'PASS':9s} present: {label}")
            return
        if nohy(n) in t_nh:
            npass += 1
            print(f"{'PASS':9s} present: {label}  (hyphen broken across a line)")
            return
        # Fallback: the sentence is in the source AND every word of it reached
        # the PDF, which is what a float splitting a paragraph looks like.
        split = n in src and all(w in t for w in n.split())
        npass += split; nfail += not split
        tag = "PASS" if split else "**FAIL**"
        note = "  (split by a float)" if split else ""
        print(f"{tag:9s} present: {label}{note}")

    npass = nfail = 0
    for lab, s in PRESENT:
        present(lab, s)
    print()
    for lab, s in PRESENT_DATASET:
        present(lab, s)
    print()

    for lab, s in PRESENT_MECHANISM:
        present(lab, s)
    print()

    for lab, s in PRESENT_PARETO + PRESENT_DDQN + PRESENT_REWARD + PRESENT_REVIEW:
        present(lab, s)
    print()

    for lab, s in RETIRED_ISOLATION:
        ok = s.lower() not in t and nohy(s.lower()) not in t_nh
        npass += ok; nfail += not ok
        print(f"{'PASS' if ok else '**FAIL**':9s} retired: {lab}")
    print()

    for lab, s in ABSENT:
        ok = s.lower() not in t and nohy(s.lower()) not in t_nh
        npass += ok; nfail += not ok
        print(f"{'PASS' if ok else '**FAIL**':9s} absent : {lab}")

    pages = subprocess.run(["pdfinfo", pdf], capture_output=True, text=True).stdout
    m = re.search(r"^Pages:\s+(\d+)", pages, re.M)
    npage = int(m.group(1)) if m else 0
    print()

    # ---- the two conditions SECON rejects a paper for without reading it ----
    #
    # Both are checked here rather than left to a reader's eye, because both are
    # silent: a tenth page and a surviving author name each build cleanly.
    ok = 0 < npage <= PAGE_LIMIT
    npass += ok; nfail += not ok
    print(f"{'PASS' if ok else '**FAIL**':9s} limit  : {npage} pages, limit {PAGE_LIMIT}")

    # Only the anonymous build has to hide the authors, and which build this is
    # comes from the source rather than from a flag, so the two cannot drift.
    src = os.path.join(os.path.dirname(os.path.abspath(pdf)), "main.tex")
    anon = None
    if os.path.exists(src):
        anon = bool(re.search(r"^\s*\\anontrue\s*$", open(src).read(), re.M))
    if anon:
        for lab, needle in IDENTIFYING:
            ok = needle.lower() not in t
            npass += ok; nfail += not ok
            print(f"{'PASS' if ok else '**FAIL**':9s} blind  : {lab}")
    else:
        print(f"{'skip':9s} blind  : main.tex is not \\anontrue, so this is the "
              "camera-ready build")

    # ---- every OTHER pdf this repo publishes, against the same ABSENT list ----
    #
    # A superseded build sitting beside the current one passes every check above,
    # because every check above reads one file. paper/paper.pdf carried eleven
    # retracted strings for weeks for exactly that reason. The sweep is over the
    # tracked files, since those are the ones a reader of the repository gets.
    strays = []
    try:
        root = os.path.dirname(os.path.dirname(os.path.abspath(pdf)))
        listed = subprocess.run(["git", "-C", root, "ls-files", "*.pdf"],
                                capture_output=True, text=True, check=True).stdout
        here_pdf = os.path.realpath(pdf)
        for rel in listed.split():
            full = os.path.join(root, rel)
            if not os.path.exists(full) or os.path.realpath(full) == here_pdf:
                continue
            other = subprocess.run(["pdftotext", full, "-"], capture_output=True,
                                   text=True).stdout
            o = re.sub(r"\s+", " ", re.sub(r"[\u2010-\u2015\u2212]", "-", other)).lower()
            hit = [lab for lab, needle in ABSENT
                   if needle.lower() in o or nohy(needle.lower()) in nohy(o)]
            if hit:
                strays.append((rel, hit))
    except (FileNotFoundError, subprocess.CalledProcessError):
        print(f"{'skip':9s} strays : not a git checkout, so no sweep of other pdfs")
    else:
        ok = not strays
        npass += ok; nfail += not ok
        print(f"{'PASS' if ok else '**FAIL**':9s} strays : "
              f"no other tracked pdf carries a retracted claim")
        for rel, hit in strays:
            print(f"             {rel}: {len(hit)} of them, e.g. {hit[0]}")

    # ---- the markdown this repository ships, against the same ABSENT list ----
    #
    # A reader of the repository reads the README before the PDF, so a retracted
    # number surviving there is as public as one in the paper. Quoted spans are
    # stripped first: the corrections section has to be able to say what the
    # withdrawn claim WAS, and it does that inside quotation marks, which is the
    # difference between recording a claim and making one.
    mdbad = []
    try:
        root = os.path.dirname(os.path.dirname(os.path.abspath(pdf)))
        listed = subprocess.run(["git", "-C", root, "ls-files", "*.md"],
                                capture_output=True, text=True, check=True).stdout
        for rel in listed.split():
            full = os.path.join(root, rel)
            if not os.path.exists(full):
                continue
            raw = open(full, errors="ignore").read()
            # drop quoted spans and code spans, then normalise like the pdf text
            bare = re.sub(r'"[^"]*"|\u201c[^\u201d]*\u201d|`[^`]*`', " ", raw)
            bare = re.sub(r"\s+", " ", re.sub(r"[\u2010-\u2015\u2212]", "-", bare)).lower()
            hit = [lab for lab, needle in ABSENT if needle.lower() in bare]
            if hit:
                mdbad.append((rel, hit))
    except (FileNotFoundError, subprocess.CalledProcessError):
        print(f"{'skip':9s} docs   : not a git checkout, so no sweep of the markdown")
    else:
        ok = not mdbad
        npass += ok; nfail += not ok
        print(f"{'PASS' if ok else '**FAIL**':9s} docs   : "
              f"no tracked markdown asserts a retracted claim")
        for rel, hit in mdbad:
            print(f"             {rel}: {len(hit)} of them, e.g. {hit[0]}")

    # ---- MANIFEST.sha256 against the tree it claims to describe ----
    #
    # The manifest is how a reader tells whether the copy they hold is the copy
    # that produced the numbers, which is worth nothing if it is stale. It was
    # written once at release time and nothing kept it current: five entries
    # were already wrong by the time this check was added. Both directions
    # matter, a changed file and an uncovered one, because a manifest that
    # simply omits a file reports no error at all.
    try:
        root = os.path.dirname(os.path.dirname(os.path.abspath(pdf)))
        man = os.path.join(root, "MANIFEST.sha256")
        listed = subprocess.run(["git", "-C", root, "ls-files"],
                                capture_output=True, text=True, check=True).stdout.split("\n")
        tracked = {f for f in listed if f and f != "MANIFEST.sha256"}
        recorded, changed = set(), []
        for line in open(man):
            h, _, rel = line.partition("  ")
            # removeprefix, not lstrip: lstrip("./") strips a set of
            # characters, so "./.gitignore" came back as "gitignore".
            rel = rel.strip().removeprefix("./")
            if not rel:
                continue
            recorded.add(rel)
            full = os.path.join(root, rel)
            if not os.path.exists(full):
                changed.append(rel)
                continue
            got = hashlib.sha256(open(full, "rb").read()).hexdigest()
            if got != h.strip():
                changed.append(rel)
        missing = sorted(tracked - recorded)
    except (FileNotFoundError, subprocess.CalledProcessError, OSError):
        print(f"{'skip':9s} manifest: no MANIFEST.sha256 or not a git checkout")
    else:
        ok = not changed and not missing
        npass += ok; nfail += not ok
        print(f"{'PASS' if ok else '**FAIL**':9s} manifest: "
              f"{len(recorded)} files, "
              f"{'all current' if ok else 'OUT OF DATE'}")
        if not ok:
            print(f"             {len(changed)} changed or gone, "
                  f"{len(missing)} tracked but unrecorded")
            for rel in (changed[:3] + missing[:3]):
                print(f"             {rel}")
            print("             run ./verify/make_manifest.sh (after the paper "
                  "is rebuilt)")

    print(f"\n{npass} passed, {nfail} failed   (pages: {npage or '?'})")
    print("\nNote: '+83' legitimately appears for the nine-resource-unit result"
          "\n(+83.3 % vs +59.5 %); that is a different experiment from the removed"
          "\n1500 us margin claim, which is why it is not in the ABSENT list.")
    sys.exit(1 if nfail else 0)


if __name__ == "__main__":
    main()
