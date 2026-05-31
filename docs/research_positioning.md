# Research Positioning

## Field and topic

This prototype sits at the intersection of **machine learning** and **music
technology**, within the established research area of **expressive performance
modelling** in Music Information Retrieval (MIR). Expressive timing — the way a
performer departs from notated, metronomic timing to shape phrases (rubato,
ritardando, agogic accents) — is one of the most studied and least solved
aspects of how music is performed rather than merely notated.

The specific problem chosen here is deliberately narrow: distinguishing
*expressive* timing deviations from *mechanical* (non-expressive) ones at the
level of individual notes, and recovering a tempo curve. This is a real
sub-problem that researchers approach with aligned score–performance corpora,
and it is small enough to implement, evaluate, and reproduce on a laptop.

## Practical relevance

Modelling expressive timing has concrete uses across music technology:

- **Performance rendering / expressive synthesis** — making computer-generated
  performances sound human by predicting where to stretch and compress time.
- **Music education tools** — giving students feedback on whether their timing
  choices read as intentional phrasing or unintended unevenness.
- **Musicological analysis** — quantifying and comparing performance styles
  across performers, eras, and recordings.
- **Score-following and accompaniment systems** — anticipating a soloist's
  expressive timing to keep an automatic accompanist in sync.

Separating expressive from mechanical deviation is a prerequisite for all of
these: a system that cannot tell intentional rubato from noise will either
flatten expression or amplify mistakes.

## How the prototype demonstrates technical implementation ability

The repository shows the full arc from research idea to working, evaluated
software:

- **Problem framing.** A vague topic ("expressive timing") is reduced to a
  precise, testable task with explicit labels and a stated hypothesis.
- **Data engineering.** A controllable generative model produces reproducible
  data with exact ground truth, including hard negatives, in place of a
  copyrighted corpus.
- **Domain feature design.** Features are drawn from how performance researchers
  actually reason about timing (inter-onset intervals, local tempo, score-relative
  position, windowed context) rather than generic black-box inputs.
- **Sound experimental method.** A tuned, fair baseline is compared against an
  improved method; data is split by piece to avoid leakage; metrics are chosen
  appropriately for class imbalance.
- **Reproducibility and engineering hygiene.** One deterministic entry point,
  seeded randomness, modular code, docstrings, tests, and saved artefacts.
- **Honest interpretation.** The improvement is reported as the modest effect it
  is, with feature-importance evidence for *why* it occurs, and with limitations
  stated directly rather than hidden.

The emphasis throughout is on the *methodology* — translating a research question
into a clean, reproducible implementation with a defensible evaluation — which is
the transferable skill the prototype is meant to evidence.
