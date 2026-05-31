# Limitations and Future Work

This is a research prototype. Its purpose is to demonstrate a clean, evaluated,
reproducible pipeline for one narrow problem — not to provide a production
expressive-performance analyser. The limitations below are stated plainly.

## Limitations

### Data is synthetic
The dataset is produced by a generative simulator, not collected from real
performances. The simulator encodes only a few expressive mechanisms
(phrase-final ritardandi, local rubato bumps, motor noise). Real human timing is
richer and more idiosyncratic: it interacts with dynamics, articulation, voice
leading, pedalling, and performer-specific style. Results here therefore measure
how well the methods recover *the simulator's* notion of expression, which is a
proxy for — not a substitute for — performance on real corpora.

### Labels are defined by the generator
Because the simulator assigns the ground-truth labels, the task is partly
circular: a method that reverse-engineers the generator will score well. Real
expressive-timing annotation is subjective and lacks a single ground truth;
musicologists disagree about where rubato begins and ends. The clean labels here
are a modelling convenience, not a claim about objective musical reality.

### Single-instrument, monophonic-grid assumption
The model treats notes as a single onset stream on a metric grid. It does not
model polyphony, chord asynchrony (melody-lead), multiple simultaneous voices,
or score-to-performance alignment errors — all of which are central, hard
problems in real systems and are assumed solved here.

### Simplified improved method
The "improved" method uses a random forest plus majority-vote smoothing rather
than a true sequence model. The smoothing captures the contiguity prior but does
not model transition probabilities or long-range structure the way an HMM, CRF,
or recurrent/transformer model would.

### Modest effect size
The improvement over the baseline is small (≈ +0.08 macro-F1). This is honest
and expected for a clean synthetic setting where the baseline is already tuned;
it should not be read as evidence of a large practical gain.

## Future work

- **Real data.** Validate on aligned corpora such as the Vienna 4x22 corpus or
  the ASAP dataset, including the additional alignment and polyphony challenges
  those bring.
- **Sequence models.** Replace majority-vote smoothing with an HMM or CRF, or a
  small recurrent model, to model gesture transitions explicitly and compare
  fairly against the random-forest-plus-smoothing approach.
- **Richer features.** Incorporate dynamics (velocity), articulation (note
  duration ratios), and metric salience, which interact strongly with timing.
- **Polyphony and voices.** Extend from a single onset stream to multi-voice
  representations and model chord asynchrony.
- **Continuous tempo-curve regression.** Predict a smooth tempo curve directly
  and evaluate with curve-distance metrics, in addition to the discrete
  classification framing used here.
- **Cross-performer generalisation.** Test whether models trained on some
  performers transfer to unseen performers and repertoire.
