# Stage Gate

Whether a change to a river-flow model is kept, judged on split-sample validation scores at several gauges. Built for
thalweg's ladder of model stages, but model-agnostic: the inputs are plain arrays of the hours to be scored.

!!! warning "What the interval assumes"

    Water years are treated as independent. Serial correlation in a stage's yearly effect narrows the interval:
    `Result.lag1` reports that correlation, but 33 years resolve it only to about ±0.17. The calibrated stages are held
    fixed, so calibration-sample variance is outside the interval.

## Reading a verdict

- **keep:** it clearly helps, and no loss of m is possible at either end or at any gauge.
- **decide:** it helps, but something needs a person: a loss of m cannot be excluded, a confident loss of at least m/2,
  a gauge whose point estimate is down by m or more, or seeds that disagree.
- **leave out, "confidently worse":** a pooled loss of at least m with an interval wholly below zero.
- **leave out, "no clear benefit":** no clear gain, and a gain of m/2 is excluded.
- **leave out, "could not tell":** no clear gain, but a gain of m/2 is still possible. A longer record or a less
  inconsistent effect could change this.

## Choosing between two alternatives

When neither stage nests in the other, run `compare` both ways with `require_gain=True` and read:

| A→B | B→A | outcome |
|---|---|---|
| keep | not keep | B |
| not keep | keep | A |
| decide (either way) | | a person decides |
| leave out, "confidently worse" | leave out, "confidently worse" | a trade-off: a person decides |
| leave out (any other reason) | leave out (any other reason) | a tie: the caller's declared tie rule |

"Not keep" in the first two rows is always "leave out": keep against decide does not occur. "Confidently worse" is
checked before "helps", so two stages that each beat the other by m or more at one end are both
left out: that is a trade-off, not a tie. Under `require_gain=False`, two equivalent stages give keep both ways, which is
an equivalence question, so the table does not apply.

## API

::: modverif.stagegate
    options:
      show_root_heading: false
      show_source: false
