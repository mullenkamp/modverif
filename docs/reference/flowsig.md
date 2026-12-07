# Flow Signatures

What kind of error a simulation of river flow makes, to read beside the skill scores: the flow-duration signatures of
Yilmaz, Gupta and Wagener (2008), bias by observed-flow decile, annual maxima, the top observed peaks, and the centre of
timing of Stewart, Cayan and Dettinger (2005). Built for thalweg's comparison report, where they explain a verdict and
never vote, but model-agnostic.

!!! warning "One mask for both series"

    Each function takes simulated and observed flow and one `valid` mask. The mask selects the hours for **both**, so
    sim is read only where obs is valid. At a valid hour both must be finite and non-negative; elsewhere either may be
    NaN. A NaN result always comes with a `reason`, and every result carries its counts.

## Reading them

- **FHV and FMS** compare the flow-duration curves, each series sorted on its own, so they are blind to timing. FHV
  is the volume of the top 2 %; FMS is the curve's slope between exceedance 0.2 and 0.7, which describes how the flow
  is spread, not how flashy it is.
- **FLV is not provided.** Yilmaz's low-segment measure is taken in log space from the minimum flow, so it does not
  change when a series is scaled, and one near-zero value dominates it. `flowskill.beta_low` measures the low segment's
  volume instead.
- **Decile bias** is conditioned on the observations: a pure timing error reads as a negative bias in the top decile.
- **Annual maxima** compare sizes in every kept year, but the lag only where the two maxima fall within the window of
  each other. A year is dropped, and counted, when the gauge missed its flood or when its maximum is the edge of a flood
  in the neighbouring year.
- **Peaks** are local maxima whose whole window is valid. A simulated response at the window's edge is "unmatched".
- **The centre of timing** needs a year that starts at low flow. A year that starts at high flow turns a delay into an
  apparent advance.

The baseflow index for simulated and observed flow on the same days is `modverif.flow.bfi_pair`.

## API

::: modverif.flowsig
    options:
      show_root_heading: false
      show_source: false
