# Water Balance and Baseflow

Water years, coverage, annual volumes and the step tests behind thalweg's step-0 water-balance gate. Also the baseflow
index: the Lyne–Hollick filter as Ladson et al. (2013) standardise it (`lyne_hollick`, `daily_means`, `bfi`), and
`bfi_pair` for simulated and observed flow filtered over the same days.

!!! warning "Coverage is measured against the calendar"

    An hour absent from the input is as missing as one that is NaN. Counting only the hours present would let
    a record with whole months absent report full coverage.

## API

::: modverif.flow
    options:
      show_root_heading: false
      show_source: false
