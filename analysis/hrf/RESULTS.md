# Simulation results

## Observation rule and response geometry

A feedforward bank of 16 Gaussian channels received the same sequence of positions in each of five 32 s cycles. Tuning followed either circular or interval distance. Each channel depended only on the current input before observation. We compared instantaneous observation, a pure six-second delay and convolution with an illustrative double-gamma HRF. The reference calculation used a tuning width of two steps and no measurement noise. We used zero lag for instantaneous observation and a six-second lag for the other two rules. The first two rules therefore give identical aligned responses.

| Input | Observation | L | E | A | B₂ | B₆ | B₆ − A |
|---|---|---:|---:|---:|---:|---:|---:|
| Circle | Direct or pure delay | 0.8789 | 0.0000 | 0.3096 | 0.5916 | 1.1885 | 0.8789 |
| Circle | HRF | 0.9453 | 0.0000 | 0.2942 | 0.5687 | 1.2395 | 0.9453 |
| Interval | Direct or pure delay | 0.0937 | 0.6617 | 1.0000 | 0.4196 | 1.0302 | 0.0302 |
| Interval | HRF | 0.6110 | 0.1289 | 0.4278 | 0.4632 | 1.0313 | 0.6035 |

A pure delay preserves the set of noiseless patterns. Temporal filtering changes the patterns near the reset. In the reference interval model, filtering lowered the largest distance between successive positions from 1.0000 to 0.4278. The smallest distance between positions separated by at least six steps along the cycle changed little. The filtered interval thus supported a loop even without interactions between channels. The unfiltered interval already exhibited a short H₁ interval. The size of the effect depends on tuning and sampling.

## Timing and sweep reversal

For the filtered interval at width two, changing the assumed lag altered the assigned endpoints but preserved the noiseless point cloud and its persistence. The distance to the matched physical position was smaller than that to the matched elapsed step at all three lags.

| Assumed lag in seconds | L | E | Position distance | Time distance | Time minus position |
|---|---:|---:|---:|---:|---:|
| 4 | 0.6110 | 0.1060 | 0.4310 | 0.9836 | 0.5525 |
| 6 | 0.6110 | 0.1289 | 0.1782 | 0.9836 | 0.8054 |
| 8 | 0.6110 | −0.0066 | 0.7221 | 0.9836 | 0.2615 |

The two distances are scaled distances in response space. Timing errors can change even the sign of their difference. For example, applying a six-second correction to the direct interval response, whose true delay is zero, gave a difference of −0.1424 at width two.

## Tuning and measurement noise

| Width in steps | L, pure delay | L, HRF | Median L, HRF with noise SD 0.10 | Median L, HRF with noise SD 0.25 |
|---|---:|---:|---:|---:|
| 1 | 0.0574 | 0.6222 | 0.5423 | 0.3020 |
| 2 | 0.0937 | 0.6110 | 0.5961 | 0.4523 |
| 3 | 0.0000 | 0.5536 | 0.5237 | 0.3945 |

These interval calculations used six-second alignment. The first two columns give noiseless values. Each noisy cell summarizes 64 draws. The position match was closer in every draw for each combination of the three widths, three lags and two nonzero noise levels under HRF filtering. The settings share noise draws. The results give a constructive example of how temporal filtering can increase persistence, reduce relative endpoint separation and retain positional information. They do not establish the mechanism underlying the measured fMRI responses.
