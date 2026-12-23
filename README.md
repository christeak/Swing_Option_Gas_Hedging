# Swing Option for Gas Hedging — LSMC Pricing

Pricing and hedging of a **gas swing option** with **Least-Squares Monte Carlo** (Longstaff–Schwartz): optimal exercise by backward induction, Take-or-Pay constraint, forward delta and vega, sensitivity to volatility and mean reversion, and weather-correlated prices.

## Problem

A gas utility is short gas: it must supply its customers, and its demand swings with the weather. It needs a hedge that caps its purchase price **and** follows its volume. The natural product is a **call swing option**: the right to buy gas at a fixed strike, with flexibility on the volume taken each day.

| Term | Value |
|---|---|
| Delivery period | 1 month, 30 daily exercise dates |
| Strike | K = 3.20 $/MMBtu |
| Base volume (DCQ) | 10,000 MMBtu/day |
| Swing rights | at most 10 days deviating from base |
| Daily range on a swing day | 80%–120% of DCQ |
| Take-or-Pay (optional) | penalty per unit if total volume < Q_min |

## Method

1. **Spot model.** Arithmetic Ornstein–Uhlenbeck, `dS = κ(θ − S)dt + σ dW`, simulated exactly. θ is calibrated so that `E[S_T]` matches the forward.
2. **Optimizer.** Bellman recursion on the state *(swings left n, net up-swings k)*, i.e. 121 states. The optimal deviation is always ±20% (bang-bang). Conditional expectations are estimated by regression on polynomial functions of the spot (LSMC). The estimates are used to decide, and realised cash flows are passed back to earlier dates.
3. **Pricing.** The policy is estimated on one set of paths and applied to an independent set, which gives an out-of-sample value (a lower bound). Perfect foresight gives an upper bound.
4. **Greeks.** Pathwise derivatives with a frozen policy (envelope theorem), checked against bump-and-reprice with common random numbers:
   - forward delta per delivery day `Δ_i = e^{−r t_i} E[q_i*]`
   - vega `ν = (1/σ) Σ e^{−r t_i} Cov(q_i*, S_{t_i})`

## Key results (κ = 15, σ = 1.6, r = 2%)

| Quantity | Value |
|---|---|
| Swing rights (out-of-sample) | **5,269 ± 15** (≈ 0.018 $/MMBtu) |
| Perfect-foresight upper bound | 6,204 (LSMC captures ≈ 85%) |
| Forward delta (holder) | ≈ 299,730 MMBtu, almost all from the forward leg |
| Vega | ≈ 3,290 (≈ 33 per 0.01 of absolute vol) |
| Value with Q_min = 100% (ToP at K/5) | 3,490 |

- The flexibility is **nearly delta-neutral** at the money. The seller of the swing hedges by **buying ≈ DCQ of forwards per delivery day** and buying options for its short vega.
- The value is **exactly linear in σ**: arithmetic OU, at the money.
- **Mean reversion** lowers the value less than it lowers dispersion: from κ = 0.5 to 50, sd(S_T) falls 65% but the value only 42%.
- A cheap Take-or-Pay penalty turns the minimum volume into a price the holder sometimes chooses to pay (up to ≈ 19% of paths).
- When part of the price risk comes from **persistent weather**, the value falls at equal terminal variance. Observing the weather improves the policy by ≤ 1.3%.

<p align="center">
  <img src="figures/exercise_behaviour.png" width="90%">
</p>
<p align="center">
  <img src="figures/sensitivity.png" width="90%">
</p>

## Repository structure

```
notebooks/Swing_Option_LSMC.ipynb   full study: model, optimizer, pricing, Greeks, analysis, conclusions
src/swing_option.py                 path generation, LSMC optimizer and pricer (same code as the notebook)
figures/                            plots used in this README
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/Swing_Option_LSMC.ipynb   # full study (~3 min)
python src/swing_option.py                           # quick pricing of the base contract
```

## Limitations and next steps

- The price assumes **rational (optimal) exercise**. A utility exercising by demand would capture less, so this price is the seller's worst case.
- **Model**: arithmetic OU (negative prices possible), constant θ instead of a market forward curve, no seasonality, (σ, κ) not calibrated.
- **Next steps**: model built on the forward curve `S_t = F(0,t) + Y_t` with seasonality, calibration to TTF / Henry Hub, a two-factor model, a dual (Andersen–Broadie) upper bound, and demand-driven exercise with a weather–volume model.

## References

- Longstaff, F. & Schwartz, E. (2001). *Valuing American Options by Simulation: A Simple Least-Squares Approach.* Review of Financial Studies.
- Jaillet, P., Ronn, E. & Tompaidis, S. (2004). *Valuation of Commodity-Based Swing Options.* Management Science.
- Bardou, O., Bouthemy, S. & Pagès, G. (2009). *Optimal Quantization for the Pricing of Swing Options.* Applied Mathematical Finance.
- Andersen, L. & Broadie, M. (2004). *Primal-Dual Simulation Algorithm for Pricing Multidimensional American Options.* Management Science.
