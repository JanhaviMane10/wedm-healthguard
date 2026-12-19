# Executive summary (one page, non-technical)

**Problem.** At Ruturaj Wirecut (Kolhapur), wire EDM machines stop when wear parts give out: power-feed
contacts, dielectric filters, deionizer resin and wire guides. Today these are replaced on fixed intervals
or after a failure. A surprise failure in the middle of a long die job costs machine hours, scrap risk
and delivery dates.

**What I built.** WEDM-HealthGuard, a dashboard that tells the supervisor, for each machine:
1. how many cutting hours each wear part has left,
2. what is wearing it out (for example, high-energy roughing cuts, aluminium jobs clogging the filter,
   hot water in summer), and
3. what to do and when, with the rupee cost of acting now versus waiting for a failure.
Before a job, it also predicts surface finish, cutting time and wire-break risk, and suggests
safer settings.

**Results.**
* Remaining-life error is **3-6x lower** than fixed replacement intervals on machines the model never saw.
* **80-100%** of failures were flagged before they happened (backtest).
* The cut-quality model predicts D2 steel surface roughness within about 3% (16 published experiments).
* The same methods, tested on NASA's real jet-engine failure data, perform in line with published
  research (see the benchmark tab).

**Limits, stated plainly.** No public wire EDM wear data exists, so the machine-life models were built on a
simulator calibrated to published maintenance intervals. Before relying on the hour counts, the
shop should log about 3 months of shift data (template included, about 2 minutes per shift) and retrain.

**Recommendation.** Start shift logging on the Mitsubishi MV1200S/MV2400S and the Fanuc Robocut now. Review
the dashboard's maintenance list at each shift change, and retrain after one quarter.
