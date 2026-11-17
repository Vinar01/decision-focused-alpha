# Feature registry

Versioned definitions from `src/dfalpha/features.py`. These are candidate financial hypotheses, not assumed profitable alphas. All features are computed after the signal-day close and traded no earlier than the next session. Raw missingness stays explicit; model missing inputs become neutral zero after contemporaneous eligible ranking. No fundamentals or historical sector labels are invented.

## mom_21 (momentum)

Formula: `C[t]/C[t-21]-1`. Lookback: 21 sessions. Input: adjusted close. Direction multiplier: 1.

Hypothesis: persistent gradual information diffusion. Weakness: momentum crashes and overlapping hypotheses.

Availability: after signal-day close; execution no earlier than next session. Missing policy: retain NaN in raw; contemporaneous eligible cross-sectional rank; then neutral zero for model. Normalization: 2*(average rank - 1)/(finite eligible count - 1)-1, times fixed direction; no fitted full-sample moments.

## mom_63 (momentum)

Formula: `C[t]/C[t-63]-1`. Lookback: 63 sessions. Input: adjusted close. Direction multiplier: 1.

Hypothesis: persistent gradual information diffusion. Weakness: momentum crashes and overlapping hypotheses.

Availability: after signal-day close; execution no earlier than next session. Missing policy: retain NaN in raw; contemporaneous eligible cross-sectional rank; then neutral zero for model. Normalization: 2*(average rank - 1)/(finite eligible count - 1)-1, times fixed direction; no fitted full-sample moments.

## mom_126 (momentum)

Formula: `C[t]/C[t-126]-1`. Lookback: 126 sessions. Input: adjusted close. Direction multiplier: 1.

Hypothesis: persistent gradual information diffusion. Weakness: momentum crashes and overlapping hypotheses.

Availability: after signal-day close; execution no earlier than next session. Missing policy: retain NaN in raw; contemporaneous eligible cross-sectional rank; then neutral zero for model. Normalization: 2*(average rank - 1)/(finite eligible count - 1)-1, times fixed direction; no fitted full-sample moments.

## mom_252 (momentum)

Formula: `C[t]/C[t-252]-1`. Lookback: 252 sessions. Input: adjusted close. Direction multiplier: 1.

Hypothesis: persistent gradual information diffusion. Weakness: momentum crashes and overlapping hypotheses.

Availability: after signal-day close; execution no earlier than next session. Missing policy: retain NaN in raw; contemporaneous eligible cross-sectional rank; then neutral zero for model. Normalization: 2*(average rank - 1)/(finite eligible count - 1)-1, times fixed direction; no fitted full-sample moments.

## mom_skip (momentum)

Formula: `C[t-21]/C[t-252]-1`. Lookback: 252 sessions. Input: adjusted close. Direction multiplier: 1.

Hypothesis: long momentum excluding recent reversal. Weakness: slow adaptation.

Availability: after signal-day close; execution no earlier than next session. Missing policy: retain NaN in raw; contemporaneous eligible cross-sectional rank; then neutral zero for model. Normalization: 2*(average rank - 1)/(finite eligible count - 1)-1, times fixed direction; no fitted full-sample moments.

## mom_risk (momentum)

Formula: `(C[t]/C[t-63]-1)/(std(r,63)*sqrt(63))`. Lookback: 63 sessions. Input: adjusted close. Direction multiplier: 1.

Hypothesis: trend quality per unit risk. Weakness: unstable low-vol denominator.

Availability: after signal-day close; execution no earlier than next session. Missing policy: retain NaN in raw; contemporaneous eligible cross-sectional rank; then neutral zero for model. Normalization: 2*(average rank - 1)/(finite eligible count - 1)-1, times fixed direction; no fitted full-sample moments.

## rev_1 (reversal)

Formula: `C[t]/C[t-1]-1`. Lookback: 1 sessions. Input: adjusted close. Direction multiplier: -1.

Hypothesis: temporary liquidity pressure reverses. Weakness: spread and execution sensitivity.

Availability: after signal-day close; execution no earlier than next session. Missing policy: retain NaN in raw; contemporaneous eligible cross-sectional rank; then neutral zero for model. Normalization: 2*(average rank - 1)/(finite eligible count - 1)-1, times fixed direction; no fitted full-sample moments.

## rev_5 (reversal)

Formula: `C[t]/C[t-5]-1`. Lookback: 5 sessions. Input: adjusted close. Direction multiplier: -1.

Hypothesis: temporary liquidity pressure reverses. Weakness: spread and execution sensitivity.

Availability: after signal-day close; execution no earlier than next session. Missing policy: retain NaN in raw; contemporaneous eligible cross-sectional rank; then neutral zero for model. Normalization: 2*(average rank - 1)/(finite eligible count - 1)-1, times fixed direction; no fitted full-sample moments.

## rev_scaled (reversal)

Formula: `sum(r,5)/(std(r,21)*sqrt(5))`. Lookback: 21 sessions. Input: adjusted close. Direction multiplier: -1.

Hypothesis: volatility-scaled dislocation. Weakness: reversal may instead be news.

Availability: after signal-day close; execution no earlier than next session. Missing policy: retain NaN in raw; contemporaneous eligible cross-sectional rank; then neutral zero for model. Normalization: 2*(average rank - 1)/(finite eligible count - 1)-1, times fixed direction; no fitted full-sample moments.

## level_deviation (reversal)

Formula: `C[t]/mean(C,21)-1`. Lookback: 21 sessions. Input: adjusted close. Direction multiplier: -1.

Hypothesis: deviation from recent reference. Weakness: trends can persist.

Availability: after signal-day close; execution no earlier than next session. Missing policy: retain NaN in raw; contemporaneous eligible cross-sectional rank; then neutral zero for model. Normalization: 2*(average rank - 1)/(finite eligible count - 1)-1, times fixed direction; no fitted full-sample moments.

## vol_21 (volatility)

Formula: `std(r,21)`. Lookback: 21 sessions. Input: adjusted close. Direction multiplier: -1.

Hypothesis: low-risk anomaly candidate. Weakness: may be sector exposure.

Availability: after signal-day close; execution no earlier than next session. Missing policy: retain NaN in raw; contemporaneous eligible cross-sectional rank; then neutral zero for model. Normalization: 2*(average rank - 1)/(finite eligible count - 1)-1, times fixed direction; no fitted full-sample moments.

## vol_63 (volatility)

Formula: `std(r,63)`. Lookback: 63 sessions. Input: adjusted close. Direction multiplier: -1.

Hypothesis: persistent risk demand. Weakness: correlated with short volatility.

Availability: after signal-day close; execution no earlier than next session. Missing policy: retain NaN in raw; contemporaneous eligible cross-sectional rank; then neutral zero for model. Normalization: 2*(average rank - 1)/(finite eligible count - 1)-1, times fixed direction; no fitted full-sample moments.

## downside_vol (volatility)

Formula: `sqrt(mean(min(r,0)^2,21))`. Lookback: 21 sessions. Input: adjusted close. Direction multiplier: -1.

Hypothesis: downside-risk aversion. Weakness: asymmetric news.

Availability: after signal-day close; execution no earlier than next session. Missing policy: retain NaN in raw; contemporaneous eligible cross-sectional rank; then neutral zero for model. Normalization: 2*(average rank - 1)/(finite eligible count - 1)-1, times fixed direction; no fitted full-sample moments.

## vol_change (volatility)

Formula: `std(r,5)/std(r,63)-1`. Lookback: 63 sessions. Input: adjusted close. Direction multiplier: -1.

Hypothesis: risk expansion warning. Weakness: ambiguous return direction.

Availability: after signal-day close; execution no earlier than next session. Missing policy: retain NaN in raw; contemporaneous eligible cross-sectional rank; then neutral zero for model. Normalization: 2*(average rank - 1)/(finite eligible count - 1)-1, times fixed direction; no fitted full-sample moments.

## skew_63 (volatility)

Formula: `rolling skew(r,63)`. Lookback: 63 sessions. Input: adjusted close. Direction multiplier: -1.

Hypothesis: lottery demand. Weakness: noisy higher moments.

Availability: after signal-day close; execution no earlier than next session. Missing policy: retain NaN in raw; contemporaneous eligible cross-sectional rank; then neutral zero for model. Normalization: 2*(average rank - 1)/(finite eligible count - 1)-1, times fixed direction; no fitted full-sample moments.

## tail_max (volatility)

Formula: `max(r,21)`. Lookback: 21 sessions. Input: adjusted close. Direction multiplier: -1.

Hypothesis: lottery-like extreme returns. Weakness: event confounding.

Availability: after signal-day close; execution no earlier than next session. Missing policy: retain NaN in raw; contemporaneous eligible cross-sectional rank; then neutral zero for model. Normalization: 2*(average rank - 1)/(finite eligible count - 1)-1, times fixed direction; no fitted full-sample moments.

## rel_volume (liquidity)

Formula: `V[t]/mean(V,21)-1`. Lookback: 21 sessions. Input: volume. Direction multiplier: 1.

Hypothesis: attention/information arrival. Weakness: direction not universal.

Availability: after signal-day close; execution no earlier than next session. Missing policy: retain NaN in raw; contemporaneous eligible cross-sectional rank; then neutral zero for model. Normalization: 2*(average rank - 1)/(finite eligible count - 1)-1, times fixed direction; no fitted full-sample moments.

## volume_surprise (liquidity)

Formula: `(log(1+V)-mean(log(1+V),63))/std(log(1+V),63)`. Lookback: 63 sessions. Input: volume. Direction multiplier: -1.

Hypothesis: attention reversal. Weakness: volume revisions/splits.

Availability: after signal-day close; execution no earlier than next session. Missing policy: retain NaN in raw; contemporaneous eligible cross-sectional rank; then neutral zero for model. Normalization: 2*(average rank - 1)/(finite eligible count - 1)-1, times fixed direction; no fitted full-sample moments.

## amihud (liquidity)

Formula: `mean(abs(r)/(raw_close*V),21)`. Lookback: 21 sessions. Input: adjusted close, raw close, volume. Direction multiplier: 1.

Hypothesis: illiquidity compensation. Weakness: costs may dominate.

Availability: after signal-day close; execution no earlier than next session. Missing policy: retain NaN in raw; contemporaneous eligible cross-sectional rank; then neutral zero for model. Normalization: 2*(average rank - 1)/(finite eligible count - 1)-1, times fixed direction; no fitted full-sample moments.

## dollar_volume (liquidity)

Formula: `log(mean(raw_close*V,21))`. Lookback: 21 sessions. Input: raw close, volume. Direction multiplier: -1.

Hypothesis: liquidity/size proxy. Weakness: not share turnover or market cap.

Availability: after signal-day close; execution no earlier than next session. Missing policy: retain NaN in raw; contemporaneous eligible cross-sectional rank; then neutral zero for model. Normalization: 2*(average rank - 1)/(finite eligible count - 1)-1, times fixed direction; no fitted full-sample moments.

## signed_volume (liquidity)

Formula: `sum(sign(r)*V,21)/sum(V,21)`. Lookback: 21 sessions. Input: adjusted close, volume. Direction multiplier: 1.

Hypothesis: persistent directional flow proxy. Weakness: not actual order flow.

Availability: after signal-day close; execution no earlier than next session. Missing policy: retain NaN in raw; contemporaneous eligible cross-sectional rank; then neutral zero for model. Normalization: 2*(average rank - 1)/(finite eligible count - 1)-1, times fixed direction; no fitted full-sample moments.

## price_volume_corr (liquidity)

Formula: `corr(r,change(log(1+V)),21)`. Lookback: 22 sessions. Input: adjusted close, volume. Direction multiplier: -1.

Hypothesis: crowded volume-return response. Weakness: noise and event sensitivity.

Availability: after signal-day close; execution no earlier than next session. Missing policy: retain NaN in raw; contemporaneous eligible cross-sectional rank; then neutral zero for model. Normalization: 2*(average rank - 1)/(finite eligible count - 1)-1, times fixed direction; no fitted full-sample moments.

## beta_63 (risk)

Formula: `cov(r,m,63)/var(m,63)`. Lookback: 63 sessions. Input: adjusted close, SPY adjusted close. Direction multiplier: -1.

Hypothesis: low-beta candidate. Weakness: risk model errors.

Availability: after signal-day close; execution no earlier than next session. Missing policy: retain NaN in raw; contemporaneous eligible cross-sectional rank; then neutral zero for model. Normalization: 2*(average rank - 1)/(finite eligible count - 1)-1, times fixed direction; no fitted full-sample moments.

## market_corr (risk)

Formula: `corr(r,m,63)`. Lookback: 63 sessions. Input: adjusted close, SPY adjusted close. Direction multiplier: -1.

Hypothesis: idiosyncratic diversification. Weakness: not necessarily rewarded.

Availability: after signal-day close; execution no earlier than next session. Missing policy: retain NaN in raw; contemporaneous eligible cross-sectional rank; then neutral zero for model. Normalization: 2*(average rank - 1)/(finite eligible count - 1)-1, times fixed direction; no fitted full-sample moments.

## residual_mom (risk)

Formula: `sum(r,21)-beta_63*sum(m,21)`. Lookback: 63 sessions. Input: adjusted close, SPY adjusted close. Direction multiplier: 1.

Hypothesis: market-adjusted trend. Weakness: one-factor residual only.

Availability: after signal-day close; execution no earlier than next session. Missing policy: retain NaN in raw; contemporaneous eligible cross-sectional rank; then neutral zero for model. Normalization: 2*(average rank - 1)/(finite eligible count - 1)-1, times fixed direction; no fitted full-sample moments.

## residual_rev (risk)

Formula: `r[t]-beta_63*m[t]`. Lookback: 63 sessions. Input: adjusted close, SPY adjusted close. Direction multiplier: -1.

Hypothesis: stock-specific reversal. Weakness: beta instability.

Availability: after signal-day close; execution no earlier than next session. Missing policy: retain NaN in raw; contemporaneous eligible cross-sectional rank; then neutral zero for model. Normalization: 2*(average rank - 1)/(finite eligible count - 1)-1, times fixed direction; no fitted full-sample moments.

## idio_vol (risk)

Formula: `sqrt(max(var(r,63)-beta_63^2*var(m,63),0))`. Lookback: 63 sessions. Input: adjusted close, SPY adjusted close. Direction multiplier: -1.

Hypothesis: idiosyncratic volatility anomaly. Weakness: one-factor misspecification.

Availability: after signal-day close; execution no earlier than next session. Missing policy: retain NaN in raw; contemporaneous eligible cross-sectional rank; then neutral zero for model. Normalization: 2*(average rank - 1)/(finite eligible count - 1)-1, times fixed direction; no fitted full-sample moments.

## high_distance (trend_shape)

Formula: `C[t]/max(C,252)-1`. Lookback: 252 sessions. Input: adjusted close. Direction multiplier: 1.

Hypothesis: 52-week high anchoring. Weakness: price adjustment sensitivity.

Availability: after signal-day close; execution no earlier than next session. Missing policy: retain NaN in raw; contemporaneous eligible cross-sectional rank; then neutral zero for model. Normalization: 2*(average rank - 1)/(finite eligible count - 1)-1, times fixed direction; no fitted full-sample moments.

## drawdown_63 (trend_shape)

Formula: `C[t]/max(C,63)-1`. Lookback: 63 sessions. Input: adjusted close. Direction multiplier: 1.

Hypothesis: shorter drawdown persistence. Weakness: overlap with high distance.

Availability: after signal-day close; execution no earlier than next session. Missing policy: retain NaN in raw; contemporaneous eligible cross-sectional rank; then neutral zero for model. Normalization: 2*(average rank - 1)/(finite eligible count - 1)-1, times fixed direction; no fitted full-sample moments.

## trend_consistency (trend_shape)

Formula: `mean(sign(r),63)`. Lookback: 63 sessions. Input: adjusted close. Direction multiplier: 1.

Hypothesis: steady directional persistence. Weakness: ignores return magnitude.

Availability: after signal-day close; execution no earlier than next session. Missing policy: retain NaN in raw; contemporaneous eligible cross-sectional rank; then neutral zero for model. Normalization: 2*(average rank - 1)/(finite eligible count - 1)-1, times fixed direction; no fitted full-sample moments.
