# Data provenance and limitations

## Reproduction

Source: Yahoo Finance through the unchanged official generator (pinned yfinance 1.2.2 and pandas 2.3.3). Universe: download-date Wikipedia EURO STOXX 50 list, followed by upstream full-history return filtering. Date request: 2016-01-01 to 2025-12-31, end exclusive. Snapshot: `data/raw/euro50_upstream_v1/euro50_160101_251231.csv`; checksum in its manifest and reproduction run metadata. Original raw OHLC/actions were not retained by the upstream generator; only its output return snapshot is preserved. Original authors' data are absent.

The download produced 2,559 rows and 47 assets. This matches the paper's stated asset count but does not establish identical members, adjustments, returns or membership continuity. Current selection, complete-history screening and implicit forward fill are intentionally retained for code reproduction, not endorsed.

## Extension

Source: Yahoo Finance via `Ticker.history(auto_adjust=False, actions=True)`. Immutable per-symbol CSVs retain raw OHLC, adjusted close, volume, dividends and splits. `data/raw/us_liquid_fixed_v1/panel.parquet` consolidates the provider response; manifest contains download UTC, package version, requested universe/dates, counts, missingness and SHA-256 for every file. Repeated download verifies hashes and refuses to silently replace a completed snapshot. Do not publicly redistribute vendor data without separately checking rights.

The prespecified 36 US stocks plus SPY each have 3,270 observations, 2013-01-02 to 2025-12-31. This is a **limited-data, survivor-selected prototype**. Tickers are snapshot identifiers, not a corporate-action-aware permanent identifier master. The choice made in 2026 conditions on survival and liquidity. No claim of point-in-time universe construction is made. There are no delisted securities, historical index constituent tables or historical borrow/sector records. Corporate actions are recorded but adjusted-price reconstruction is delegated to the vendor. Retrospectively revised factors may affect features.

Returns consistently use adjusted close ratios with `fill_method=None`. Raw close times unadjusted volume estimates observed dollar volume. Mixing raw and adjusted prices in *return calculation* is prohibited; using raw dollar volume as its own distinct input is intentional. Delisting returns are never imputed. A missing price for an eligible, potentially held asset aborts sample preparation or marking. A production feed must provide permanent IDs, effective dated membership and classification, delisting/recovery returns, action factors and true availability timestamps; conforming panels can be passed to `Panel` after independent validation.

Processed versions contain raw snapshot hash, feature/data source hashes, complete config, feature parquet, NPZ arrays, registry and raw coverage CSV. Financial features and risk use historical observations through signal close only. The market-proxy observed dates serve as the session calendar. A professional exchange-calendar/data reconciliation remains outstanding. Execution prices are total-return close proxies, not auction records.

## Open Source Asset Pricing investigation

Read the official [FAQ](https://www.openassetpricing.com/faq/), [code documentation](https://www.openassetpricing.com/code/) and [repository](https://github.com/OpenSourceAP/CrossSection). Their current documentation links public signals/portfolio datasets to Hugging Face, but reconstruction of stock-level portfolio returns requires CRSP files obtained through WRDS. No credentials or licensed return snapshot were supplied or located. Public characteristic availability is not evidence of unrestricted complete equity return/price coverage. No OpenAP data or GPL code was used or redistributed here. The website data endpoint timed out during browsing; the FAQ and repository were accessible.

## Consequence for inference

The experiments can test whether the implemented objectives differ on this specified panel under the stated simulator. They cannot establish institutionally realistic alpha or remove survivor, execution, borrow and researcher-selection bias. The economic hypothesis remains conditional on this dataset until replicated on point-in-time holdings and delistings.
