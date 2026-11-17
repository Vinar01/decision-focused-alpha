# Attribution

`Diffble-card-SR/` is an unmodified local checkout of https://github.com/feuerwerksh/Diffble-card-SR at `8bc1e802b834bf82fe144e98cdd9e2227607c3e7`. Its MIT license is copied as `UPSTREAM_LICENSE`. Restore with:

```sh
git clone https://github.com/feuerwerksh/Diffble-card-SR.git third_party/Diffble-card-SR
git -C third_party/Diffble-card-SR checkout 8bc1e802b834bf82fe144e98cdd9e2227607c3e7
```

Reproduction invokes that checkout directly. The independent `src/dfalpha` modules are new implementations, not copied upstream code. Tests import upstream to demonstrate audited behavior. No Open Source Asset Pricing code or dataset is redistributed. Price data and the paper are separately sourced, not covered by this repository's code license. No right to redistribute vendor data is implied.
