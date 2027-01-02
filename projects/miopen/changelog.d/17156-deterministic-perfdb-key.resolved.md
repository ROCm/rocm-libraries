* [Conv] Added a `DET` suffix to the text perf-db key when the deterministic attribute is set, so
  deterministic tuning no longer overwrites default-mode user perf-db records. Default-mode keys
  and the SQLite perf-db schema do not change. A deterministic run without a `DET` record uses the
  default-mode config from the shipped system perf-db when that config is valid in deterministic
  mode. It does not use default-mode user perf-db records.
