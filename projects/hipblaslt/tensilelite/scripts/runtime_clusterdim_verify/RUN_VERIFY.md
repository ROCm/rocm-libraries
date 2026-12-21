# 在另一台機器跑 runtime ClusterDim GPU 驗證

驗證內容：rebase 到 origin/develop 之後的 runtime ClusterDim `[-1,-1]` kernel，對照未修改的
develop static `[X,Y]` kernel，檢查兩件事：

- multicast mask（`run_verify.sh`）：四方交叉驗證 `run_xval.sh`，通過後全掃 `run_all.sh`
  （9 個 MT × 47 個 cluster shape，其中 4 個是 sparse，檢查 TDM metadata 的 multicast mask）。
- ClusterAIDRemap（`run_aid_verify.sh`）：四方交叉驗證 `run_aid_xval.sh`，通過後全掃 `run_aid.sh`
  （2 個 MT × 47 個 shape），再跑 `run_aid_mask.sh`：同樣的 kernel 與 problem，在
  `label_TDMInitA:` dump remap 後重算的 multicast mask（multicast 全掃關掉 AID、`run_aid.sh`
  不 dump mask，只有這一步檢查它）。

四方 = develop / runtime kernel × debug buffer dump / 未修改 kernel 的 rocgdb 讀 SGPR。

## 目前進度（2026-12-21）

全部在單張 gfx1250（SPX，8 XCC / 2 AID）上跑，以 amd-smi 確認無人使用後用 flock 獨佔
（該機器沒有 `gpu-guard`）。

batch = 1：

- multicast 四方交叉驗證：PASS（mt16x256_mxf4，2x8 / 3x5 / 7x2，四種方法 record 完全一致）。
- multicast 全掃：PASS（5 個 dense MT × 47 shape）。
- sparse multicast：交叉驗證 PASS（mt64x64_spA / mt64x64_spB）；全掃 PASS（4 個 sparse config ×
  47 shape），metadata mask 在 Sparse=1 跟 A、Sparse=2 跟 B，與 reference 一致。
- AID 四方交叉驗證：PASS（mt256x256_f8，2x8 / 4x4 / 3x5，GPU 重跑兩次結果相同）。2x8 / 4x4 只比對
  1024 筆是預期的：buffer 與 gdb 兩種 launch 落在差 1 的 XCC，padded grid 存活的 hardware WG 不同，
  `aid_xval_compare.py` 只允許「該 cluster 在兩次 launch 落在不同 XCC」的 key 單邊出現。
- AID 全掃：PASS（2 MT × 47 shape = 94，其中 24 個 remap）。
- AID remap 後 mask：PASS（94 個），reference 一致；reduced mask record：remap 800、非 remap 1856。
- AID reference model（develop 的 f(n) AID split、三矩形 WGM banding、padded WG 在 remap 後的
  位置退出）已在 CPU 窮舉自檢：73,728 個組合皆為 bijection，存活 WG 恰好覆蓋每個真實 tile 一次。

batch = 3（`RCD_BATCH=3`）：

- multicast 全掃（9 MT × 47）、AID 全掃（94）、AID remap 後 mask（94）：全部 PASS。
- record 數恰為 batch 1 的 3 倍，wg2 = 0/1/2 各佔 1/3；每個 batch slice 的 AID 映射各自是
  permutation。reduced mask 數也恰為 3 倍（2400 / 5568）。remapped WG 數不是剛好 3 倍，因為是否
  移位取決於 WG 實際落在哪個 XCC，加了 z 維度後分配不同。

待補：

- 端到端 GEMM 數值驗證（目前只驗 mask / remap 的 SGPR 值）。
- host 端 cluster shape 選擇的單元測試（`test_runtime_cluster_dim.py`、`RuntimeClusterDim_test.cpp`）
  與不合法 shape 的 rejection 測試。
- mxf8、nvf4、subtile 的 MT config。
- 非 SPX partition（需要 admin 切換）。
- 在 `gpu-guard` 下正式跑一次。

## 需求

- gfx1250，ROCm 在 `/opt/rocm`（`hipcc`、`llvm/bin/clang`、`ld.lld`、`rocgdb`）。
- `gpu-guard`（排他 profiling run）。
- 驗證預設 partition 為 SPX：8 個 XCC、2 個 AID。其他 partition 要設 `RCD_NUM_XCC` /
  `RCD_NUM_AID`（AID 數不是 2 時 kernel 不做 AID split，reference model 也一樣）。查 partition：

  ```
  cat /sys/bus/pci/devices/*/current_compute_partition
  grep -H num_xcc /sys/class/kfd/kfd/topology/nodes/*/properties
  ```

## 步驟

1. 兩份 checkout：branch 與未修改的 develop（對照用，建議固定 commit `c6d63e9ced7`）。

   ```
   git clone git@github.com:ROCm/rocm-libraries.git && cd rocm-libraries
   git checkout users/briannwu/runtime_clusterDim_rebase
   git worktree add ../rcd_develop c6d63e9ced7
   ```

   sparse checkout 至少要有 `projects/hipblaslt shared/origami shared/rocroller
   shared/stinkytofu shared/mxdatagenerator cmake`（兩份都要）。

2. 在 branch 的 tensilelite 建 venv 並 build rocisa（develop 那份不用，腳本用同一個 python）：

   ```
   cd projects/hipblaslt/tensilelite
   python3 -m venv .venv
   .venv/bin/pip install --upgrade pip
   .venv/bin/pip install -r requirements-dev.txt
   (. .venv/bin/activate && invoke rocisa)
   ```

3. 先在 CPU 產生 kernel（約 10–15 分鐘），避免進 gpu-guard 後佔著 GPU 產生 kernel：

   ```
   cd scripts/runtime_clusterdim_verify
   export DEVELOP_TL=<rcd_develop 的絕對路徑>/projects/hipblaslt/tensilelite
   ./run_all.sh --cpu-only
   ./run_aid.sh --cpu-only
   ```

   AID 的 `static.list` 第 5 欄是 remap 旗標：12 個兩維都是 2 的冪的 shape 為 1，其餘 35 個為 0。

4. 挑一張沒人用、你有預約的 GPU（不要用 GPU 0），兩段依序跑在同一張：

   ```
   gpu-guard status; gpu-guard reservation
   ./run_verify.sh N && ./run_aid_verify.sh N
   ```

   報告：`$RCD_WORKDIR/xval/*/report.md`、`work/report.md`、`aid_xval/*/report.md`、
   `aid_work/report.md`、`aid_mask_work/report.md`，最後一行是 `RESULT: PASS` 或 `FAIL`。

5. 要中途停止（例如預約快到期）時，產生已驗證 / 未驗證清單，之後只補跑缺的組合：

   ```
   ../../.venv/bin/python status_md.py ${RCD_WORKDIR:-/tmp/rcd_verify_$USER} status.md
   ./run_all.sh --gpu N --only NAME --shapes 2x8,4x4        # multicast 只補缺的
   ```

## 環境變數

| 變數 | 用途 | 預設 |
|---|---|---|
| `DEVELOP_TL` | 未修改 develop 的 tensilelite 目錄（必要） | — |
| `BRANCH_TL` | runtime ClusterDim 的 tensilelite 目錄 | 這份 checkout |
| `RCD_WORKDIR` | kernel、code object、CSV、報告 | `/tmp/rcd_verify_$USER` |
| `PY` | 有 tensilelite 依賴的 python | `$BRANCH_TL/.venv/bin/python` |
| `RCD_NUM_XCC` / `RCD_NUM_AID` | AID 驗證時 host 傳給 kernel 的 partition | 8 / 2 |
| `RCD_BATCH` | 每次 launch 的 batch 數（grid z），驗證 WorkGroup2 不為 0 的情況；建議另設 `RCD_WORKDIR`，複製既有的 `meta.json`、`*.s` 就不必重新產生 kernel | 1 |

`/tmp` 重開機會清空，要保留結果就把 `RCD_WORKDIR` 設到家目錄。

## 注意事項

- gpu-guard：上一台在 multicast 交叉驗證結束、全掃開始後，`gpu-guard status` 顯示該 GPU 從
  PROFILE（排他）變成 JOB，原因未查明（單獨用 `gpu-guard run --profile` 包長時間 bash 時
  PROFILE 會一直維持）。全掃期間請用 `gpu-guard status --long N` 確認仍是 PROFILE；
  變成 JOB 代表沒有獨佔，應先停下來。
- 若 launch 卡住、process 停在 D state（`cat /proc/PID/wchan` 為 `amdgpu_dpm_*`），而且
  `rocminfo` / `amd-smi` 也卡住，是 driver 問題而非驗證本身，需要 admin 重置。
- 與 develop 新 ClusterAIDRemap 相關的腳本行為：
  - `mcast_host`（`RCD_AID=1`）在 internalArgs1 帶 `(numAID << 22) | (numXCC << 16)`，與
    ContractionSolution 給 cluster kernel 的值相同。
  - develop 已不產生 `label_WGM:`；AID dump 點與 rocgdb 斷點在 `label_TDMInitA:` 前
    （有 remap 時 `label_ClusterAIDRemapEnd:` 緊鄰其前）。
