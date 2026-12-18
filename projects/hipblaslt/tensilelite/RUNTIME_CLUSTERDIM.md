# Runtime ClusterDim `[-1, -1]` 開發紀錄

Branch：`users/briannwu/runtime_clusterDim`（從 `develop` 分出）

本文件整理 runtime ClusterDim 的目標、設計、commit、驗證方法與結果、開發過程中的討論與決策，以及已做和待做的項目。

## 目標與範圍

原本 `ClusterDim` 由使用者在 YAML 中指定，是 compile time 常數。目標是新增一個值 `[-1, -1]`，讓 cluster shape 在 runtime 由 kernel 的 MacroTile 和 problem size 決定再 launch。

範圍：

- runtime 挑出的 shape 一定會開 cluster（x·y ≥ 2），不會挑 `[1, 1]`。
- 不支援 StreamK、persistent loop、GL2Prefetch。
- C++ 端和 Python 端對 runtime cluster 的定義都是 `[-1, -1]`。

不支援 runtime ClusterDim 的情況：

| 情況 | 在哪裡擋 |
|---|---|
| Persistent kernel（`TileProcessingStrategy != None`，包含 persistent DataParallel 與 StreamK） | Python reject；host 載入 solution 時 throw |
| `PrefetchGL2 > 0`、`FusedA2A != Disabled`、ISA 沒有 `WorkGroupIdFromTTM` | Python reject |
| Handwritten custom kernel | Python reject；host 載入時 throw |
| Prediction（Origami）library | Python 不產生；C++ 載入時回報錯誤；`makeOrigamiConfig()` throw |
| Grouped GEMM | host throw |
| 沒有任何候選 shape 能讓 y 或 z 方向的 cluster 數 ≤ 65535 | predicate 不成立，跳過該 solution |

## 設計

### Host 端挑 shape

`solve()` 一開始呼叫 `resolveClusterDim` 決定這次 launch 的 shape，之後的 launch grid、padding、predicate 都使用這個值。predicate 的 ClusterDim 檢查只針對固定 shape 的 kernel，runtime shape 本來就是挑可以跑的。

候選 shape：\(1 \le x, y \le 15\)，\(2 \le x \cdot y \le 16\)，共 47 種。1x16、16x1 不在其中，因為 kernel 從 TTMP6 的 4 bit 欄位讀「extent − 1」，最大只能表示 15。

挑選順序：

1. padding 的 WG 最少
2. WG 數（x·y）最多
3. x + y 最小
4. x 最大

例如 5×3 個 tile 會挑 5x3（不補 WG），6×4 個 tile 挑 3x4。

測試或除錯時可以用環境變數強制指定 shape，接受的 shape 和上面相同：

```bash
TENSILE_RUNTIME_CLUSTER_DIM="4,2" ./build_tmp/Tensile.sh ...
```

codegen 仍以 `[-1, -1]` 產生 kernel，只有 host 端 launch 時改用指定的 shape。

### Kernel 端從 TTMP6 讀 launch 的 shape

TTMP6 的欄位：`wg_x [3:0]`、`wg_y [7:4]`、`nwg_x − 1 [15:12]`、`nwg_y − 1 [19:16]`。

- **Multicast mask（B1–B3）**：prologue 保留 `nwg_x`、`nwg_y`。maskA 用倍增算法、maskB 用 `bfm(validX)`，在 runtime 算出；邊界 cluster 的 mask reduction 改用 SGPR。固定 shape 的 kernel 也走同一套指令，所以固定 shape 和 `[-1, -1]` 產生的指令相同。過程中修掉了 cluster 寬度不是 2 的冪時 maskA 算錯的問題。
- **ClusterAIDRemap（B4）**：runtime 時從 TTMP6 讀 Cs、Ck，用 `s_ff1` 算 log2；shift 和 peer index mask 改用 SGPR。只有在 launch 的 shape 兩個維度都是 2 的冪時才做 remap，這和 static 路徑在 compile time 的檢查相同；否則 WG 保持硬體座標。static 路徑產生的指令沒有改變。

## Commit

| Commit | 內容 |
|---|---|
| `973d0fd1c19` | 新增 runtime ClusterDim `[-1, -1]` 參數與驗證（Part A） |
| `65625c8162f` | Host 在 launch 時挑 ClusterDim（Part E），以及不支援情況的 reject |
| `7787a6758b7` | Multicast mask 依實際 launch 的 cluster shape 計算（B1–B3） |
| `5d66cd92572` | 放寬成任何總數不超過 16 個 WG 的 shape（1x16、16x1 除外） |
| `28176d10856` | runtime ClusterDim 也做 ClusterAIDRemap（B4） |

`65625c8162f` 的 commit message 仍寫 x、y ∈ {1, 2, 4, 8}，已被 `5d66cd92572` 取代。

## 驗證

### 方法

兩項 kernel 端的修改都在 gfx1250 上，以完全沒改過的 develop 為基準比對：

- develop 用每種 shape 編出來的 static ClusterDim `[X, Y]` kernel；本 branch 用同一個 `[-1, -1]` kernel，launch 時指定同樣的硬體 cluster X×Y，跑同一組 problem。
- 每個 WG 的每個 wave 各記錄一筆。key 是硬體 TTMP 算出的原始 WG 座標和 wave，value 是要驗證的 SGPR（multicast mask，或 remap 後的 WorkGroup0/1）。記錄以 atomic 寫入，順序不固定，所以用 key 配對比對，不按順序比。
- 讀 SGPR 有兩種方式：
  - **debug buffer**：在 kernel 中插指令，把 SGPR 寫進 buffer。
  - **rocgdb**：kernel 不改（插 label 前後 `.text` 逐 byte 相同），在同一個位置下斷點讀 SGPR。
- 先用一個 MT、三種 shape 做四方交叉驗證（develop / runtime × debug buffer / rocgdb），全部一致才跑全量。
- GPU 規則：不用 GPU 0，挑沒人在用的 GPU，全部在同一顆上跑，用 `gpu-guard run --profile` 獨占。

AID remap 的結果和 WG 跑在哪個 XCC 有關，所以比對時只比 XCC 相同的記錄（實測每次 launch 的 XCC 分配都相同，等於全部都比到）。除了跟 develop 比，還檢查：

- 跟逐條照指令寫的參考模型一致
- 每個 problem 的結果是 grid 的一個排列
- 同一個 WG 的所有 wave 結果一致
- 記錄數正確（沒有漏跑或多跑的 WG）
- 非 2 的冪的 shape 保持原座標

### 結果

| 項目 | 範圍 | 結果 |
|---|---|---|
| Multicast mask 四方交叉驗證 | mt16x256_mxf4 × 2x8、3x5、7x2 | PASS |
| Multicast mask 全量 | 5 個 MT（mt16x256_mxf4、mt64x256_bbs、mt128x128_f8、mt256x128_f8、mt256x256_f8）× 47 種 shape × 60 個 problem，AID 關閉 | 235 組 PASS |
| AID remap 四方交叉驗證 | mt256x256_f8 × 2x8、4x4、3x5，每種 shape 9 個 problem（含不同 WGM 與各種跳過 remap 的情況） | PASS |
| AID remap 全量 | mt256x256_f8、mt16x256_mxf4（`ClusterAIDMapping=-2`）× 47 種 shape × 60 個 problem | 94 組 PASS；每個 MT 有 12 種 2 的冪的 shape 實際做了 remap，其餘正確跳過 |

驗證腳本在 `scripts/runtime_clusterdim_verify/`：

| 腳本 | 用途 |
|---|---|
| `run_verify.sh GPU` | multicast mask：在一個 gpu-guard 獨占的 run 裡先跑 `run_xval.sh`（四方交叉驗證），通過才跑 `run_all.sh`（全量） |
| `run_aid_verify.sh GPU` | AID remap：先 `run_aid.sh --cpu-only` 產生 kernel，再在 gpu-guard 裡跑 `run_aid_xval.sh`，通過才跑 `run_aid.sh` |
| `configs.txt`、`aid_configs.txt` | 要驗證的 MT 與 yaml |

各腳本都支援 `--cpu-only`（只產生 kernel 和 code object，不上 GPU）。環境變數：

- `DEVELOP_TL`：未修改的 develop worktree 的 tensilelite 目錄（必填，用來產生 static ClusterDim 的參考 kernel）
- `RCD_WORKDIR`：輸出目錄，預設 `/tmp/rcd_verify_$USER`，全量驗證需要數 GB
- `BRANCH_TL`、`PY`：預設為本 checkout 的 tensilelite 與其 `.venv`

```bash
cd projects/hipblaslt/tensilelite/scripts/runtime_clusterdim_verify
DEVELOP_TL=/path/to/develop/projects/hipblaslt/tensilelite ./run_verify.sh 2
DEVELOP_TL=/path/to/develop/projects/hipblaslt/tensilelite ./run_aid_verify.sh 2
```

需要 gfx1250、`gpu-guard`、`/opt/rocm` 的 hipcc、clang、ld.lld 與 rocgdb。GPU 0 被排除。

這套驗證的限制：證明的是 runtime 版本和 develop 的行為完全一樣；若 develop 原本就有 bug，比對不會抓到。也還沒有跑完整 GEMM 的數值檢查和效能量測（見 F4）。

### 單元測試

- Python：`tensilelite/Tests/unit/test_runtime_cluster_dim.py` 等，涵蓋參數驗證、reject、mask codegen 和 AID remap 是否產生。
- C++：`RuntimeClusterDim_test.cpp`、`LaunchDimGuard_test.cpp` 等。msgpack build 218 個測試通過。YAML build 中 `PersistentExecutionPolicySerializationTest.*` 和 12 個 `PredictionLibraryTest.*` 在 develop 上就會失敗，與本 branch 無關。
- 執行 C++ 測試時，`LD_LIBRARY_PATH` 要指向本次 build 的 `tensilelite` 目錄，否則會載入其他 build 的 host library。

## 開發過程紀錄

依時間順序：

1. **盤點改動與估時**：列出 codegen 上需要改的地方，分成 A（參數與驗證）、B1–B3（multicast mask）、B4（ClusterAIDRemap）、C & D（gating 與序列化檢查）、E（host runtime）、F（測試與 E2E 驗證），估計約 2 週。範圍確定為：一定開 cluster，不支援 StreamK、persistent loop、GL2Prefetch。
2. **建立 worktree**：從 develop 另開 worktree 開發，不影響進行中的 mxf4_opt。
3. **Part A**：`[-1, -1]` 成為合法值，修正 `clusterEnabled()` 把 `(-1)·(-1) = 1` 誤判成沒開 cluster 的問題，並 reject 不支援的組合。
4. **Part E**：討論後決定 `resolveClusterDim` 放在 runtime 一開始，之後需要 ClusterDim 的地方都拿推導後的值；predicate 只檢查固定 shape 的 kernel。Origami 和 handwritten custom kernel 先不支援。
5. **B1–B3（multicast mask）**：搬到 kernel 內計算。使用者要求以「develop 完全沒改」和「本 branch」在同一個 ClusterDim 下比較，而不是只比較固定 shape 和 `[-1, -1]` 的指令是否相同。期間追查了 odd wave 的 maskB `0x3` 在新版中的位置，以及 4x4、1x5、2x5 等 shape 下的行為。
6. **整理 commit 並 push**：Part E 與 reject 合成一筆，multicast mask 單獨一筆；刪除不再需要的 `test_PrefetchAcrossPersistent.py` 修改；push 到 `origin/users/briannwu/runtime_clusterDim`（先前誤推到 `origin/briannwu/runtime_clusterDim`，已刪除）。
7. **Multicast mask 的 GPU 驗證**：使用者要求在 GPU 上讀 SGPR，不能用 unit test 或 CPU 驗證取代。討論過 umr、rocprofv3 等方式，最後採用 debug buffer 和 rocgdb 兩種方式做四方交叉驗證，再跑 5 個 MT × 全部 shape。全部 PASS。
8. **參考其他 branch 的討論**：曾比較 `users/mchirila/CD_prefetch`，之後使用者決定只以本 branch 的實作為主，不參考該 branch。
9. **放寬 shape 條件**：從 x、y ∈ {1, 2, 4, 8} 放寬為所有 x·y ≤ 16 的 shape（1x16、16x1 除外），也移除「開 AID 時 padding 平手優先挑 2 的冪」的規則。確認 multicast mask 的 kernel 不受影響（重新產生的 kernel 與已驗證的相同），因此不需重做驗證，單獨一筆 commit。
10. **B4（ClusterAIDRemap）**：改成 runtime 讀 shape，用 multicast 同樣的方式驗證（先四方交叉驗證，再全量）。全部 PASS 後 commit 並 push。

## 已做

- [x] A. 參數與驗證
- [x] B1–B3. Multicast mask 在 kernel 內依 launch 的 shape 計算，並在 GPU 上驗證
- [x] B4. ClusterAIDRemap 支援 runtime shape，並在 GPU 上驗證
- [x] C & D. Gating 與序列化檢查（YAML、msgpack 可原樣讀寫 `-1`）
- [x] E. Host 端挑 shape、launch，以及 `TENSILE_RUNTIME_CLUSTER_DIM`
- [x] F1–F3. Python 與 C++ 單元測試
- [x] 不支援情況的 reject（Python 與 host）
- [x] Shape 放寬為 x·y ≤ 16（1x16、16x1 除外）

## 待做

- [ ] **F4. gfx1250 端到端驗證**：用 `[-1, -1]` 讓 host 挑 shape，跑完整 GEMM 檢查數值，並和固定 shape 的效能比較。可以用 `TENSILE_RUNTIME_CLUSTER_DIM` 逐一指定 shape 比對。multicast mask 寫錯通常會表現成 hang 或 timeout，而不是結果錯誤。
- [ ] **Client 端 `row_uniformity_gtest.cpp`**：已修改，但 client 還沒 build 驗證。
- [ ] **SGPR 預算**：已驗證的 kernel 沒有超出，但最吃緊的 kernel 還沒逐一檢查。runtime AID 會多用幾個 SGPR（例如 mt256x256_f8 的 `next_free_sgpr` 從 69 增加到 76）。
- [ ] （選擇性）修改 `65625c8162f` 的 commit message，需要 force push。

## 之後另外評估

- Shape 挑選的 heuristic：目前只以 padding 最少為主。要考慮 multicast 頻寬和 occupancy，需要 benchmark sweep，估計約 1 週。
- 目前不支援的路徑：persistent / StreamK、GL2Prefetch、FusedA2A、Grouped GEMM、Origami、handwritten custom kernel。
