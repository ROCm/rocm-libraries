# 與 `users/mchirila/CD_prefetch` 的實作差異與整合方案

比較對象：

- 本 branch：`users/briannwu/runtime_clusterDim`（見 `RUNTIME_CLUSTERDIM.md`），merge-base `3bd4845e648`
- [`users/mchirila/CD_prefetch`](https://github.com/ROCm/rocm-libraries/compare/develop...users/mchirila/CD_prefetch)：讀取時的 HEAD 為 `966ed7edf61`（2026-12-18），merge-base `4d121542473`

本文件只描述差異與建議的整合方式，整合前需要和 Mihnea 對齊下面列出的決策。

## 結論

- 兩邊都完成了 runtime ClusterDim 的主要架構，規模相近，但支援的 kernel 類型正好互補：他只支援 **persistent StaticGrid**（DataParallel、StreamK），我們只支援 **non-persistent**。
- 他的 `966ed7edf61` 把寫法改成和我們一樣的 `ClusterDim: [-1, -1]`，但內部表示不同：他在 derivation 時改寫成代表 shape `[1, 8]` 加上 `ClusterDimRuntime=2`；我們一路保持 `[-1, -1]` 到 C++。
- 他有、我們沒有：runtime GL2 prefetch、persistent tile mapping、per-problem 指定 shape 的 API。
- 我們有、他沒有：non-persistent（含邊界 cluster 的 mask reduction 和 combined mask path）、非 2 的冪的 shape、host 自動挑 shape、runtime ClusterAIDRemap，以及 GPU 上逐 WG、逐 wave 和 develop 比對的驗證。
- `git merge-tree` 試合併：兩個 branch 有 9 個檔案衝突。本 branch 和最新 develop 也已經有 4 個檔案衝突（develop 多了 354 個 commit），所以整合前要先 rebase。

## 他的 branch 內容

| Commit | 內容 |
|---|---|
| `4c14eccd8cb`、`1af9e7d2aed`、`4b8d01fe540`、`a23904584c3` | GL2 prefetch 的前置工作：調整 prefetch 順序；用 EXEC 遮掉多餘 prefetch slot 的實驗（環境變數開關）；stinkytofu prefetch bridge 修正。EXEC pad mask 有在 GPU 上驗證（280/280） |
| `5fd6b07664f` | `ClusterDimRuntime`、`PrefetchGL2PadGuard` 參數 |
| `b0def1eabaa` | kernel 從 ttmp6 讀 launch 的 shape |
| `e79d7dbcdb8` | runtime 建 TDM multicast mask |
| `6fb8a98ddc8` | runtime ClusterDim 的 GL2 prefetch slot 規劃與定址 |
| `ee32ca85ad5` | host 以 per-problem 的 cluster shape launch |
| `c266eaac013` | 測試：shape 集合、驗證規則、GL2 slot 預算 |
| `bdf1cdd3727` | library YAML 序列化 `clusterDimRuntime` |
| `966ed7edf61` | 以 `ClusterDim=[-1, -1]` 開啟 runtime ClusterDim（derivation 選 mode 2，開 PrefetchGL2 時強制 `PrefetchGL2PadGuard=1`） |

## 設計對照

| 項目 | `CD_prefetch` | 本 branch |
|---|---|---|
| 寫法 | `ClusterDim: [-1, -1]` | `ClusterDim: [-1, -1]` |
| 內部表示（Python state） | derivation 後 `ClusterDim` = 代表 shape（mode 2 為 `[1, 8]`），`ClusterDimRuntime` = 2；kernel 名稱帶 `CDR<n>` | `ClusterDim` 保持 `[-1, -1]`，用 `isRuntimeClusterDim()` 判斷 |
| 內部表示（C++） | `SizeMapping::clusterDim` = 代表 shape，另有 `clusterDimRuntime`（int mode），msgpack／YAML 多一個欄位 | `SizeMapping::clusterDim` 改為有號數，`(-1, -1)` 由 `hasRuntimeClusterDim()` 判斷；固定 shape 用 `fixedClusterDim()` 取 |
| 支援的 shape | 固定集合，全為 2 的冪：mode 1 = 1x2/1x4/1x8/2x1/4x1/8x1；mode 2 = mode 1 加 2x2/2x4/4x2/4x4（共 10 種）；mode 3 = 1x2/2x1。Python 與 C++ 各寫一份需同步 | \(1 \le x, y \le 15\)、\(2 \le x \cdot y \le 16\)，共 47 種，包含 3x5 等非 2 的冪 |
| kernel 類型 | 只有 persistent StaticGrid（非 persistent 會被 reject） | 只有 non-persistent（persistent 會被 reject） |
| host 怎麼決定 shape | `clusterDimFor(problem)` → `ClusterDimRuntime::resolve()`：per-problem 指定（`setClusterDimRequest`）> `TENSILE_CLUSTER_DIM="CsxCk"` > 代表 shape；不在集合內就 throw。沒有自動挑選 | `solve()` 一開始由 `selectRuntimeClusterDim` 依 padding 最少等規則自動挑；`TENSILE_RUNTIME_CLUSTER_DIM="x,y"` 可強制指定 |
| multicast mask | 只有 split path（persistent 一律走 split，遇到 combined 會 assert）。maskB = `bfm(Cs)`；maskA 用 `s_ff1(Ck)` 取 log2，再做 log2(Ck) 次 doubling（每步 `s_cmp` + `s_cselect`）。沒有邊界 reduction | combined 和 split 共用同一份計算。maskB = `bfm(validX)`；maskA 固定做 doubling 後與 `bfm(validY·nwg_x)` 做 AND。x、y 兩方向都扣掉 padding 的 WG，不假設 2 的冪 |
| GL2 prefetch | 有 runtime 版本：slot 數依集合中最壞的 shape 配置，多餘的 slot 用 EXEC 遮掉（`PrefetchGL2PadGuard=1`）。不支援 MX scale、TLUA/TLUB、Sparse、swizzled TDM | reject `PrefetchGL2 > 0` |
| persistent／StreamK tile mapping | 改用 runtime shape 的 operand（新增 `ClusterShape.py`，修改 `ClusterTileMapping.py`、`StreamK.py`、`WorkAssignment.py`） | 不需要（不支援 persistent） |
| ClusterAIDMapping | reject | 支援：runtime 讀 shape，2 的冪時 remap，否則保持硬體座標 |
| Sparse | reject | mask codegen 有處理 sparse metadata mask（單元測試涵蓋）；GPU 驗證的 MT 沒有 sparse |
| 其他 reject | FusedA2A；開 PrefetchGL2 時的 TLU、MX、Sparse | FusedA2A、PrefetchGL2、handwritten custom kernel、Origami／prediction library、Grouped GEMM、ISA 沒有 `WorkGroupIdFromTTM` |
| 驗證 | Python 與 C++ 單元測試（CPU）。從 commit 內容看，runtime ClusterDim 本身沒有 GPU 驗證；`bdf1cdd3727` 之前 library YAML 沒帶這個參數，host 不會走 runtime 路徑 | 單元測試，加上 GPU 上與 develop 逐 WG、逐 wave 比對：multicast mask 5 個 MT × 47 種 shape、AID remap 2 個 MT × 47 種 shape，皆經過 debug buffer 與 rocgdb 四方交叉驗證 |

## 重疊與衝突

`git merge-tree --write-tree HEAD origin/users/mchirila/CD_prefetch` 的衝突檔案：

| 檔案 | 衝突來源 |
|---|---|
| `include/Tensile/ContractionSolution.hpp` | 兩邊都改了 `SizeMapping` 的 cluster 表示和 host 的 shape API |
| `include/Tensile/ContractionTaskPredicates.hpp` | 兩邊都改了 ClusterDim predicate |
| `src/ContractionSolution.cpp` | 他的 `clusterDimFor()` 和我們的 `resolveClusterDim`／`selectRuntimeClusterDim` 改了同一批 launch grid 程式碼；develop 也有大幅修改 |
| `tensilelite/Common/GlobalParameters.py` | 兩邊都改了 `ClusterDim` 的說明，他另外加了 `ClusterDimRuntime`、`PrefetchGL2PadGuard` |
| `tensilelite/Common/Utilities.py` | 兩邊都定義了 `isRuntimeClusterDim()` 並修改 `clusterEnabled()` |
| `tensilelite/Components/ClusterLoad.py` | 兩邊各自寫了 runtime mask |
| `tensilelite/Components/WorkGroupMappingAlgos.py` | 他沒有修改；衝突來自 develop 在兩個 merge-base 之間的修改（約 370 行）和我們的 runtime ClusterAIDRemap |
| `tensilelite/SolutionStructs/Solution.py` | 兩邊各自的參數驗證與 reject；develop 也有大幅修改 |
| `tests/LaunchDimGuard_test.cpp` | 兩邊都改了測試；develop 也有修改 |

本 branch 對最新 `origin/develop` 的衝突：`ContractionSolution.cpp`、`WorkGroupMappingAlgos.py`、`Solution.py`、`LaunchDimGuard_test.cpp`。

兩邊重複做的部分：參數與驗證框架、`clusterEnabled()` 對 `[-1, -1]` 的修正、從 ttmp6 讀 shape、doubling 版 maskA、host 的 shape 決定與 grid 計算、環境變數覆寫、序列化。整合時這些只保留一份。

## 需要對齊的決策

1. **內部表示**：
   - 選項 A：沿用他的 `ClusterDimRuntime` mode（代表 shape + mode），新增一個 mode 表示「47 種任意 shape」給 non-persistent 用。我們的 codegen 和 host 改用 `clusterRuntime(kernel)`／mode 判斷，而不是 `[-1, -1]`。
   - 選項 B：沿用我們的 `[-1, -1]` 一路到 C++，另外用一個欄位（或由 persistent 與否、PrefetchGL2 與否推導）表示「這個 kernel 支援的 shape 集合」。
   - 不論哪個，GL2 prefetch 的 slot 預算都需要一個有限的 shape 集合，所以「支援的 shape 集合」這個概念要保留。傾向選項 A：他的 mode 已經進到序列化和 kernel 名稱，改動較少；但需要決定代表 shape 對 non-persistent kernel 的意義（例如只當作預設 launch shape）。
2. **環境變數**：`TENSILE_CLUSTER_DIM="4x2"`（他）與 `TENSILE_RUNTIME_CLUSTER_DIM="4,2"`（我們）擇一。
3. **沒有指定 shape 時**：他用代表 shape，我們自動挑。建議改為在該 kernel 的 shape 集合內自動挑（padding 最少等規則），per-problem 指定和環境變數仍然優先。
4. **non-persistent 開 PrefetchGL2**：維持 reject，或限制為 2 的冪的 shape 集合並套用他的 GL2 runtime 程式碼（需要 GPU 驗證；MX 仍不支援）。

## 建議的整合步驟

1. **把本 branch rebase 到最新 develop**，解掉 4 個衝突檔案。`WorkGroupMappingAlgos.py` 衝突在 ClusterAIDRemap 附近，rebase 後要重跑 AID 的 GPU 驗證。
2. **參數與驗證（Python）**：依決策 1 統一表示。驗證規則改成依 kernel 類型分流：
   - non-persistent：沿用本 branch 的規則（reject PrefetchGL2、custom kernel、Origami、Grouped GEMM 等），shape 集合為 47 種。
   - persistent StaticGrid：沿用他的規則與 shape 集合；可以拿掉他對 ClusterAIDMapping 的 reject，因為 ClusterAIDRemap 對 persistent kernel 本來就不產生 remap 程式碼。
3. **multicast mask（`ClusterLoad.py`）**：保留本 branch 的 `computeMasks`（combined 和 split 共用、不依賴 log2 的 doubling 加 AND），取代他的 `buildRuntimeMasks`。persistent 時把 validY 設為 Ck、validX 設為 Cs，就等於不做 reduction，結果和他的版本相同。保留他對 `persistentDropsSelfOnlyMaskA` 的修改（runtime 時 maskA 一律保持 live）。
4. **persistent tile mapping**：直接採用他的 `ClusterShape.py`、`ClusterTileMapping.py`、`StreamK.py`、`WorkAssignment.py` 修改。
5. **GL2 prefetch**：直接採用他的 `GL2Prefetch.py`，只對 2 的冪的 shape 集合開放；依決策 4 決定 non-persistent 是否開放。
6. **ClusterAIDRemap**：保留本 branch 的 runtime 版本。
7. **Host（C++）**：合併成一個 shape 決定函式：per-problem 指定 > 環境變數 > 在該 kernel 的 shape 集合內自動挑。保留他的 `setClusterDimRequest` API 與 `ClusterDimRuntime.hpp` 的集合定義；launch grid、predicate、`LaunchDimGuard` 都改用這個函式的結果。Origami、Grouped GEMM、custom kernel 的 reject 沿用本 branch。
8. **序列化**：依決策 1 只保留一種表示，YAML 與 msgpack 都要能原樣讀寫，舊的 library 檔案行為不變。
9. **測試與驗證**：
   - 合併兩邊的單元測試（`test_runtime_cluster_dim.py`、`test_ClusterDimRuntime.py`、`RuntimeClusterDim_test.cpp`、`ClusterDimRuntime_test.cpp`），去掉重複的部分。
   - 重跑本 branch 的 GPU 驗證（multicast mask 全量、AID remap 全量），確認 non-persistent 的結果仍和 develop 一致。
   - persistent kernel 目前沒有 GPU 驗證。可以沿用同一套方法，但 `instrument.py` 插入 dump 的位置和 persistent 的 tile loop 要另外處理，並且每個 tile 都要記錄一次。
   - 他的 GL2 runtime 版本需要在 GPU 上做數值與效能驗證。
