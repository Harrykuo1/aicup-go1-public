# AI CUP 2026 圍棋棋力與風格預測競賽—競賽一：從圍棋棋譜集辨識玩家（TEAM_11092）

本 repo 是我們最後一次上傳檔的完整程式，包含：

- 資料前處理；
- 用 KataGo Human SL 讀棋；
- 各成員的訓練與推論；
- 最後組合出上傳檔。

方法的說明見我們的報告。最後一次上傳檔有 1,600 列（舊題 800 列＋新題 800 列），Private leaderboard 0.9244259（排行榜第 3 名；最終名次以主辦方公布為準）。

## 1. 整體流程

```
官方訓練集 ─ S1 訓練資料 ─ S2 訓練權重 ───────────────────────────┐
舊題（第一批） ─ S3 九個成員＋整池指派 ──────────── 舊題 800 列 ─┐ │
新題（11-08） ─ S4 題號轉換、前處理、KataGo Human SL 讀棋 ◄──────┼─┘
                 ├ S5 各成員的分數矩陣
                 ├ S6 偽標籤比對頭
                 ├ S7 五個小成員
                 ├ S8 候選輪廓（官方候選的留一盤計算）
                 └ S9 組合 ────────────────────── 新題 800 列 ─┴─ 合併 → 上傳檔
```

S9 的組合依序做：

1. 各成員分數逐題換成 z 分數、依份量相加；
2. 讀法修正；
3. s-norm；
4. 依題目盤數分接，並在前 10 名內二次排序；
5. 照題型排除；
6. 每題取前 5 名。

## 2. 環境

```bash
uv sync --locked
```

- **系統與套件**：Linux、Python 3.12（`.python-version`）。套件版本由 `uv.lock` 固定：PyTorch 2.14.0（CUDA 13.0）、NumPy 2.5.3、SciPy 1.18.1、scikit-learn 1.9.1。
- **GPU**：GPU 步驟需要 NVIDIA 驅動 580 以上。
- **系統工具**：`git`、`python3`、GNU `time`（`/usr/bin/time`，S4 的批次用它記錄資源用量）、`sha256sum`、`unzip`；GPU 步驟另需 `nvidia-smi`。
- **硬碟**：`uv sync` 約安裝 5.4 GB；只跑 CPU 的步驟也要裝。S4 的批次會在 `.worktrees/` 另開一個工作目錄，並在那裡再安裝一份相同的環境。
- **不要加 `--no-dev`**：KataGo 的程式會 import `packaging`，它隨 dev 群組的套件一起安裝。
- **記憶體**：S3 約 26 GB，S4 約 8 GB，S9 約 1 GB。

## 3. 資料與外部檔

### 3.1 官方資料

官方資料不附在本 repo。請照下面的位置放好：

```
data/raw/v1.0/training/         官方訓練集 v1.0：train_1D.csv … train_6D.csv、train_A.csv … train_D.csv（10 檔）
data/raw/test/20261030/player/  舊題：player_identification_{test,candidates}_{public,private}.csv
data/raw/test/20261108/player/  新題：上面 4 檔、player_identification_{test2,candidates2}_{public,private}.csv、
                                sample_submission_player_v2.csv、README_player_identification_v2.md
data/raw/test/20261108/SHA256SUMS
```

S4 的批次一開始會在 `data/raw/test/20261108/` 執行 `sha256sum -c SHA256SUMS`。請把這個檔照下面的內容建好，並把官方的 zip 檔放在同一層：

```
11054312b9f24a175dbe2e6eebc86b56ba1442299e74bec38a3c14c15e593a58  aicup2026_player_identification_v2_tests_20261108_fix_readme.zip
c0bdf850a03a0536102582e801119e64978adb36129fbdcbaf307148c531c97b  player/README_player_identification_v2.md
8e80f94689284722bd21a3f3306c476ee78aead60a4061e74a0f8aaaede36812  player/player_identification_candidates2_private.csv
ac3d7d20d1a19ee7e670638b556f5c3cc021904ca4e1644bc0d0bcec4ff6616d  player/player_identification_candidates2_public.csv
db2cfe33be9c1e36355fac5664b758909ef80bce1be257e55bae056fba40d963  player/player_identification_candidates_private.csv
e662242cb0f0b2be2009c129abd291c9c852af7fae25d8f1e1c00208785ee24d  player/player_identification_candidates_public.csv
52e01bcc508e3e350f47b6430a7c841531976ac4a9d294fc2328b4570ca8a527  player/player_identification_test2_private.csv
33485b58da29a43d53526f9f83d92ebdc4610948cb0f5249e07bba5cbdd53d6a  player/player_identification_test2_public.csv
eedd2630731070633dfa264897ac739aec03879f90ac57149bba033d9bd53dee  player/player_identification_test_private.csv
fbf6f14de57bc37bbec6e3d732143a2561887d37b1f36271223ad1a14810ac74  player/player_identification_test_public.csv
70bf0e3cd31ce8aa0ad438c576f77b3f8c0ca3a49a8089bd026108ad3ba26c9c  player/sample_submission_player_v2.csv
```

舊題資料夾的 4 檔，和新題資料夾裡的同名 4 檔逐位元相同。訓練集 10 檔的 SHA-256：

```
879536c2b7f8fdeacf7d2ddd0b2ffab0f36b40862b7dcec48a4250cf8dea618b  training/train_1D.csv
167eae9e4872c96be2bcbdddcee0ef37eff249dfe00bf8dce20c4ceb468628bc  training/train_2D.csv
8954844760b0cd072aeb68ef1390e0c8a19055d900d31b554ab62fe3b25f455b  training/train_3D.csv
96fccefca0d037aac2ba56f63d547ebbe4c321b0e60941457c508d1e25ff1867  training/train_4D.csv
8b2bce946f10cd93f4be77469ac84b44f02f799467b717969e0ee350a10b7c85  training/train_5D.csv
171a3083f1d49bf138cad71ae8b1122bdfb37ad6568f5d4c42321754e3969ee3  training/train_6D.csv
0915826dfeadb32fa6fc5f5a08b1ef90a5ed0e3cc7868452e8158c887e3ccbca  training/train_A.csv
05ea3b278d4ca6043b9153c83fc62920f68bfd1aa2b424f05f28dfa4f9651c06  training/train_B.csv
d66c5ade7775dd1596f1d7c1a6e0aa49d32557f5073188ba79e68063f6de69f7  training/train_C.csv
2ac3b7684be1ead82ea3839243eb7510249e55457f536df910d99619ae0a6d22  training/train_D.csv
```

### 3.2 KataGo Human SL（凍結使用、不訓練）

```bash
PYTHONHASHSEED=0 uv run --locked python -c "from aicup_go.katago.humannet import ensure_assets; ensure_assets()"
```

會下載兩個檔到 `data/external/katago/`，並核對 SHA-256（程式在 `src/aicup_go/katago/assets.py`）：

| 檔 | 來源 | SHA-256 |
|---|---|---|
| `b18c384nbt-humanv0.ckpt`（KataGo Human SL 網路） | https://media.katagotraining.org/uploaded/networks/models_extra/b18c384nbt-humanv0.ckpt | `84b23476b56a73a775a0f09bad7d1c5c435690adb343aa851e80bf198c0c8b27` |
| `KataGo-1.18.2.zip`（KataGo v1.18.2 原始碼，只解出 `python/`） | https://github.com/lightvector/KataGo/archive/refs/tags/v1.18.2.zip | `f9f61281019c309bee12525d5c0557ffa5ed02155874c454cd600199409ec4ce` |

程式會把網路檔另存成 `b18c384nbt-humanv0.dicts.ckpt`，之後只讀這一份。做法同 KataGo 的 `migrate_defaultdict_to_dict.py`：只換存放格式，讓 PyTorch 的安全模式能載入；張量不變。

## 4. 共同規則

- **執行位置與 seed**：所有指令都在 repo 根目錄執行，並帶 `PYTHONHASHSEED=0`（多數程式會檢查）。
- **執行緒與裝置**：
  - 執行緒數照指令設定（`OMP_NUM_THREADS` 等），它會影響浮點加總的最後幾位；
  - 只用 CPU 的步驟寫了 `CUDA_VISIBLE_DEVICES=""`，其他步驟用第一張 GPU。
- **git**：
  - 多數訓練與組合程式開始前會檢查 git 狀態，請把 repo commit 之後再跑；
  - 加 `--allow-dirty` 可以略過，但輸出會被標成非正式；
  - S4 的批次 `scripts/run_player_v2.sh` 會在 `.worktrees/` 用目前的 commit 開一個工作目錄。
- **每個程式碼區塊請在新的 shell 執行**：區塊裡的 `export` 會留在 shell，影響後面的步驟。
- **資料夾名稱**：
  - 訓練程式把每個 run 寫到 `runs/<開始時間>_<名字>/`；
  - 後面的步驟讀固定的資料夾名，寫在 `configs/`、`analysis/` 的程式、`scripts/run_player_v2.sh` 與下面的指令；
  - 每練完一個 run，請把資料夾改名，或建符號連結成表格「放在」欄的名字。
  - 檔名、資料夾名與設定裡的 A0259、e0182、v16、pkg13 這類編號，只是開發時的流水號，照抄即可。
  - 設定檔裡成員名的 `e25`、`e94qpl` 開頭，是 S9 設定檔（`v16_qpl_typed.json` 的 `drop prefix`）用來認出這些成員的依據，請不要改名。
- **`runs/server1/`、`runs/server3/`、`runs/server4/`**：只是資料夾名稱。請把對應步驟的輸出放在（或連結到）那裡，各步驟的指令都寫明了路徑。
- **用自己重新訓練的權重，或自己重算的中間檔（包括在別台機器重跑）時**：請設定 `AICUP_GO_NEW_WEIGHTS=1`。
  - 程式有幾處會比對我們當時中間檔的 SHA-256，S9 也會檢查新題改了幾題的第 1 名。設定之後，這些不符時只印出提醒、繼續執行；
  - S8 的候選輪廓也不再和我們當時那份比對（沒有那份檔時，不設定也會略過）。
  - 不設定時，行為和我們當時完全相同。
- **不要改設定檔**：成員的順序由設定檔決定，順序會影響浮點加總的最後幾位。

## 5. 步驟

### S1 訓練資料（GPU）

下表的指令都接在 `PYTHONHASHSEED=0 uv run --locked python` 後面。

| 資料 | 指令 | 放在 |
|---|---|---|
| 比對頭訓練資料：基底（3,000＋200 位玩家，每人 16 盤） | `-m aicup_go.player.kg_head extract --role final --out runs/20261114-095848_khead-moves-final --processes 32` | `runs/20261114-095848_khead-moves-final` |
| 同上：其餘玩家 | `-m aicup_go.player.kg_head extract --role final --players 3000 --val 200 --extra -1 --only-extra --out runs/X_khead-moves-final-extra-all --processes 32` | 任意（只給下一步） |
| 同上：合併 | `-m aicup_go.player.kg_head merge --base runs/20261114-095848_khead-moves-final --extra runs/X_khead-moves-final-extra-all --out runs/20261117-140430_khead-moves-final-all` | `runs/20261117-140430_khead-moves-final-all` |
| 同上：每人多抽 32 盤 | `-m aicup_go.player.kg_head more --base runs/20261117-140430_khead-moves-final-all --more 32 --out runs/20261117-140454_khead-more-final-all --processes 32` | `runs/20261117-140454_khead-more-final-all` |
| 加訓頭用的訓練資料：基底 | `-m aicup_go.player.kg_head extract --out runs/20261114-054322_khead-moves --processes 32` | `runs/20261114-054322_khead-moves` |
| 同上：其餘玩家 | `-m aicup_go.player.kg_head extract --role M_A --extra -1 --only-extra --out runs/Y_khead-moves-ma-extra --processes 32` | 任意 |
| 同上：合併 | `-m aicup_go.player.kg_head merge --base runs/20261114-054322_khead-moves --extra runs/Y_khead-moves-ma-extra --out runs/20261115-031350_khead-moves-ma-k2` | `runs/20261115-031350_khead-moves-ma-k2` |
| 同上：每人多抽 32 盤 | `-m aicup_go.player.kg_head more --base runs/20261115-031350_khead-moves-ma-k2 --more 32 --out runs/20261117-015346_khead-more-ma-k2` | `runs/20261117-015346_khead-more-ma-k2` |
| 官方候選的逐手特徵（1,200 位 × 10 盤） | `-m aicup_go.player.kg_head test-extract --candidates data/raw/test/20261108/player/player_identification_candidates2_public.csv,data/raw/test/20261108/player/player_identification_candidates2_private.csv --out runs/official2-moves --processes 12` | `runs/official2-moves` |
| 兩個小模型的訓練資料（前面加 `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4`） | `analysis/A0286_shared_pref_mlp.py read --out runs/a0286-read-p1000 --players 1000 --val 100 --games 12 --processes 16` | `runs/a0286-read-p1000` |

- 「放在」欄裡有時間的名字，是後面程式讀的名字，照抄即可。
- 玩家的角色（`final`＝訓練集全部玩家；`M_A`＝去掉一個開發用的折）由 `configs/bench/v1.toml` 與程式決定。
- tokseq 的詞表快取在訓練時自動建立（`data/cache/tokseq/`）。

### S2 訓練（GPU）

所有指令前面都加 `PYTHONHASHSEED=0 uv run --locked`。每個 run 練完，把 `runs/<時間>_<名字>` 改名成「放在」欄的名字。

**(a) 舊題用的網路與等級網路**

| 權重 | 指令（接在 `python` 後面） | seed | 放在 |
|---|---|---|---|
| 棋風網路 | `-m aicup_go.player.style --role final --seed 0 --name pa` | 0 | `runs/20260929-150607_player_pa-final-s0` |
| tokseq（舊題與新題都用） | 見 (b) 第一列 | 0 | `runs/20261007-061053_player_e0032c-mean-final-s0` |
| 各等級下法網路 | `-m aicup_go.rank.levelnet2 train --role final --seed 0 --stream 2 --checkpoint-every 2000 --yield-file ""` | 0 | `runs/20261007-061740_rank_rb-net2-final-s0` |
| 等級網路 | `-m aicup_go.rank.levelnet --role final --seed 0 --name rb-net-WL --channels 192 --steps 60000 --stream 2 --checkpoint-every 2000 --max-minutes 0` | 0 | `runs/20261010-062150_rank_rb-net-WL-final-s0` |
| 等級網路加上對手權重與溫度（組合時讀這個） | `-m aicup_go.rank.levelnet2 fit-both --checkpoint runs/20261010-062150_rank_rb-net-WL-final-s0/final_model.pth --w-max 6 --name both-w6` | （決定性） | `runs/20261010-132955_rank_rb-net-WL-both-w6-final-s0` |

**(b) tokseq：25 個 run、34 個存檔**

- 指令：`python -m aicup_go.player.tokseq --role final --seed <seed> --name <名字> --processes <程序數> <旗標>`。
- 每個 run 存 `final_model.pth`（第 20,000 步），以及 `checkpoint_0.25.pth`、`checkpoint_0.5.pth`（第 5,000、10,000 步）。用到哪些存檔，見 `configs/tokseq_lists/`。

| 名字 | seed | 程序數 | 旗標 | 放在 |
|---|---|---|---|---|
| `e0032c-mean` | 0 | 16 | `--reader mean` | `runs/20261007-061053_player_e0032c-mean-final-s0` |
| `e0094-seqabs` | 0 | 24 | `--reader transformer --order keep --fields shapes,events,rhythm,pos,abs --moves 128 --warmup 500 --clip 0 --zero-init 0` | `runs/20261111-223428_player_e0094-seqabs-final-s0` |
| `e0094-t2abs` | 0 | 24 | `--reader mean --fields shapes,events,rhythm,pos,abs` | `runs/20261111-224612_player_e0094-t2abs-final-s0` |
| `e0094-t2lr3e4s` | 0 | 24 | `--reader mean --fields shapes,events,rhythm,pos,abs --lr 3e-4 --layers 2` | `runs/20261111-225311_player_e0094-t2lr3e4s-final-s0` |
| `e0094-t2lr3e4l` | 0 | 24 | `--reader mean --fields shapes,events,rhythm,pos,abs --lr 3e-4 --dim 192` | `runs/20261111-230010_player_e0094-t2lr3e4l-final-s0` |
| `e0094-set` | 0 | 24 | `--reader transformer --order none` | `runs/20261111-230907_player_e0094-set-final-s0` |
| `e0094-rel` | 0 | 24 | `--reader transformer --order rel` | `runs/20261111-232530_player_e0094-rel-final-s0` |
| `e0095-x-mean1` | 0 | 24 | `--reader mean --order keep --moves 128 --warmup 500 --clip 0 --zero-init 0` | `runs/20261113-013458_player_e0095-x-mean1-final-s0` |
| `e0095-x-set1` | 0 | 24 | `--reader transformer --order none --moves 128 --warmup 500 --clip 0 --zero-init 0` | `runs/20261113-014512_player_e0095-x-set1-final-s0` |
| `e0095-x-seq1` | 0 | 24 | `--reader transformer --order keep --moves 128 --warmup 500 --clip 0 --zero-init 0` | `runs/20261113-020847_player_e0095-x-seq1-final-s0` |
| `e0095-x-seqopp` | 0 | 24 | `--reader transformer --order keep --opp 1 --moves 256 --warmup 500 --clip 0 --zero-init 0` | `runs/20261113-023139_player_e0095-x-seqopp-final-s0` |
| `e0095-x-seqshapes` | 0 | 24 | `--reader transformer --order keep --fields shapes,pos --moves 128 --warmup 500 --clip 0 --zero-init 0` | `runs/20261113-025254_player_e0095-x-seqshapes-final-s0` |
| `e0095-x-seqother` | 0 | 24 | `--reader transformer --order keep --fields events,rhythm,pos --moves 128 --warmup 500 --clip 0 --zero-init 0` | `runs/20261113-031134_player_e0095-x-seqother-final-s0` |
| `e0095-x-seq2` | 0 | 24 | `--reader transformer --order keep` | `runs/20261113-032824_player_e0095-x-seq2-final-s0` |
| `e0095-x-point` | 0 | 24 | `--reader transformer --fields abs,pos` | `runs/20261113-040021_player_e0095-x-point-final-s0` |
| `e0095-x-setshapes` | 0 | 24 | `--reader transformer --order none --fields shapes,pos` | `runs/20261113-042029_player_e0095-x-setshapes-final-s0` |
| `e0095-x-relshapes` | 0 | 24 | `--reader transformer --order rel --fields shapes,pos` | `runs/20261113-043619_player_e0095-x-relshapes-final-s0` |
| `e0095-b1-seqabs` | 1 | 24 | `--reader transformer --order keep --fields shapes,events,rhythm,pos,abs --moves 128 --warmup 500 --clip 0 --zero-init 0` | `runs/20261113-050432_player_e0095-b1-seqabs-final-s1` |
| `e0095-b1-t2abs` | 1 | 24 | `--reader mean --fields shapes,events,rhythm,pos,abs` | `runs/20261113-051634_player_e0095-b1-t2abs-final-s1` |
| `e0095-b1-seqabs-exam` | 1 | 24 | `--reader transformer --order keep --fields shapes,events,rhythm,pos,abs --moves 128 --warmup 500 --clip 0 --zero-init 0 --loss exam --refs 10 --games 15 --players 16` | `runs/20261113-052436_player_e0095-b1-seqabs-exam-final-s1` |
| `e0095-b1-t2abs-exam` | 1 | 24 | `--reader mean --fields shapes,events,rhythm,pos,abs --loss exam --refs 10 --games 15 --players 16` | `runs/20261113-054234_player_e0095-b1-t2abs-exam-final-s1` |
| `e0095-seqabs-mix` | 1 | 24 | `--reader transformer --order keep --fields shapes,events,rhythm,pos,abs --moves 128 --warmup 500 --clip 0 --zero-init 0 --mixup 0.4` | `runs/20261113-052939_player_e0095-seqabs-mix-final-s1` |
| `e0095-t2abs-mix` | 1 | 24 | `--reader mean --fields shapes,events,rhythm,pos,abs --mixup 0.4` | `runs/20261113-055303_player_e0095-t2abs-mix-final-s1` |
| `e0095-point-mix` | 1 | 24 | `--reader transformer --fields abs,pos --mixup 0.4` | `runs/20261113-060141_player_e0095-point-mix-final-s1` |
| `e0095-seqother-mix` | 1 | 24 | `--reader transformer --order keep --fields events,rhythm,pos --moves 128 --warmup 500 --clip 0 --zero-init 0 --mixup 0.4` | `runs/20261113-061414_player_e0095-seqother-mix-final-s1` |

**(c) 17 個比對頭**

指令前面加 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`：

```bash
python -m aicup_go.player.kg_head train --moves runs/20261117-140430_khead-moves-final-all --head move \
    --name <臂>-final <臂的參數>
```

- `<臂的參數>` 是 `configs/khead_rounds/g48-long.tsv`（11 個一般頭）或 `g48t.tsv`（6 個時序頭）那一列的參數，但其中的 `--more-moves …` 換成 `--more-moves runs/20261117-140454_khead-more-final-all`。
- seed 寫在參數裡：一般頭是 0、0、0、0、0、1、2、3、4、5、6；時序頭是 21～26。
- 用的存檔與「放在」的資料夾，就是 S4 的 `KHEAD` 列出的 17 個路徑，例如 `runs/20261118-035534_player_g48-k3b-final-move-final-s0/step8000.pth`。

**(d) 官方候選加訓的比對頭（8 個）**

指令前面加 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`：

```bash
python -m aicup_go.player.kg_head train --moves runs/20261115-031350_khead-moves-ma-k2 --head move \
    --name <臂> <configs/khead_rounds/e25.tsv 那一列的參數>
```

- 8 個臂：`e25-k71-p{0,1}f{0,5}`（seed 71）、`e25-t74-p{0,1}f{0,5}`（seed 74）。
- 用 `step10000.pth`；放在 `configs/khead_rounds/official_extra_v1.txt` 列的路徑。
- 輸入：`runs/20261117-015346_khead-more-ma-k2`、`runs/official2-moves`（S1）。

**(e) 偽標籤比對頭（2 個）**：要等 S6 的偽標籤與題目棋特徵做好，見 S6。

**(f) 兩個小模型**

| 權重 | 指令 | 放在 |
|---|---|---|
| 共用偏好模型（雙線性） | `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python analysis/A0286_shared_pref_mlp.py train --data runs/a0286-read-p1000 --out runs/a0286-train-p1000-bilinear --players 1000 --val 100 --steps 4000 --batch 32 --arm bilinear` | `runs/a0286-train-p1000-bilinear/model.pt` |
| 參考局面比對・訓練版 | `CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 python analysis/A0304_position_match_trained.py train --data runs/a0286-read-p1000 --out runs/20261122-045709_e0160-train/train --threads 8` | `runs/20261122-045709_e0160-train/train/model.pt` |

兩個模型的 seed 都是程式預設的 0。

**搬移權重時**：組合程式要求每個存檔旁邊有訓練時寫的 `summary.json`，請連同它一起搬。

### S3 舊題 800 列（GPU）

```bash
export PYTHONHASHSEED=0
T=data/raw/test/20261030/player
uv run --locked python -m aicup_go.submit.canon --out runs/20261104-122542_day1-check/canon/player \
    $T/player_identification_test_public.csv $T/player_identification_candidates_public.csv \
    $T/player_identification_test_private.csv $T/player_identification_candidates_private.csv
PARAMS='{"members": [{"method": "snorm-player", "params": {"members": [{"method": "fusion-player", "params": {"members": [{"method": "pd", "params": {"order": 2, "rel_weight": 0.1, "abs_context": "opp"}}, {"method": "pa", "checkpoint": "runs/20260929-150607_player_pa-final-s0/final_model.pth"}, {"method": "events", "params": {"view": "f1"}}, {"method": "shapes", "params": {"sizes": [3, 5, 7, 9, 11], "combine": "sum", "a": 1.0, "oov": "drop", "edge": false}}, {"method": "rhythm", "params": {"families": ["I", "R", "T", "E"]}}, {"method": "tokseq", "checkpoint": "runs/20261007-061053_player_e0032c-mean-final-s0/final_model.pth", "params": {"processes": 16}}, {"method": "order-pairs", "params": {"sizes": [3, 5, 7], "gaps": [1, 2, 3], "a": 1.0, "edge": false}}, {"method": "persona", "checkpoint": "runs/20261007-061740_rank_rb-net2-final-s0/final_model.pth", "params": {"processes": 16, "max_games": 20, "vector": false}}, {"method": "response-pairs", "params": {"sizes": [3, 5], "a": 1.0}}], "weights": [1, 1, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]}}], "k": 10}}], "mode": "auto"}'
uv run --locked python -m aicup_go.submit.make --task player --version v0.5.1 \
    --out-root runs/20261104-154458_day1-assign/submissions --method assign-player --repeat \
    --test-dir runs/20261104-122542_day1-check/canon/player --params "$PARAMS"
mkdir -p submissions/player/v0.5.1
cp runs/20261104-154458_day1-assign/submissions/player/v0.5.1/player_v0.5.1.csv submissions/player/v0.5.1/
```

- **輸入**：舊題 4 檔；S2 的棋風網路、tokseq（`e0032c-mean`）、各等級下法網路。
- **輸出**：`submissions/player/v0.5.1/player_v0.5.1.csv`（舊題 800 列）。S4、S9 讀這個路徑。
- `--repeat` 會預測兩次並要求結果相同，共約 4 小時。

### S4 新題：題號轉換、前處理、讀 KataGo（GPU）

**(a) 批次**

```bash
KHEAD=$(paste -sd, <<'EOF'
runs/20261118-035534_player_g48-k3b-final-move-final-s0/step8000.pth:0.5454545454545454
runs/20261118-041928_player_g48-k3c-final-move-final-s0/step8000.pth:0.5454545454545454
runs/20261118-033903_player_g48-k2-final-move-final-s0/step5000.pth:0.5454545454545454
runs/20261118-044003_player_g48-k4p-final-move-final-s0/step4000.pth:0.5454545454545454
runs/20261118-051758_player_g48-k4m-final-move-final-s0/step8000.pth:0.5454545454545454
runs/20261118-053836_player_g48-k4s1-final-move-final-s1/step10000.pth:0.5454545454545454
runs/20261118-055851_player_g48-k4s2-final-move-final-s2/step10000.pth:0.5454545454545454
runs/20261118-061928_player_g48-k6s3-final-move-final-s3/step8000.pth:0.5454545454545454
runs/20261118-064033_player_g48-k6p4-final-move-final-s4/step6000.pth:0.5454545454545454
runs/20261118-072028_player_g48-k6d5-final-move-final-s5/step10000.pth:0.5454545454545454
runs/20261118-074908_player_g48-k6pm6-final-move-final-s6/step4000.pth:0.5454545454545454
runs/20261119-074801_player_g48t-t21-final-move-final-s21/step10000.pth:1.0
runs/20261119-082216_player_g48t-t22-final-move-final-s22/step8000.pth:1.0
runs/20261119-085329_player_g48t-t23-final-move-final-s23/step10000.pth:1.0
runs/20261119-092825_player_g48t-n24-final-move-final-s24/step10000.pth:1.0
runs/20261119-100624_player_g48t-n25-final-move-final-s25/step8000.pth:1.0
runs/20261119-104441_player_g48t-n26-final-move-final-s26/step10000.pth:1.0
EOF
)
bash scripts/run_player_v2.sh data/raw/test/20261108/player v0.6.15 auto \
    submissions/player/v0.5.1/player_v0.5.1.csv "[0.3516, 0, 0.1562, 0.625, 0, 1.125, 0, 0, 0.4688]" \
    list:configs/tokseq_lists/v065_final.txt list:configs/tokseq_lists/v066_lr_final.txt:3 \
    runs/20261010-132955_rank_rb-net-WL-both-w6-final-s0/final_model.pth:2.5 none 0.5 0.1:2:dev "$KHEAD"
```

- **它做的事**：
  1. 核對 `SHA256SUMS`；
  2. 把新題題號暫時改成舊題的格式，最後再換回；
  3. 前處理：把官方 SGF 根節點的讓子數 `HD[n]` 拿掉，其餘不動；
  4. 用 KataGo Human SL 讀兩次，兩次的內容摘要要相同；
  5. 算各成員分數並組合，同樣算兩次要相同；
  6. 接上舊題 800 列。
- **輸出**：`runs/<時間>_player-v2/`。請改名成 `runs/20261119-162637_player-v2`，並建連結 `runs/server4/20261119-162637_player-v2` 指向它。

**(b) 第二次讀：加訓頭**

```bash
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CK=(); while IFS= read -r l; do case "$l" in ''|'#'*) continue ;; esac; CK+=(--ckpt "$l"); done \
    < configs/khead_rounds/official_extra_v1.txt
uv run --locked python -m aicup_go.player.kg_head cache --test-dir runs/20261119-162637_player-v2/canon/player \
    --out runs/20261120-093143_kgx-v1/features.npz --processes 16 "${CK[@]}"
```

輸出 `runs/20261120-093143_kgx-v1/features.npz`：17 個比對頭加 8 個加訓頭的盤向量。

**(c) 第三次讀：依可預測度加權的池化**

```bash
export PYTHONHASHSEED=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
KHEAD=$(grep -v '^#' configs/khead_rounds/official_extra_v1.txt | head -17 | cut -d= -f2 | paste -sd,)   # (a) 的 17 個比對頭
CK=(); i=0
for it in ${KHEAD//,/ }; do i=$((i+1)); n=head; [ $i -gt 1 ] && n=head$i; CK+=(--ckpt "$n=${it%:*}"); done
uv run --locked python -m aicup_go.player.kg_head cache --test-dir runs/20261119-162637_player-v2/canon/player \
    --out runs/e0182-sur-test/kg/features.npz --processes 16 "${CK[@]}" --sur all
uv run --locked python analysis/A0340_sur_khead.py test-matrix --cache runs/e0182-sur-test/kg/features.npz \
    --run runs/20261119-162637_player-v2 --out runs/e0182-sur-test/sur --workers 4 \
    --upload-cache runs/20261119-162637_player-v2/kg/features.npz
```

輸出 `runs/e0182-sur-test/sur/` 的 17 個矩陣。

### S5 成員分數矩陣

**(a) 新題那半的基本成員**（GPU）

```bash
PYTHONHASHSEED=0 uv run --locked python analysis/A0259_official_check.py recheck \
    --run runs/20261119-162637_player-v2 --out runs/20261120-094830_a0259/recheck
```

它照 S4 記下的參數重建成員清單、核對權重，再逐池算出各成員的分數，存成 `recheck_scores.npz`。

**(b) 候選走子偏好方向**（GPU）

```bash
PYTHONHASHSEED=0 OMP_NUM_THREADS=4 uv run --locked python analysis/A0276_style_tilt_test.py \
    --run runs/20261119-162637_player-v2 --out runs/e34-tilt-test --processes 8
```

輸出 `runs/e34-tilt-test/tilt_test.npz`。

**(c) 對手下法相似度**（GPU；只用在 Public 池）：只比較官方檔案裡題目盤與候選參考棋「對手那一方」的下法向量；不推測任何人的真實身分，也不用外部資料。

```bash
PYTHONHASHSEED=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 uv run --locked python \
    analysis/A0292_player_opp_identity.py test --out runs/20261121-184124_a0292-test-e46 --processes 8 \
    --cache-dir runs/a0292-test-cache --pools pub
```

輸出 `runs/20261121-184124_a0292-test-e46/opp_lse_test.npz`。

**(d) 最像的一盤**（只用 CPU）

```bash
export CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked python analysis/A0325_player_maxsim.py test-matrix \
    --cache runs/20261119-162637_player-v2/kg/features.npz --canon runs/20261119-162637_player-v2/canon/player \
    --out runs/20261122-224442_e0174/test
uv run --locked python analysis/A0341_gated_combo.py gate-matrix \
    --input runs/20261122-224442_e0174/test/maxsim_test.npz --run runs/20261119-162637_player-v2 --out runs/e0186-gate
```

輸出 `runs/e0186-gate/maxsim_test_k12.npz`：只保留 1～2 盤題的列。

加訓頭的分數不必另外算：S7、S9 第一次執行時，會用 S4(b) 的特徵算出每個頭在每池的分數，存成快取。

### S6 偽標籤比對頭

**(a) 偽標籤**（只用 CPU，要單執行緒；要先有 S4(a) 與 S8 R1）

```bash
CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    uv run --locked python analysis/qpl_labels.py 0.5
cp analysis/qpl_labels_f50_f0_extra.json configs/khead_rounds/e94_qpl_f0.json
cp analysis/qpl_labels_f50_f5_extra.json configs/khead_rounds/e94_qpl_f5.json
```

- 用 17 個比對頭的盤向量，算每題和每位候選的相似度。
- 只標多盤題（2、3、5 盤）：第 1 名和第 2 名的差距在該池多盤題的前 50% 時，標成第 1 名。
- 這兩個檔不附在本 repo，由這一步產生；`.gitignore` 已列入，複製進 `configs/` 不會讓 git 狀態變成有改動。

**(b) 新題題目棋的逐手特徵**（GPU）

```bash
PYTHONHASHSEED=0 uv run --locked python -m aicup_go.player.kg_head test-extract \
    --questions data/raw/test/20261108/player/player_identification_test2_public.csv,data/raw/test/20261108/player/player_identification_test2_private.csv \
    --out runs/official2-questions --processes 16
```

**(c) 兩個偽標籤頭**（GPU）

- 和 S2(d) 同一個指令格式，參數取 `configs/khead_rounds/e94.tsv` 的 `e94-qpl-p0f0`、`e94-qpl-p0f5` 兩列（seed 71）。
- 用 `step10000.pth`，放在 `configs/khead_rounds/e94_heads.txt` 列的路徑：
  - `runs/20261123-082025_player_e94-qpl-p0f0-move-M_A-s71`
  - `runs/20261123-085102_player_e94-qpl-p0f5-move-M_A-s71`

**(d) 第四次讀，算成矩陣**（GPU）

```bash
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
CK=(); while IFS= read -r l; do case "$l" in ''|'#'*) continue ;; esac; CK+=(--ckpt "$l"); done \
    < configs/khead_rounds/e94_heads.txt
CK+=(--ckpt e25k71p0f0=runs/20261119-232142_player_e25-k71-p0f0-move-M_A-s71/step10000.pth)
uv run --locked python -m aicup_go.player.kg_head cache --test-dir runs/20261119-162637_player-v2/canon/player \
    --out runs/e0194-test/kg/features.npz --processes 16 "${CK[@]}"
uv run --locked python analysis/A0339_more_e25.py test-matrix --cache runs/e0194-test/kg/features.npz \
    --run runs/20261119-162637_player-v2 --heads configs/khead_rounds/e94_heads.txt --out runs/e0194-test/heads \
    --workers 4 --sentinel e25k71p0f0 --upload-cache runs/20261120-093143_kgx-v1/features.npz --any-heads
```

輸出 `runs/e0194-test/heads/e94qplp0f0.npz`、`e94qplp0f5.npz`。

### S7 五個小成員

**(a) 前 10 名名單用的組合**（只用 CPU）

```bash
CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0 uv run --locked python analysis/A0262_readout_fix_a.py variant -- \
    --run runs/20261119-162637_player-v2 --recheck runs/20261120-094830_a0259/recheck \
    --out runs/20261120-094830_a0259/variants --features runs/20261120-093143_kgx-v1/features.npz \
    --config configs/player_variants/test_v1/v11_oppid.json --compare ""
```

輸出 `runs/20261120-094830_a0259/variants/v11-oppid-fixA/`。它只用來產生下一步的前 10 名名單。

**(b) 五個小成員**（GPU）

```bash
export PYTHONHASHSEED=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
O=runs/20261122-110432_e66-test R=runs/20261119-162637_player-v2
uv run --locked python analysis/A0276_style_tilt_test.py --run $R --out $O/e39opp --processes 8 --pools pub,priv \
    --side opp --lam-pub 1.0 --lam-priv 0.3
uv run --locked python analysis/A0276_style_tilt_test.py --run $R --out $O/e39mid --processes 8 --pools pub,priv \
    --layer rconv10.out --lam-pub 0.3 --lam-priv 1.0
uv run --locked python analysis/A0286_shared_pref_mlp.py test --run $R --out $O/e43 \
    --model bilinear=runs/a0286-train-p1000-bilinear/model.pt --processes 8 --pools pub,priv
uv run --locked python analysis/A0311_player_bundle.py test-top --variant runs/20261120-094830_a0259/variants/v11-oppid-fixA \
    --out $O/top10_test.npz --pools pub,priv
uv run --locked python analysis/A0311_player_bundle.py test-pm --run $R --top $O/top10_test.npz \
    --model runs/20261122-045709_e0160-train/train/model.pt --out $O/e5960 --pools pub,priv --processes 8 --threads 8
```

輸出：`$O/e39opp/tilt_test.npz`、`$O/e39mid/tilt_test.npz`、`$O/e43/bilinear/pref_test.npz`、`$O/e5960/{pm_k32,pm_k4,pmt}.npz`。

### S8 候選輪廓

**最後一步**（只用 CPU）：

```bash
CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0 uv run --locked python analysis/A0341_gated_combo.py profile \
    --out runs/20261123-020410_e0186/profile
```

- 輸出 `runs/20261123-020410_e0186/profile/r7_profile_sur.npz`：每池 600 位候選，用自己的一盤當題目（十折）時，組合在 s-norm 前的分數的平均。
- 它讀的上游都是官方候選的留一盤計算，依序做（指令前面加 `PYTHONHASHSEED=0 uv run --locked`）：

| # | 內容 | 指令 | 輸出 |
|---|---|---|---|
| R1 | 基本成員的留一盤矩陣 | `python analysis/A0259_official_check.py logo --run runs/20261119-162637_player-v2 --out runs/20261120-094830_a0259/logo --workers 8` | `runs/20261120-094830_a0259/logo/`，再連結成 `runs/server4/20261120-094830_a0259/logo/` |
| R2 | 候選走子偏好方向（加 `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4`） | `python analysis/A0271_style_tilt_official.py --out runs/server1/20261121-070639_a0271 --processes 16 --cache-dir runs/cache-tilt-own` | 同左 |
| R3 | 對手下法相似度（同上的執行緒設定） | `python analysis/A0292_player_opp_identity.py official --out runs/server4/20261121-181758_a0292-e46pub --processes 16 --cache-dir runs/a0292-cache --pools pub`；private 換成 `--pools priv --out runs/server1/20261121-181900_a0292-e46priv`；再 `python analysis/A0292_player_opp_identity.py official --merge runs/server4/20261121-181758_a0292-e46pub runs/server1/20261121-181900_a0292-e46priv --out runs/server4/20261121-e46-merged` | `runs/server4/20261121-e46-merged/opp_lse.npz` |
| R4 | 五個小成員 | 見表格下方的 R4 指令 | 見 R4 指令的 `--out` |
| R5 | 依可預測度加權的池化 | 先設 `T=runs/20261123-0019_e0182/o1_tmp_copy`，每池（`pub`、`priv`）各跑：`python analysis/kx.py --pool <池> --out $T/kx` → `python analysis/kh.py vec --pool <池> --kx $T/kx --out $T/kh` → `python analysis/kh.py mats --pool <池> --kh $T/kh --arms sur` | `$T/kh/fam_sur_{pub,priv}.npz` |

**R4 指令**（各區塊在新的 shell 執行）：

```bash
# 對手側與中層的候選走子偏好方向（GPU），各兩個 λ
export PYTHONHASHSEED=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
P="uv run --locked python analysis/A0271_style_tilt_official.py --processes 16"
$P --side opp --lam-pub 1 --lam-priv 1 --cache-dir runs/e39-cache-opp --out runs/server1/20261121-125745_a0271-e39opp-l1
$P --side opp --lam-pub 0.3 --lam-priv 0.3 --cache-dir runs/e39-cache-opp --out runs/server1/20261121-121845_a0271-e39opp-l0.3
$P --layer rconv10.out --lam-pub 0.3 --lam-priv 0.3 --cache-dir runs/e39-cache-mid --out runs/server3/20261121-124149_a0271-e39mid-l0.3
$P --layer rconv10.out --lam-pub 1 --lam-priv 1 --cache-dir runs/e39-cache-mid --out runs/server3/20261121-133049_a0271-e39mid-l1
# 共用偏好模型（GPU）
uv run --locked python analysis/A0286_shared_pref_mlp.py official --model bilinear=runs/a0286-train-p1000-bilinear/model.pt \
    --out runs/server3/a0286-official-p1000 --processes 16 --cache-dir runs/a0286-cache-official
```

```bash
# 參考局面比對（只用 CPU）
export CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
P="uv run --locked python analysis/A0303_position_match.py"
$P top --out runs/20261122-032342_a0303-top
$P score --cache-dir runs/cache-tilt-own --top runs/20261122-032342_a0303-top/top10.npz --pools pub --proc 4 \
    --out runs/20261122-032408_a0303-pub
$P score --cache-dir runs/cache-tilt-own --top runs/20261122-032342_a0303-top/top10.npz --pools priv --proc 4 \
    --out runs/20261122-032408_a0303-priv
$P merge runs/20261122-032408_a0303-pub runs/20261122-032408_a0303-priv --out runs/server1/20261122-032408_a0303
```

```bash
# 參考局面比對・訓練版（只用 CPU）
export CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
P="uv run --locked python analysis/A0304_position_match_trained.py"
D=runs/20261122-051913_e0160-official
for pool in pub priv; do
  $P official --model runs/20261122-045709_e0160-train/train/model.pt --cache-dir runs/cache-tilt-own \
      --top runs/20261122-032342_a0303-top/top10.npz --pools $pool --threads 16 --out $D/official-$pool
done
$P merge $D/official-pub $D/official-priv --out runs/server1/20261122-051913_e0160-official/official
```

- R4 的「參考局面比對」與「訓練版」只用 CPU（`CUDA_VISIBLE_DEVICES=""`，執行緒分別是 4、16）。
- `runs/cache-tilt-own/` 由 R2 的 `--cache-dir` 產生，R4 也會讀。

### S9 組合：產生上傳檔（只用 CPU）

```bash
CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
uv run --locked python analysis/A0346_typed_exclusion.py apply \
    --config configs/player_variants/test_v1/v16_qpl_typed.json --suffix=-fixA-20261123-133205 -- \
    --run runs/20261119-162637_player-v2 --recheck runs/20261120-094830_a0259/recheck \
    --out runs/20261120-094830_a0259/variants --features runs/20261120-093143_kgx-v1/features.npz --compare ""
```

- **輸出**：
  - 上傳檔：`runs/20261120-094830_a0259/variants/v16-qpl-typed-fixA-20261123-133205/player_v16-qpl-typed-fixA-20261123-133205.csv`；
  - 同資料夾的 `added/…-added.csv`：新題 800 列。
- **`--suffix`**：決定輸出資料夾的名字。同名的資料夾已經存在時，程式會停下來，請換一個 suffix。
- **它讀的東西**：S3 的舊題 800 列、官方新題、S4～S8 的輸出、S2 的全部權重。程式一開始會核對權重。
- **用我們的權重與中間結果時**：上傳檔的 SHA-256 為 `ae102899a53e29b01310298fb097eee5b6fee51563c845b501a0135b1bf18905`。
- **合併**也可以單獨做：

  ```bash
  PYTHONHASHSEED=0 uv run --locked python -m aicup_go.submit.v2 combine --test-dir data/raw/test/20261108/player \
      --original submissions/player/v0.5.1/player_v0.5.1.csv --added <added 檔> --out <輸出>
  ```

## 6. 權重

- 訓練好的權重與中間結果不附在本 repo，可依 S1、S2 自行重新訓練；我們的權重與中間結果也可應主辦單位要求提供。
- 不同機器的浮點運算有細微差異，重練的權重不會逐位元相同。
- 用自己重新訓練的權重，或自己重算的中間檔（包括在別台機器重跑）時，請設定 `AICUP_GO_NEW_WEIGHTS=1`（第 4 節）。

## 7. 主要程式的輸入與輸出

| 程式 | 做什麼 | 輸入 | 輸出 |
|---|---|---|---|
| `aicup_go.submit.canon` | 前處理：拿掉 SGF 根節點的讓子數 | 官方題目檔與候選檔 | 前處理後的 CSV |
| `aicup_go.submit.make` | 依參數建立各成員、預測、組合 | 前處理後的 CSV、權重、參數 | 上傳檔 |
| `aicup_go.submit.v2` | 新題題號轉換、兩半合併 | 官方新題、舊題 800 列 | 1,600 列的上傳檔 |
| `aicup_go.katago.humannet` | 載入 KataGo Human SL，讀每一手 | 棋譜 | 主幹特徵、走子機率 |
| `aicup_go.player.kg_head` | 比對頭：讀訓練資料、訓練、讀題目 | 官方資料、KataGo 特徵 | 訓練資料、權重、盤向量 |
| `aicup_go.player.tokseq` | tokseq：每手一列詞的嵌入網路 | 官方訓練集 | 權重、盤向量 |
| `aicup_go.player.style` | 棋風網路 | 官方訓練集 | 權重 |
| `aicup_go.rank.levelnet`、`levelnet2` | 等級網路、各等級下法網路 | 官方訓練集 | 權重 |
| `analysis/A0259_official_check.py` | 基本成員的分數、官方候選的留一盤矩陣、組合 | S4 的輸出、權重 | 分數矩陣、上傳檔 |
| `analysis/A0262_readout_fix_a.py` | 讀法修正 | 分數矩陣 | 修正後的分數 |
| `analysis/A0341_gated_combo.py` | 最像的一盤矩陣只留 1～2 盤題（`gate-matrix`）、依盤數分接、候選輪廓（`profile`） | 分數矩陣、輪廓 | 組合後的分數、輪廓 |
| `analysis/A0336_reciprocal_rerank.py` | 前 10 名內二次排序的函式（沒有子指令，由 A0341、A0346 呼叫） | 分數、輪廓 | 重排後的分數 |
| `analysis/A0346_typed_exclusion.py` | 照題型排除，產生最後的上傳檔（S9） | 設定檔、S4～S8 的輸出 | 上傳檔 |
| `analysis/A0276_style_tilt_test.py`、`A0271_style_tilt_official.py` | 候選走子偏好方向（題目、官方候選） | KataGo 特徵 | 分數矩陣 |
| `analysis/A0292_player_opp_identity.py` | 對手下法相似度：比較題目盤與參考盤中對手那一方的下法向量 | 比對頭、棋譜 | 分數矩陣 |
| `analysis/A0286_shared_pref_mlp.py`、`A0303_position_match.py`、`A0304_position_match_trained.py`、`A0311_player_bundle.py` | 五個小成員 | KataGo 特徵、前 10 名名單 | 分數矩陣 |
| `analysis/A0325_player_maxsim.py` | 最像的一盤 | 比對頭的盤向量 | 分數矩陣 |
| `analysis/A0339_more_e25.py`、`A0340_sur_khead.py` | 加訓頭、偽標籤頭與加權池化的分數矩陣 | 比對頭的盤向量 | 分數矩陣 |
| `analysis/kx.py`、`kh.py` | 依可預測度加權的池化（S8 R5）：kx 存官方候選每一手的特徵與可預測度；kh vec 算加權後的盤向量，kh mats 算留一盤矩陣 | 官方候選的棋、17 個比對頭 | 留一盤矩陣 |
| `analysis/qpl_labels.py`（讀檔函式在 `pilot_adapter.py`） | 多盤題的偽標籤（S6） | 17 個比對頭的盤向量 | 偽標籤 JSON |
| `analysis/judge_vocab.py` | S8 候選輪廓用的組合底：各成員的留一盤矩陣對齊後相加 | 留一盤矩陣 | 每池每折的分數 |


`aicup_go.bench`、`aicup_go.rank` 與 `analysis/` 裡還有開發期間用的其他指令，不在第 5 節的重現流程內；其中有些預設的設定檔沒有隨 repo 附上。
## 8. 測試

```bash
CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0 uv run --locked pytest -q
```

- 測試只用 CPU。沒有下面的樣本檔時約 1 分鐘；放了樣本檔約數分鐘。
- 不少測試會用官方資料集附的 20 盤樣本 `sample_train_A.csv`。這個檔不隨本 repo 散布，請放到 `tests/fixtures/`；沒有這個檔時，這些測試會略過。
- 需要 KataGo Human SL 檔或中間結果的測試，檔不在時也會略過。

## 9. 除錯（常見狀況）

| 狀況 | 處理 |
|---|---|
| 程式說某個檔的 SHA-256 和寫死的不同 | 用自己重新訓練的權重，或自己重算的中間檔（包括在別台機器重跑）時，設定 `AICUP_GO_NEW_WEIGHTS=1`（第 4 節） |
| 程式說找不到某個存檔或輸入 | 對照第 5 節各步驟的「放在」欄與輸出路徑；`runs/server1/` 這類資料夾名稱要照寫 |
| 程式說 git 有未提交的改動 | 先 commit；或加 `--allow-dirty`，輸出會標成非正式 |
| 程式要求設定 `PYTHONHASHSEED` | 指令前面加 `PYTHONHASHSEED=0` |
| S9 說輸出資料夾已經存在 | 換一個 `--suffix` |
| GPU 記憶體不足 | 調小 `--processes` 或 `--workers`；`analysis/A0259_official_check.py` 可以用 `--gpu-mib` 限制每個程序的顯示卡記憶體 |
| 想先確認環境裝好了 | 跑第 8 節的測試 |

## 10. 授權與外部資源

- KataGo Human SL 網路：KataGo Neural Network License（https://katagotraining.org/network_license/ ）。本 repo 不附網路檔，由 3.2 的程式下載。
- KataGo 原始碼（v1.18.2）：MIT 授權（見其 LICENSE）。本 repo 不附原始碼，由 3.2 的程式下載。
- 官方 2026 教學程式（https://github.com/AILAB-NDHU/AICup-2026-Tutorial ）：`src/aicup_go/models/official.py` 複製自其中的 `network.py`（官方說明參賽者可自由使用、修改與散布），我們的網路用到其中的 `ResidualBlock`。
- 官方資料：僅供本競賽使用，本 repo 不附。
- `src/aicup_go/katago/assets.py` 另外列了 KataGo 引擎與 g170、kata1 網路，是開發期間比較用的；第 5 節的重現流程不會下載或使用它們。
