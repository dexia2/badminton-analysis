# 放送映像のバドミントン選手から動かす 3D Gaussian アバター構築・再生ガイド（LHM++ × GVHMR × Spark 2.x）

> **この文書について**
> - Deep Research（2026-12-14）による調査レポートを整形して保存したもの。最終確認日：2026年12月14日。
> - **ステップ 1〜6 は 2026-12-15 に手元で検証した**（下の 2 つの「検証結果」節）。
> - 調査前に確認済みだった前提：LHM++ 公式リポジトリ（aigc3d/LHM-plusplus、コードは Apache-2.0、LHMPP-700M、`to_gs_ply.py`、8 視点で VRAM 8 GB 以上）、Spark 2.0（World Labs、MIT、2026 年 4 月、LBS スキニングは実験的機能）。
> - 生成したアバター・入力フレーム・PLY は `work/`（gitignore 済み）に置き、**公開しない**。このリポジトリは公開リポジトリである。
> - 調査に使ったプロンプトは末尾の付録にある。

## 検証結果（2026-12-15、ステップ 1〜4）

LHM++ のコミット 906b5d9（2026-05-29）を Colab L4 で動かした。実際に使ったコードは `pipelines/avatar/` にある。以下の点で本文を訂正・補足する。

- **ライセンス（検証済み）**
  - 重み（`LICENSE_WEIGHT`）は CC BY-NC 4.0。
  - EG3D 由来の部分（`LICENSE_NVIDIA`）は「研究・評価目的の非商用のみ」。
  - 個人の非公開・非商用の利用は、どちらも禁じていない。
  - LHMPP-Prior の 3 ファイルのライセンス（Issue #12）は、2026-12-15 時点で未回答。
- **重みの入手（訂正）**
  - LHMPP-Prior と LHMPP-Assets は HuggingFace の公式リポジトリ `3DAIGC/*` にもあり、数十秒で取れた。
  - LHMPP-700M-PixelShuffle は ModelScope にしかない（HF のリポジトリは非公開）。サイズは 4.9 GB。
  - ModelScope の `snapshot_download` は Colab から 1 ファイルあたり毎秒約 0.5 MB と遅い。HTTP の Range を使った並列取得と SHA-256 照合に切り替えた。
  - このほか初回の推論時に DINOv2 の重み（1.1 GB、dl.fbaipublicfiles.com）を自動で取得する。
- **環境（訂正）**
  - 2026-12 の Colab は Ubuntu 24.04、nvcc 13.0、gcc 13。
  - torch 2.3（cu121）の拡張ビルドには、CUDA 12.5 のツールキット（apt）と gcc 11 が必要だった。
  - pytorch3d は依存パッケージ（fvcore と iopath）を先に入れる。
  - gsplat は事前ビルド版の wheel（`1.4.0+pt23cu121`）に入れ替える。PyPI 版は初回実行時にコンパイルしようとして失敗する。
  - micromamba ではなく uv で Python 3.10 の venv を作った。flash-attn 2.5.8 も入る。
  - 手順は `pipelines/avatar/colab/setup_lhmpp.sh`。
- **入力画像（補足）**
  - 504×840（縦横比 5:3）の人物中心の切り抜き。公式サンプルは背景付きのままで、LHM++ は画像入力時に背景を除去しない。
  - 背景除去は必須ではない。720p の王適嫻では、背景を残したほうが髪の色が自然だった。
  - ラケットは YOLOv8-seg の人物マスクと BiRefNet を組み合わせて外せた。
- **動きデータ（検証済み・訂正）**
  - 必要なのは JSON だけではない。`<motion>/smplx_params/NNNNN.json` に加えて、次の 2 つがないと動かない（マスクのないフレームは読み飛ばされ、`bbox.json` がないと例外で止まる）。
    - `<motion>/samurai_seg/NNNNN.png`（マスク）
    - `<motion>/bbox/bbox.json`
  - **`bbox.json` は `{stem: [cx, cy, w, h]}` で、箱の中心座標**（`core/structures/bbox.py` の `to_whwh`）。左上座標で書くと、描画範囲がずれて脚が切れる。
  - `lhand_pose` と `rhand_pose` は `(15, 3)`。
  - `expr` は JSON に入れなくてよい（読み込み時に 100 次元の 0 が入る）。表の「`(10,)`」は誤り。
  - `pad_ratio`（0 なら補正なし）も読まれる。
  - 変換は `pipelines/avatar/gvhmr_to_lhmpp_motion.py`。
- **座標（検証済み）**
  - `smpl_params_incam` と `K_fullimg` をそのまま入れると、LHM++ が姿勢を付けた点群は GVHMR の 3D 関節と数 cm で一致した。
  - PixelShuffle モデルは体型（betas）を自分で予測する（`use_pred_shape_for_render`）。
  - そのため骨盤位置を J_pelvis(b_gvhmr) − J_pelvis(b_avatar) だけずらす補正を入れた。補正量は 3〜4 cm。
  - incam で動かす限り、Issue #30 の global↔incam 変換は不要。
- **出力（検証済み）**
  - 標準姿勢（T ポーズ）の PLY は 16 万点、10.4 MB。スキニングウェイトは含まない。
  - 書き出しにかかる時間は、入力 1 枚で 3 秒、4 枚で 5 秒、8 枚で 8 秒。
  - 描画は 1 クリップ（75 フレーム）あたり、ニューラル描画と 3DGS の 2 種類を合わせて 15〜22 秒。
- **品質**
  - 入力 1 枚だと背中の柄が消える。4 枚と 8 枚の差は小さい。
  - 放送カメラ視点では、ニューラル描画と 3DGS のみの描画の差はほとんど見えない。

## 検証結果（2026-12-15、ステップ 5〜6：スキニングの書き出しとブラウザ再生）

コードは `pipelines/avatar/colab/export_skinned_avatar.py`（Colab）、`pipelines/avatar/build_avatar_bundle.py` と `export_avatar_motion.py`（Mac）、`sim/viewer/avatar_studio.html`（ビューア）。

- **LHM++ の姿勢付けは、ゼロ姿勢に直した後は普通の SMPL-X の LBS**（`transform_to_posed_verts_from_neutral_pose`）。
  - 流れ：標準姿勢の点 ＋ 予測オフセット → ボクセルのスキニングウェイトでゼロ姿勢へ → `shape_dirs · betas` を足す → `J(betas)` の関節変換で LBS。
  - ガイドの「方法 A」のとおり内部から重みを取り出し、ゼロ姿勢の点・体型の基底・関節の求め方を `core.npz` に保存した。
  - 自前で組み直した LBS は LHM++ 自身の姿勢付けと一致した（最大 0.001 mm）。上位 4 ボーン・8 ビット重み（Spark の形式）にすると、平均 0.8〜1.0 mm、最大 8〜13 mm。
  - 書き出した PLY・スキン・骨格を読み戻した確認と、ビューアの JavaScript（`?selftest=1`）でも同じ値（平均 0.77 mm）。
- **体型（betas）はゼロ姿勢で後から足されている**（`use_id_info=False`）。服や髪のオフセットはそのままで、体型だけを Mac 上で差し替えられる。
- **「胴体が太い」の原因は、LHM++ が推定した体型**。
  - 不透明なガウシアンは体の表面より平均 1.5〜2 cm 内側にあり、見た目の輪郭は推定体型の SMPL-X の体とほぼ同じ幅になる（林丹の胸の幅：輪郭 37 cm、体 39 cm）。
  - 推定体型は身長 1.77 m で実際の林丹に近い。GVHMR の体型は細いが 1.63 m と小柄すぎる。
  - β1 を −1 すると、身長を保ったまま胸・腰の幅が約 3 cm、厚みが 2〜4 cm 減る。これを `slim10`（−2 は `slim20`）として用意した。
- **GVHMR の動き**
  - `work/gvhmr_final/*.npz` の `joints_world` は、GVHMR の世界座標を y 軸まわりに回し、最初のフレームの骨盤を原点に移したもの（`smpl_params_global` とは向きが違う）。
  - クリップごとにこのヨー角を推定してルートの向きに掛けた。順運動学の関節との差は平均 2 cm（SMPL と SMPL-X の関節の差）。
  - ビューアは毎フレーム、アバターのルート関節を GVHMR の骨盤の位置に置く。そのため LHM++ の描画で必要だった J_pelvis の補正は要らない。配置は Form Studio と同じ（インパクト時の骨盤が x=z=0、床が y=0）。
- **Spark 2.4.0 と Three.js 0.180.0**（jsDelivr の importmap）
  - `SplatSkinning`：ボーンは最大 256 本、1 スプラットあたり 4 本、重みは 8 ビット。`skinData` は `uint16 = weight_u8 | bone << 8`。
  - LBS（`SplatSkinningMode.LINEAR_BLEND`）を使うには、`SplatMesh({extSplats: true, covSplats: true})` と `SparkRenderer({covSplats: true, accumExtSplats: true})` が必要。後者が無いと "Generator must be provided" になる。
  - 静止姿勢の行列は単位行列のままにして、`setBoneMatrix` に SMPL-X の相対変換を毎フレーム渡す。
  - スキニングを付けたら `mesh.updateGenerator()`、毎フレーム `skinning.updateBones()` を呼ぶ。
  - 16 万スプラットのアバター 2 体を並べても、Mac の Chrome で 58〜60 fps。
- **データ量**（1 選手・1 体型）：PLY 10 MB ＋ スキン 1.2 MB ＋ 骨格 8 KB。動きは 35 クリップで計 3 MB（JSON）。

## 結論

手元のバドミントン放送映像（35 クリップ、手前コートで身長 300〜500px）と GVHMR 出力（`hmr4d_results.pt`）を使い、Google Colab（L4 24GB）上の **LHM++（LHMPP-700M-PixelShuffle）** で、SMPL-X で動かせる 3D Gaussian Splatting（3DGS）アバターを作り、自作ブラウザビューアで再生する構成は技術的に実現可能である。

- **品質の見込み**
  - 手前コートの鮮明な静止〜構えのフレーム（正面・背面・側面など 4〜8 枚）を厳選する。
  - 背景に加えてラケットを前景マスクから除けば、コート俯瞰の 3D ビューア上で「体型・ユニフォームの色柄・髪型の雰囲気」は十分見分けられる水準に届く見込みが高い。
  - ただし入力解像度の制約から、顔や指先の高精細表現には限界がある。
  - ラケットは SMPL-X の骨格の外にあるため、別の 3D メッシュとして手首のボーンに付ける設計を前提とする。
- **推奨構成**
  - 再構成モデル：LHMPP-700M-PixelShuffle（標準 3DGS `.ply` の出力と軽量な推論に対応）。
  - 前処理：フレームの自動選定と、BiRefNet / SAM 2 による人物単体のマスク抽出（ラケット除外、過度な顔補正はしない）。
  - 再生方法は 2 段階で進める。
    - 第 1 段階：Colab で動画にレンダリングし、早めに品質を確認する。
    - 第 2 段階：標準姿勢（canonical T-pose）の PLY と LBS スキニングウェイトを書き出し、Spark 2.4.0 でブラウザ上でリアルタイムに動かす。
- **前提条件**：Spark 2.x は `three >= 0.180.0` を要求する。単一 HTML ビューアの Three.js を 0.160 から 0.180.0 に上げることが、リアルタイム 3DGS 再生の前提になる。

| 検討項目 | 推奨する選択肢 | 選定理由と主な注意点 |
|---|---|---|
| 再構成モデル | LHMPP-700M-PixelShuffle（次点：LHMPP-700M-SMPLX-FREE） | 視点 1〜16 枚の pose-free 入力に対応し、標準 3DGS `.ply` を直接出力できる。推論は 8 視点で 1.31 秒、最小 VRAM 8 GB。重みは ModelScope から取るのが確実。 |
| 計算環境 | Google Colab L4（24GB）。T4 16GB は非推奨 | Flash Attention 未導入の環境で OOM の報告がある（Issue #4）。FlashAttention-2 に対応した世代で余裕のある L4 が安全。 |
| 前処理 | 自動スコアで 4〜8 枚を選定 ＋ BiRefNet / SAM 2 でマスク | 手前コート（300px 以上）・ブレが少ない・全身が見える・手足を広げた 1 枚以上、を選ぶ。ラケットのマスク除外は必須。 |
| 動きデータ | 動画での検証は `smpl_params_incam`、3D ビューアへの統合は `smpl_params_global` | GVHMR Issue #30 の骨盤回転中心 J_pelvis の補正（最大 738 mm の誤差を避ける）と、SMPL / SMPL-X の差（約 13.6 cm）の確認が必要。 |
| ブラウザ再生 | Spark 2.4.0（`SplatSkinning` / dyno）＋ Three.js 0.180.0 | 選手 1 人につき標準姿勢の PLY 1 ファイル（約 10.9 MB の試算、SPZ 圧縮ならさらに軽い）と LBS ウェイトで、35 クリップすべてを 60fps で動かせる。`SplatSkinning` の 55 関節 API の詳細はソースの直接確認が必要（要確認）。 |

### 最短の作業手順（6 ステップ）

ステップ 1〜4 で Colab の動画レンダリングと単体 PLY の品質を確かめ、放送映像から作ったアバターの品質を見極めてから、ステップ 5〜6 のブラウザ統合に進むと手戻りが少ない。

1. **フレームの自動選定とマスク作成（Mac）**
   - 35 クリップから YOLOv8-Pose、バウンディングボックス、Laplacian 分散を使い、林丹・王適嫻それぞれ 4〜8 枚のベストフレームを抽出する（正面・背面・左右と、手足を広げた 1 枚）。
   - 人物マスク（ラケット除外）を作る。
2. **GVHMR → LHM++ の動きデータ JSON 変換（Mac）**
   - `hmr4d_results.pt` からフレームごとの SMPL-X JSON を作る。
   - まず確認用に 1 クリップ（50〜75 フレーム）だけ変換する。
3. **LHM++ の環境構築と重みの取得（Colab L4）**
   - Python 3.10 の隔離環境（micromamba など）に PyTorch 2.3.0 と CUDA 12.1 の依存一式を入れる。
   - ModelScope から LHMPP-700M-PixelShuffle と LHMPP-Prior を取る。
4. **1 視点と 4〜8 視点の比較、標準姿勢 PLY の書き出し（Colab）**
   - `scripts/inference/to_gs_ply.py` で標準姿勢（T-pose）の `.ply` を作る。
   - 同時に動画レンダリング（Neural Renderer 版と、`--gs` の純粋な 3DGS 版）で、放送映像から作れる品質の上限を見極める。
5. **スキニングウェイトの抽出（Colab）**
   - LHM++ の `smplx_voxel_skinning.py`（または T-pose の SMPL-X 頂点との最近傍探索）から、160,000 点それぞれの上位 4 本の LBS ウェイトを書き出す。
   - 固定した betas での 55 関節の骨格（`skeleton.json`）も書き出す。
6. **自作ビューアへの統合（Mac）**
   - 単一 HTML の Three.js を 0.180.0 に上げる。
   - Spark 2.4.0 で標準姿勢の PLY と LBS ウェイトを読み込む。
   - GVHMR の `smpl_params_global`（床 y=0・コート座標に合わせ済み）でリアルタイムに再生する。

---

## 1. LHM++ の実行環境・重み・入出力仕様と Colab 構築手順

### 環境要件と Google Colab での構築コマンド

LHM++ 公式リポジトリ（aigc3d/LHM-plusplus）の `INSTALL.md` がテスト済みとして指定する環境は、Linux（Ubuntu）・Python 3.10・PyTorch 2.3.0・torchvision 0.18.0・CUDA 12.1 である。

導入するもの：
- 3D 点群演算とガウシアンのラスタライズ用：`xformers==0.0.26.post1`、`pointops`（リポジトリ内 `./lib/pointops/` から CUDA ビルド）、`spconv-cu121`、`torch_scatter`、`pytorch3d`、`diff-gaussian-rasterization`、`simple-knn`、`gsplat`。
- 疎視点の入力抽出用：`rembg[cpu]`。
- 動画のセグメンテーションを LHM++ 側で行う場合のみ：改変版 SAM 2（hitsz-zuoqi/sam2）。

現在の Colab の標準環境は Python や PyTorch がより新しい版に移っている。公式の prebuilt wheel（Python 3.10 + PyTorch 2.3.0 + CUDA 12.1 向け）をそのまま入れると ABI の不整合を起こしやすい。Colab では micromamba で Python 3.10 の隔離環境を作り、公式どおりの版をそろえるのが最も再現性が高い。

（要確認：Colab の最新 NVIDIA ドライバと CUDA 12.1 ランタイムの適合性、`torch_scatter` / `gsplat` / `flash-attn` の正確な wheel URL。実行時の環境で確かめる。）

```bash
# 0. GPU確認（L4 24GBを強く推奨）
nvidia-smi

# 1. micromambaでPython 3.10環境を作成（Colab標準Pythonとの競合を回避）
curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj bin/micromamba
./bin/micromamba create -y -n lhmpp python=3.10 pip -c conda-forge
eval "$(./bin/micromamba shell hook --shell bash)"
micromamba activate lhmpp

# 2. リポジトリ取得
git clone https://github.com/aigc3d/LHM-plusplus.git
cd LHM-plusplus

# 3. PyTorch 2.3.0 + CUDA 12.1 + xformers（INSTALL.md準拠）
pip install torch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0 --index-url https://download.pytorch.org/whl/cu121
pip install -U xformers==0.0.26.post1 --index-url https://download.pytorch.org/whl/cu121

# 4. Flash Attention（Issue #4のOOM回避のためL4環境では導入推奨。環境適合性は要確認）
pip install ninja packaging
pip install flash-attn --no-build-isolation

# 5. 基本依存と背景除去
pip install -r requirements.txt
pip install "rembg[cpu]"

# 6. CUDA拡張・3Dライブラリ群（INSTALL.md準拠）
cd ./lib/pointops/ && python setup.py install && cd ../../
pip install spconv-cu121
# torch_scatter：https://data.pyg.org/whl/ から torch_scatter-2.1.2+pt23cu121-cp310-cp310-linux_x86_64.whl を導入（URL要確認）
pip install torch_scatter -f https://data.pyg.org/whl/torch-2.3.0+cu121.html
pip install --no-index --no-cache-dir pytorch3d -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt230/download.html
pip install git+https://github.com/ashawkey/diff-gaussian-rasterization/
pip install git+https://github.com/camenduru/simple-knn/
# gsplat：INSTALL.md記載の gsplat whl から gsplat-1.4.0+pt23cu121-cp310-cp310-linux_x86_64.whl を取得して導入（URL要確認）
# pip install gsplat-1.4.0+pt23cu121-cp310-cp310-linux_x86_64.whl

# 7. モデル重みとPriorのダウンロード（ModelScope利用）
pip install modelscope
python scripts/download_pretrained_models.py --prior
python -c "from modelscope import snapshot_download; snapshot_download('Damo_XR_Lab/LHMPP-700M-PixelShuffle', local_dir='./pretrained_models/Damo_XR_Lab/LHMPP-700M-PixelShuffle')"
```

### Colab・実運用で既知の詰まりどころと回避策（Issue ベース）

公式リポジトリの Issue から、環境構築と 3DGS 出力で踏みやすい 4 つの落とし穴がわかっている。

1. **Flash Attention 未導入による OOM（Issue #4）**
   - 16 GB 環境での `OutOfMemoryError` の報告に対し、開発者 lingtengqiu は「8 視点推論自体は最低 8 GB VRAM で動く」と案内し、GPU メモリ監視スクリプトを提供した。最終的には、質問者が Flash Attention を正しくコンパイル・導入して解消している。
   - Colab の T4（16 GB、Turing / sm_75）は FlashAttention-2 に非対応なので、メモリ急増のリスクを避ける意味でも L4（24 GB、Ada Lovelace / sm_89）を強く推奨する。
   - T4 で xformers だけで安定して動くかは要確認。
2. **モデルの選び間違いによる 3DGS PLY の色破綻（Issue #2・#3）**
   - 初期公開版の LHMPP-700M は、ガウシアンの直接描画に RGB の教師信号を与えていなかった。ガウシアンは Neural Renderer（DPT）に渡す特徴マップの中間媒体にすぎなかった。
   - README 本文には、更新版の LHMPP-700M が 3DGS PLY 出力に対応したという更新履歴がある。一方で、モデル一覧表、`core/utils/model_card.py` の `GS_RENDER_SUPPORTED_MODEL_NAMES`、`to_gs_ply.py` のチェック処理で正式に許可されているのは **LHMPP-700M-PixelShuffle と LHMPP-700M-SMPLX-FREE の 2 つだけ**である。それ以外のモデル名を指定すると `to_gs_ply.py` はエラーで終わる。
   - 推論内部の `GaussianModel.save_ply()` を手で呼んだユーザーで、目元の黒ずみや後頭部の青いフローターが出た事例がある。開発者は、正規化・変換を含む公式スクリプト `scripts/inference/to_gs_ply.py` を使うよう案内している。
3. **HuggingFace 上の重みの公開遅れとローカルパス指定（Issue #1・#7・README.md）**
   - README には、LHMPP-700M-PixelShuffle について「Hub weights pending; use local checkpoint + --model_path until published」と書かれている。
   - 一方、ModelScope にはすでに `Damo_XR_Lab/LHMPP-700M-PixelShuffle`（および `LHMPP-700M-PixelShuffle-DNA`）がある。
   - ModelScope からローカルに取り、`--model_path` を明示して実行するのが最も確実（実行時点の公開状況は要確認）。
4. **手の歪みやクリッピング（Issue #9）**
   - 手の細部が潰れていたり胴体と重なっていたりする入力画像では、手の周りの破綻が目立ちやすい。
   - 後述のフレーム選定で、手足の開いた鮮明なフレームを必ず含めることが大事。

### 重みの配布場所・サイズ・ライセンス

LHM++ のモデル群は主に ModelScope（Damo_XR_Lab）と HuggingFace（3DAIGC）で配布されている。正確なファイルサイズは公式 README に書かれていない（要確認）。HuggingFace / ModelScope 上のパラメータ表記（1B〜1.2B、Safetensors）から、1 チェックポイントあたり概ね 2〜4 GB 前後（FP16/BF16 換算の試算）と見込まれる。

| 対象 | ModelScope リポジトリ ID | HuggingFace リポジトリ ID | 用途・3DGS PLY 出力 |
|---|---|---|---|
| LHMPP-700M-PixelShuffle（推奨・既定） | `Damo_XR_Lab/LHMPP-700M-PixelShuffle` | `3DAIGC/LHMPP-700M-PixelShuffle`（公式の公開状況は要確認。コミュニティミラー `federicoramos77/LHMPP-700M-PixelShuffle` は 1B 表記で存在） | PLY 出力対応（○）・gs_render 対応・軽量 MLPPixelShuffle ヘッド |
| LHMPP-700M-SMPLX-FREE | `Damo_XR_Lab/LHMPP-700M-SMPLX-FREE` | `3DAIGC/LHMPP-700M-SMPLX-FREE`（公開状況は要確認） | PLY 出力対応（○）・gs_render 対応 |
| LHMPP-700M | `Damo_XR_Lab/LHMPP-700M` | `3DAIGC/LHMPP-700M`（1B 表記） | 標準版（README の仕様表では 3DGS 出力「—」、更新の注記あり） |
| LHMPPS-700M | `Damo_XR_Lab/LHMPPS-700M` | 未確認（要確認） | 省メモリ版（VRAM 7.3 GB、3DGS 出力「—」） |
| LHMPP-Prior（必須） | `Damo_XR_Lab/LHMPP-Prior` | `3DAIGC/LHMPP-Prior` | `human_model_files`、`voxel_grid`、`BiRefNet-general-epoch_244.pth`、`arcface_resnet18.pth` など |
| LHMPP-Assets（任意） | `Damo_XR_Lab/LHMPP-Assets` | `3DAIGC/LHMPP-Assets` | サンプルの動きデータ（motion_video） |

**重みのライセンス（一次情報の確認状況）**
- コードはリポジトリ直下の `LICENSE` により Apache-2.0 で公開されている。
- しかしリポジトリ直下には別に `LICENSE_WEIGHT` と `LICENSE_NVIDIA` がある。今回の調査では `LICENSE_WEIGHT` の本文を取得できなかった。CC BY-NC などの非商用条項や具体的な文言は、github.com/aigc3d/LHM-plusplus/blob/main/LICENSE_WEIGHT を直接見て確かめる必要がある（要確認）。
- 参考となる関連情報：
  - 前身の LHM の Issue #175（2026-06-18）で、開発者 lingtengqiu は「公開した LHM の重みは Apache-2.0 で商用利用可能だが、基盤の SMPL-X / FLAME パラメータは権利者の非商用ライセンスに従う」と明言している。
  - LHM++ の Issue #12（2026-12-03 オープン、未回答）では、LHMPP-Prior に含まれる必須 3 ファイル（`cano_1_volume.npz`、`human_prior_constrain.npz`、`1_160000.ply`）にライセンスの明記がないことが指摘されており、再配布や商用転用の可否はまだ確定していない。
- 個人の非公開・非商用利用の範囲では支障は出にくいが、ダウンロード前に `LICENSE_WEIGHT` の原文と SMPL-X の規約を確認しておくこと。

### 入力画像の要件と出力仕様（標準姿勢かポーズ後か、スキニングウェイト）

**入力**（公式 README.md と論文 arXiv:2506.13766v2 による）
- 参照画像は 1 枚から任意枚数まで受け付ける（N ≥ 1。ベンチマーク評価は 1v / 4v / 8v / 16v、動的ベンチマークの標準は 8 視点）。
- pose-free とは、入力画像のカメラ内外パラメータや人物ポーズ（SMPL-X など）を事前に推定・指定しなくてよいという意味。
  - モデル内部の Point-Image Transformer（PIT）が、DINOv2 で抽出した 2D 画像トークンと、SMPL-X テンプレート上の 3D アンカー点トークンを、マルチモーダルアテンションで直接対応づける。
- 最低解像度の具体的な記載は公式文書にない（要確認）。
- Running Tips の推奨：高解像度であること、手の細部が見えること、少なくとも 1 枚は手足を十分に広げた全身ポーズを含めること。
- 背景除去は前提処理。公式パイプラインは、疎視点の入力抽出に `rembg[cpu]`、マスク生成に BiRefNet（`BiRefNet-general-epoch_244.pth`）を使う。

**出力**（`scripts/inference/to_gs_ply.py` の挙動。README とソースコードで確定）
- `--pose_dir` を省略（空指定）した場合：
  - 合成の単一フレームのカメラと、標準 T-pose の SMPL-X 角度を組み立てる。
  - `model.inference_gs` → `GaussianModel.save_ply` を通じて、**標準姿勢（canonical T-pose）の 3DGS `.ply`** を書き出す。
  - 既定の出力先：`outputs/tpose_output/{ref_images_parent}.ply`
- `--pose_dir` に単一フレームの SMPL-X JSON を指定した場合：
  - その JSON の身体姿勢とカメラ内部パラメータを読み込み、`model.renderer.animate_gs_model` で変形した**ポーズ後の 3DGS `.ply`** を書き出す。
  - 既定の出力先：`outputs/animation_output/{sequence_name}/{ref_images_parent}_{json_stem}.ply`
- どちらのモードでも、`GaussianModel.save_ply` が保存するのは標準的な 3DGS PLY（位置・SH 係数・不透明度・スケール・回転）だけで、**スキニングウェイトは含まれない**。
- OBJ や GLB のようなポリゴンメッシュの書き出し機能もない。
- ただし LHM++ 内部の `core/models/rendering/skinnings/smplx_voxel_skinning.py` は各ガウシアンの LBS ウェイトを計算・保持しているので、推論コードから別ファイルに出力することはできる（第 4 節で詳述）。
- 動画レンダリングは、Neural Renderer による高精細 RGB（既定）と、ガウシアンの直接ラスタライズだけの RGB（`--gs` / gs_render）を切り替えられる。

```bash
# ColabでのCanonical T-pose PLY書き出しコマンド（README.md準拠）
python scripts/inference/to_gs_ply.py \
  --model_path ./pretrained_models/Damo_XR_Lab/LHMPP-700M-PixelShuffle \
  --image_glob "./my_inputs/lindan_selected/*.png"

# 単一フレームのポーズ済みPLY書き出し例
python scripts/inference/to_gs_ply.py \
  --model_path ./pretrained_models/Damo_XR_Lab/LHMPP-700M-PixelShuffle \
  --pose_dir "./my_motions/clip01/smplx_params/00000.json" \
  --image_glob "./my_inputs/lindan_selected/*.png"
```

### 実行時間とメモリ要件（モデル別）

LHM++ は、Encoder–Decoder Point–Image Transformer のトークン統合（merge / unmerge）によって、160,000 点の高密度 3DGS を作りつつ、前身モデル（LHM-0.7B、1 視点で 74.31 秒）より最大 94 倍速くなっている。

| モデル | 3DGS PLY 出力 | ガウシアン数 | 最小 VRAM（サービス要件） | 推論時間（1v / 4v / 8v / 16v） |
|---|---|---|---|---|
| LHMPP-700M-PixelShuffle | ○ | 160,000 | 8 GB | 0.79 s / 1.00 s / 1.31 s / 2.13 s |
| LHMPP-700M-SMPLX-FREE | ○ | 160,000 | 8 GB | 0.79 s / 1.00 s / 1.31 s / 2.13 s |
| LHMPP-700M | —（更新の注記あり） | 160,000 | 8 GB | 0.79 s / 1.00 s / 1.31 s / 2.13 s |
| LHMPPS-700M | — | 160,000 | 7.3 GB | 0.79 s / 1.00 s / 1.31 s / 2.13 s |

これはアバター再構成単体のフォワード推論の時間である。動画レンダリングでは、これにフレーム数（50〜75 フレーム）分のラスタライズと Neural Renderer の処理時間が加わる。1 クリップ 2〜3 秒の規模なら、Colab L4 で実用的な待ち時間に収まる（フレームごとのレンダリング速度は実測で要確認）。

---

## 2. GVHMR の SMPL-X パラメータで LHM++ を動かす手順と座標変換

### LHM / LHM++ の動きデータの形式と、同梱のモーション抽出ツール

- LHM++ のアニメーション推論は、1 フレームにつき 1 つの JSON ファイル（例：`motion_video/BasketBall_I/smplx_params/00014.json`）を、ディレクトリ内の連番で読み込む。
- 表情も動かす場合だけ、同名の FLAME パラメータ JSON（`../flame_params/<同名>.json`）を併用できる。
- LHM++ の Issue #5 で公式の「動画から動きを抽出するスクリプト」として案内されているのは、別リポジトリの **aigc3d/LHM_Track** である。
  - `LHM_Track/track_video.py` と関連コードの流れ：
    1. Sapiens で 2D キーポイントを予測する。
    2. Multi-HMR 系の参照定数を持つ `video2motion.py` で SMPL-X を推定し、`smplx_gs_smooth`（6D 回転による平滑化、既定 30fps）をかける。
    3. FLAME で表情を推定する。
  - これでフレーム別の JSON を作っている。
- 手元にはすでに GVHMR の動きがあるので LHM_Track を回す必要はなく、下の仕様に合わせて JSON を直接変換すればよい。

### GVHMR → LHM++ パラメータ対応表

LHM++ の推論コード群（`scripts/inference/to_gs_ply.py`、`app_inference.py`、`infer_unified.py`、`LHM_Track/engine/pose_estimation/video2motion.py`）から確認した JSON のキーと、GVHMR 出力（`hmr4d_results.pt`）の対応：

| LHM++ JSON キー | 形状・型 | 単位・表現 | GVHMR 側の対応・変換 | 座標系・補足 |
|---|---|---|---|---|
| `root_pose` | `(3,)` list[float] | ラジアン（軸角） | `smpl_params_incam["global_orient"][t]`（動画検証時）または `smpl_params_global["global_orient"][t]`（世界座標を使うとき） | LHM の動画推論は OpenCV のカメラ座標系（+X 右、+Y 下、+Z 奥）が標準 |
| `body_pose` | `(21, 3)` list[list[float]] | ラジアン（軸角） | `body_pose[t].reshape(21, 3)` | GVHMR が `(T, 63)` の平坦な配列なら `(21, 3)` に reshape。21×3 は SMPL-X の関節数と一致 |
| `betas` | `(10,)` list[float] | 無次元（形状係数） | `betas[t]`（推奨：全フレーム・全クリップの中央値に固定） | GVHMR の推論時の内部モデルが SMPL か SMPL-X かは念のため要確認 |
| `trans` | `(3,)` list[float] | メートル（並進） | `transl[t]` | LHM++ のキー名は `transl` ではなく `trans` |
| `jaw_pose` | `(3,)` list[float] | ラジアン（軸角） | 無いので `[0.0, 0.0, 0.0]` で埋める | 口を閉じたニュートラル姿勢 |
| `leye_pose` | `(3,)` list[float] | ラジアン（軸角） | `[0.0, 0.0, 0.0]` | 視線は正面 |
| `reye_pose` | `(3,)` list[float] | ラジアン（軸角） | `[0.0, 0.0, 0.0]` | 視線は正面 |
| `lhand_pose` | `(15, 3)`（検証済み） | ラジアン（軸角） | 全要素 0.0（15 関節 × 3） | `smplx_voxel_skinning.py` が `(B, 15, 3)` として 55 関節に連結する |
| `rhand_pose` | `(15, 3)`（検証済み） | ラジアン（軸角） | 全要素 0.0（15 関節 × 3） | 同上 |
| `expr` | 省略可（訂正） | 無次元（表情係数） | 入れない | 読み込み時に 100 次元の 0 が入る（`prepare_motion_seqs_eval`）。`(10,)` は誤り |
| `focal` | `[fx, fy]` | ピクセル | `[K_fullimg[t,0,0], K_fullimg[t,1,1]]` | `_load_pose_minimal` が `intrinsic[0,0]`, `[1,1]` に代入する |
| `princpt` | `[cx, cy]` | ピクセル | `[K_fullimg[t,0,2], K_fullimg[t,1,2]]` | `_load_pose_minimal` が `intrinsic[0,2]`, `[1,2]` に代入する |
| `img_size_wh` | `[W, H]` | ピクセル | `[1920, 1080]`（林丹）または `[1280, 720]`（王適嫻） | `app_inference.py` などが参照する。動画書き出しの fps は手元の素材に合わせて 25 を指定 |

**`smpl_params_global` と `smpl_params_incam` の使い分け**
- Colab で LHM++ の動画レンダリングを回し、放送カメラ視点で品質を確かめるとき：`smpl_params_incam` と `K_fullimg` の組み合わせが最も確実。カメラ外部行列が単位行列のままで、放送カメラの投影と一致するため。
- 自作 Three.js ビューアのコート上に選手を置いて自由視点で再生するとき：重力方向に揃っていて床に接地済みの `smpl_params_global` を使う。

### 最小の変換コード例（GVHMR `.pt` → LHM++ JSON 連番）

```python
import json
from pathlib import Path
import numpy as np
import torch

def convert_gvhmr_to_lhmpp_json(
    pt_path: str,
    out_dir: str,
    img_size_wh: tuple[int, int] = (1920, 1080),
    use_global: bool = False,
    fixed_betas: np.ndarray | None = None,
) -> None:
    """GVHMRのhmr4d_results.ptをLHM++用のフレーム別SMPL-X JSON群へ変換する。"""
    data = torch.load(pt_path, map_location="cpu", weights_only=False)
    key = "smpl_params_global" if use_global else "smpl_params_incam"
    params = data[key]

    global_orient = params["global_orient"].cpu().numpy()  # (T, 3)
    body_pose = params["body_pose"].cpu().numpy()          # (T, 63) or (T, 21, 3)
    betas = params["betas"].cpu().numpy()                  # (T, 10)
    transl = params["transl"].cpu().numpy()                # (T, 3)
    K_all = data["K_fullimg"].cpu().numpy()                # (T, 3, 3) or (3, 3)

    T = global_orient.shape[0]
    body_pose = body_pose.reshape(T, 21, 3)
    if fixed_betas is None:
        # クリップ内の体型ブレを抑えるため中央値で統一
        fixed_betas = np.median(betas, axis=0)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    zeros_3 = [0.0, 0.0, 0.0]
    zeros_hand = np.zeros((15, 3), dtype=np.float32).tolist()  # 要確認：サンプルJSONが(45,)ならflatten
    zeros_expr = np.zeros((10,), dtype=np.float32).tolist()    # 要確認：サンプルJSONの次元数を確認

    for t in range(T):
        K = K_all[t] if K_all.ndim == 3 else K_all
        frame_dict = {
            "root_pose": global_orient[t].astype(float).tolist(),
            "body_pose": body_pose[t].astype(float).tolist(),
            "betas": fixed_betas[:10].astype(float).tolist(),
            "trans": transl[t].astype(float).tolist(),
            "jaw_pose": zeros_3,
            "leye_pose": zeros_3,
            "reye_pose": zeros_3,
            "lhand_pose": zeros_hand,
            "rhand_pose": zeros_hand,
            "expr": zeros_expr,
            "focal": [float(K[0, 0]), float(K[1, 1])],
            "princpt": [float(K[0, 2]), float(K[1, 2])],
            "img_size_wh": [int(img_size_wh[0]), int(img_size_wh[1])],
        }
        with open(out_path / f"{t:05d}.json", "w", encoding="utf-8") as f:
            json.dump(frame_dict, f)

# 使用例（動画レンダリング検証用：incam座標）
# convert_gvhmr_to_lhmpp_json("clip01/hmr4d_results.pt", "my_motions/clip01/smplx_params", (1920, 1080), use_global=False)
```

### GVHMR Issue #30：骨盤を中心とする回転 J_pelvis による座標変換の注意

- GVHMR の Issue #30（smpl_params_global and camera extrinsic parameters）は実在する。
- 経緯：
  - 2024 年 10 月に「`smpl_params_global` とカメラ外参で映像に正しく再投影できない」「同じ固定カメラの 2 人の相対位置が原点に重なってしまう」という質問が投稿された。
  - 開発者 zehongs が「GVHMR は global と incam の変換を明示的にモデル化していないため追加の計算が要る」と回答した。
  - 2026-02-23 に、コントリビュータ kleer001 が厳密な閉形式解を導出・検証した。
- 根本原因は、SMPL / SMPL-X が `global_orient` の回転を座標原点 (0, 0, 0) ではなく、骨盤関節 J[0]（以下 J_pelvis）を中心に適用する仕様にある。
- 姿勢変形後・ルート変換前の頂点を $v_{\text{posed}}$ とすると、世界座標とカメラ座標の頂点位置はそれぞれ次の式になる。

$$v_{\text{world}} = R_w (v_{\text{posed}} - J_{\text{pelvis}}) + J_{\text{pelvis}} + t_w$$

$$v_{\text{cam}} = R_c (v_{\text{posed}} - J_{\text{pelvis}}) + J_{\text{pelvis}} + t_c$$

- 両座標系で `body_pose` と `betas` は同じなので $v_{\text{posed}}$ を消去でき、世界座標からカメラ座標への外参 $(R_{w2c}, t_{w2c})$ は次の閉形式で求まる。

$$R_{w2c} = R_c R_w^\top, \qquad t_{w2c} = (I - R_{w2c}) J_{\text{pelvis}} + t_c - R_{w2c} t_w$$

- 単純な式 `t = t_c - R_w2c @ t_w` を使うと、補正項 `(I - R_w2c) @ J_pelvis` が抜け落ちる。
  - 正面視点（回転角が約 180°）では `(I - R_w2c)` の対角成分が約 2 になるため、実データ（233 フレーム）の検証で**最大 738 mm（約 74 cm）**の位置ずれが出ている。
  - 補正項を入れた閉形式なら最大誤差は 0.7 mm（残差は GVHMR の床接地・平滑化の後処理に由来）まで小さくなり、全頂点 SVD 法（0 mm）と実用上完全に一致する。
- 同じコメントで、SMPL（6,890 頂点）と SMPL-X（10,475 頂点）とでは骨盤関節 J_pelvis の Y 座標が**約 13.6 cm** 違うことも報告されている。
  - J_pelvis は、必ずレンダリングに使うモデルファイル（LHM++ なら `SMPLX_NEUTRAL.npz`）の `v_template`・`shapedirs`・`J_regressor[0]` から計算する。
  - 既存ビューアの棒人形が SMPL 基準で組まれている場合は、この 13.6 cm の上下のずれを意識して床接地を処理する。

### アバター作成時の betas と、動きの betas が違うときの扱い

- LHM++ の LHMPP-700M-PixelShuffle と LHMPP-700M-SMPLX-FREE は、入力画像から体型を予測する ShapeHead を持つ SMPLX-FREE 系である。
- 一方、GVHMR はクリップごとに独立して betas を推定するので、35 クリップの間で身長や体格がわずかに揺らぐ。
- LHM 系の推論パイプライン（例：`LHM/app.py`）のように、アニメーション時に動き側の betas を受け取る構造では、クリップごとに変わる betas をそのまま流すと、アバターがフレーム間・クリップ間で微妙に伸び縮みする恐れがある。
  - LHM++ の推論器の内部で、ShapeHead の出力と動き側の betas のどちらが優先されるかは実行時に要確認。
- 防ぐには、選手ごとに手前コートの鮮明なクリップ群から betas の中央値ベクトルを 1 本だけ計算し、すべての動きの JSON とブラウザ側の骨格定義で同じ固定 betas を使い回すのが最も安定する。

---

## 3. 放送映像（低解像度・ブレ・視点がばらばら）で品質を上げる工夫とモデル比較

### 35 クリップからの入力フレームの自動選定基準

35 クリップ（約 2,000 フレーム超）から低画質のフレームを大量に入れると、特徴が平均化されて細部が濁る。LHM++ 公式の Running Tips と、手元の YOLOv8-Pose・バウンディングボックスの情報を組み合わせ、次の 4 段階で各選手 4〜8 枚のベストフレームを自動抽出するのが実用的である（手元のメタデータを活かす一般的な画像処理の前処理設計）。

1. **解像度・全身が見えるか**
   - バウンディングボックスの高さが 300px 以上（手前コート中心。奥コートの 150px 級は除く）。
   - かつボックスが画面端から 10px 以上内側にある（頭頂や靴先が切れていない全身のフレーム）。
2. **キーポイントの信頼度・遮蔽**
   - YOLOv8-Pose の主要 17 関節（鼻・両肩・両肘・両手首・両腰・両膝・両足首）の信頼度の平均が 0.75 以上、かつ最小値が 0.5 以上。
   - 相手選手や審判のボックスと IoU > 0.05 で重なるフレームや、ネットの帯に胴体が重なるフレームは除く。
3. **モーションブラーの排除**
   - 人物のボックス内（特に両手首の周り 64×64px）の Laplacian 分散（`cv2.Laplacian(gray, cv2.CV_64F).var()`）を計算する。
   - 前後フレームとの手首キーポイントの移動量（px/frame）も計算する。
   - スマッシュ中のブレたフレームを落とし、サーブの構え・レシーブ待機・ラリー直後の静止〜低速のフレームを高く評価する。
4. **向きのばらつきとポーズの確保**
   - 左右の肩の X 座標の差（`x_R_shoulder - x_L_shoulder`）と鼻・耳の信頼度で、「正面・背面・左側面・右側面（＋斜め 4 方向）」に分類する。
   - 各分類でいちばんスコアの高い 1 枚ずつ、計 4〜8 枚を選ぶ。
   - さらに、「両手首の間の距離 ÷ ボックスの高さ」が最大級の「手足を広げた全身のフレーム」を必ず 1 枚含める。

### 前処理の効果と、逆効果になる落とし穴

**背景除去とラケットのマスク除外が、品質にいちばん直結する。**
- LHM++ は BiRefNet / rembg / 改変版 SAM 2 による前景抽出を前提にしている。観客やコートの白線が縁に残ると、背景の色がガウシアンに焼き付く。
- バドミントン映像で特に致命的なのがラケットの混入である。ラケットが前景マスクに入ったまま入力されると、SMPL-X の骨格にないラケットが「手首に張り付いた浮遊ガウシアンの塊」として再構成され、スイング時に大きく破綻する。
- SAM 2 で、人物のキーポイントを正のプロンプト、ラケット部分を負のプロンプトにして抜く（あるいは厳選した 4〜8 枚だけ手でラケット部分をマスクから削る）だけで、アバターはかなりきれいになる。

**超解像と顔補正は扱いに注意が要る。**
- 開発者 lingtengqiu は Issue #6 で「今の結果に最も大きく影響するのは入力画像の解像度だ」と述べている。300〜500px の人物の切り抜きを控えめに 2 倍（600〜1000px）に超解像するテストには価値がある。
- 逆効果の典型は、生成力の強い拡散モデル系のアップスケーラや、顔専用の復元モデル（GFPGAN / CodeFormer など）を 4〜8 枚に別々に掛けること。視点ごとに少しずつ違う顔立ちやユニフォーム柄が幻覚で作られ、多視点間の整合性が崩れて、3DGS が二重像になったり濁ったりしやすい。
- 今回は「本人に似せすぎる加工は不要で、全体の雰囲気が出れば十分」なので、顔の復元は使わない。まず「無加工の切り抜き」と「控えめな 2 倍超解像」を、1 秒台の推論で比較するのが合理的である。

**多視点生成で補う選択肢**
- 同じ Issue #6 で開発者は、多視点生成モデル（例：fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA や FLUX-2 系）で高品質な多視点を合成して LHM++ に入れると品質が上がるとコメントしている。
- 手元の 35 クリップには実物の正面・背面・側面があるので、実フレームを優先すればよい。
- 720p の王適嫻のクリップなどで鮮明な背面・側面がどうしても取れない場合に限り、ローカルか Colab で完結するオープン重みの多視点生成を補助として検討する余地がある。

### 単一画像版と多視点版の品質差

- LHM++ 論文（arXiv:2506.13766v2、2026-03-16 版）の本文アブレーション表（1v / 4v / 8v / 16v 別の PSNR / SSIM / LPIPS）は、今回の調査環境から全文にアクセスできなかった。正確な数値の差は論文本文の表で直接確認が必要（要確認）。
- 一次情報で確認できた事実：
  - LHM++ の公式の動的ベンチマークは、8 視点入力を標準構成にしている。
  - 推論時間は 1 視点（0.79 秒）から 8 視点（1.31 秒）で 0.52 秒しか増えない。
- バドミントン選手は正面と背面でユニフォームの配色・ロゴ・髪型が違う。正面 1 枚から背面を推測させる単一視点より、厳選した正面・背面・左右の 4〜8 枚を渡す多視点のほうが、360° 回したときの違和感を抑えやすい。
- ただし、8 枚にブレた画像や低解像度のフレームを無理に混ぜるくらいなら、鮮明な 1〜4 枚に絞ったほうがきれいに仕上がる。Colab で 1 枚 / 4 枚 / 8 枚を直接比べることを勧める。

### 2025〜2026 年の代替フィードフォワード型人体アバター生成モデル比較

LHM++ と同じ目的（単一または疎視点の画像 → SMPL-X で動かせる 3DGS 人体アバター）で候補になる、2025〜2026 年の主なモデル：

| モデル（年・発表） | 入力視点 | コード・重みの公開 | ライセンス（コード / 重み） | SMPL-X 駆動 | Colab での見込み・評価 |
|---|---|---|---|---|---|
| LHM++（2025/2026、Tongyi Lab） | 単一〜任意多視点（pose-free） | 公開済み（GitHub / ModelScope / HF） | Apache-2.0 / `LICENSE_WEIGHT` 要確認（Prior の 3 ファイルは Issue #12 で明確化待ち） | ○ | 最有力。VRAM 8 GB・1〜2 秒・標準 3DGS PLY 出力に対応 |
| LHM（ICCV 2025、Tongyi Lab） | 単一画像のみ | 公開済み（GitHub / HF / ModelScope） | コード・重みとも Apache-2.0（Issue #175 で明言。SMPL-X は別規約） | ○ | 堅実な次点。省メモリ版 14〜16 GB。重みのライセンスが明確で、1 枚入力で妥協できるなら導入しやすい |
| IDOL（CVPR 2025、yiyuzhuang/IDOL） | 単一画像のみ | 公開済み（GitHub、IDOL 約 1.4 GB + Sapiens 約 3.8 GB） | 詳細要確認（SMPL-X は別途 MPI 登録が必須） | ○ | 条件付きで可。推奨 VRAM 24 GB 以上で L4 ぎりぎり、T4 は厳しい。多視点に非対応 |
| HumanRAM（arXiv 2025-06、ZJU 3DV） | 単一・疎視点 | 公開状況は要確認（プロジェクトページ zju3dv.github.io/humanram/） | 要確認 | ○（SMPL-X の頂点に紐づいた 3DGS） | 論文上の評価は高いが、重みの公開と Colab で動くかは未確認 |
| HART（ICLR 2026 査読中） | 疎視点（3〜8 視点、非校正） | 公開状況は要確認 | 要確認 | ○（SMPL-X ＋ 着衣メッシュ ＋ 3DGS） | 着衣メッシュを同時に再構成できるのが魅力だが、実装が公開されているかは要確認 |
| DynaAvatar（CVPR 2026） / NeuAvatar（arXiv 2026-12） | 単一画像（＋動きの状態） | 最新研究のため公開状況は要確認 | 要確認 | ○ | ゆったりした揺れる服の動的シミュレーション向け。体に沿うバドミントンウェアには過剰で、重みも未確認 |
| 参考：Splattie（affromero/splattie） | 単一画像（体は LHM ベース） | 公開済み（GitHub ＋ npm ウィジェット） | Apache-2.0 / MIT（SMPL-X は MPI 規約） | ○（55 関節 LBS） | モデル単体ではなく、LHM ＋ Spark 2.0 によるブラウザ再生の**実装の参考例**としてとても有用 |

名前の混同に注意：2026 年 10 月に Speridlabs が公開した **Idol**（Apache-2.0、VRAM 7.2 GB、最大 100 万ガウシアン）は、汎用の 3D オブジェクト（静物）向けの単一画像 3DGS 生成モデルで、CVPR 2025 の人体アバターモデル yiyuzhuang/IDOL とはまったく別物である。SMPL-X のアニメーションには使えない。

---

## 4. ブラウザ（Three.js）でのリアルタイム再生設計と座標の統合

### Spark 2.x（最新 2.4.0）のスキニング API と Three.js の版の要件

World Labs が公開している Three.js 用の 3DGS レンダラ **Spark**（github.com/sparkjsdev/spark、WebGL2 ベース、MIT、最新 v2.4.0）は、公式のソースコードとドキュメント（sparkjs.dev/docs/splat-mesh/、/docs/system-design/、/docs/new-features-2.0/）で、正式なスキニング API を実装している。

- `@sparkjsdev/spark` からエクスポートされるもの：
  - `SplatSkinning`（`src/SplatSkinning.ts`）
  - `SplatSkinningOptions`
  - `SplatSkinningMode`（`DUAL_QUATERNION = "dual_quaternion"`、`LINEAR_BLEND = "linear_blend"`）
- `SplatMesh` の `skinning` プロパティ／オプションに `SplatSkinning` のインスタンスを渡すと、GPU 上の dyno シェーダグラフのパイプラインで各スプラットが骨格に沿って変形される。
- Spark 2.0 で追加された実験的な Linear Blend Skinning は、新しい covariance-based splats の上で動く（二次情報の worldlabs-mcp/SPARK_V2.md にも同じ趣旨の整理がある）。
- Spark の仕様上、スキニングでスプラットを回転させても、球面調和関数（SH）による視線方向で変わる色は回転しない。LHM++ の基本色（SH0）での描画なら実用上の支障は小さい。
- 公式リポジトリの利用サンプル：`examples/portal/index.html`、`examples/basic-xr/index.html`。
- **要確認**：今回の調査では `src/SplatSkinning.ts` の全文（ボーン行列を更新するメソッドのシグネチャ、ボーン数の上限、1 スプラットあたり影響を受けるボーンの最大数）を取得できなかった。SMPL-X の 55 関節（または体幹・四肢の主要 22 関節）を毎フレーム渡す具体的なメソッド呼び出しとボーン数の上限は、`src/SplatSkinning.ts` を直接確認する必要がある。
- 実装の有力な参考：**affromero/splattie**（`@afromero/splattie-widget`）。Spark 2.0 上で、LHM 由来の全身 3DGS アバターを 55 関節の SMPL-X LBS で 60fps で動かしているオープンソース実装。
  - 読み込むもの：`skeleton.json`（55 関節の names、parents、restPositions）と、`lbs_weights.json` / `.bin`（各ガウシアンの上位 4 本のボーンを uint16 のインデックスと float16 のウェイトで保持）。
  - 毎フレーム、軸角のポーズから SMPL-X の順運動学（FK）で 55 本のボーン変換を計算し、LBS 変形を適用している。
- `SplatSkinning` 側のボーン数制限や仕様が合わない場合でも、Spark 2.x の dyno シェーダグラフ（`objectModifier` / `worldModifier`）や splattie と同じ設計で、55 関節（手と顔を省くなら体幹・四肢の 22 関節）のボーン行列を毎フレーム GPU に送って動かせる。

**Three.js 0.160 との互換性**
- Spark 2.4.0 の `package.json` には `"peerDependencies": { "three": ">=0.180.0" }` と明記されている（2.0.0 時点でも `^0.180.0`、Issue #345）。公式 CDN の importmap の例も `three@0.180.0` を指定している。
- Three.js 0.160 のまま Spark 2.x を組み合わせるのは非互換のリスクが高く、勧められない。
- 単一 HTML 構成なら、importmap を `three@0.180.0` と `spark@2.4.0` に差し替えるのが最も簡単。既存のコート・シャトル・棒人形の描画コードが 0.180 でそのまま動くかは手元で要確認。

```html
<script type="importmap">
{
  "imports": {
    "three": "https://cdn.jsdelivr.net/npm/three@0.180.0/build/three.module.js",
    "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.180.0/examples/jsm/",
    "@sparkjsdev/spark": "https://sparkjs.dev/releases/spark/2.4.0/spark.module.js"
  }
}
</script>
```

### LHM++ の出力からスキニングウェイトを取り出す 2 つの方法

`to_gs_ply.py` が出力する標準 PLY にはスキニングウェイトが入っていない。ブラウザで動かすには、160,000 点分の上位 4 本のボーンのインデックスと重みを別ファイルで用意する。

- **方法 A（最も正確・推奨）：LHM++ の内部から直接書き出す**
  - LHM++ の `core/models/rendering/skinnings/smplx_voxel_skinning.py` に `query_voxel_skinning_weights(self, vs)` が定義されている。内部で `self.smplx_layer.lbs_weights` を参照し、各ガウシアンの 55 関節分の LBS ウェイトを取得している。
  - `to_gs_ply.py` で標準 T-pose を推論するときに、保存する PLY と同じ点の順序でこの LBS ウェイトを取り出し、上位 4 本のボーンを uint16 のインデックスと float16 のウェイトでバイナリ保存する。
  - こうすれば、LHM++ の推論パイプラインと完全に一致するスキニング変形をブラウザ上で再現できる。
- **方法 B（LHM++ を改造しない代替）：SMPL-X メッシュの頂点の最近傍（k-NN）から写す**
  - 標準 T-pose で書き出した PLY の各ガウシアンの座標について、同じ T-pose・同じ固定 betas で作った SMPL-X テンプレートメッシュ（10,475 頂点）から、`scipy.spatial.cKDTree` で k 近傍（例：k=3 で距離の逆数による加重平均）を探す。
  - その頂点の SMPL-X 公式の `lbs_weights (10475, 55)` を割り当てる。
  - バドミントンウェアのように体表に近いユニフォームなら、方法 B でも関節の破綻は小さく、実用的な品質になる。脇と股の境界だけ k=3〜5 で平滑化すると、折れ目が滑らかになる。

### ブラウザ再生 4 方式の比較とデータ量の見積もり

LHM++ のアバター 1 体は 160,000 点。手元の動画は 1 クリップ 50〜75 フレーム（25fps）× 35 クリップ（最大 2,625 フレーム）。

下の見積もりは次の 1 点あたりのサイズに基づく試算：
- 標準 3DGS PLY（SH0）：位置 3 ＋ 法線 3 ＋ DC 色 3 ＋ 不透明度 1 ＋ スケール 3 ＋ 回転 4 ＝ 17 × float32 ＝ 68 B/点。
- SH3：さらに f_rest 45 × float32 を加えて 248 B/点。
- Spark 2.0 ExtSplats：32 B/点。
- 上位 4 本の LBS ウェイト：uint16×4 ＋ float16×4 ＝ 16 B/点。

| 再生方式 | 画質・自由視点 | データ量の見積もり（1 クリップ 75f / 全 35 本） | 既存 3D ビューアとの統合・実装の難しさ | 総合評価 |
|---|---|---|---|---|
| (a) Colab で動画にレンダリング → 動画を再生 | 画質は最高（Neural Renderer を使える）／自由視点は不可 | MP4 1 本で数百 KB〜2 MB／全 35 本で数十 MB | 2D の動画枠かビルボード表示だけ。コート・シャトルとの 3D の奥行き合成はできない。実装は最も簡単 | 第 1 段階の品質確認に最適 |
| (b) フレームごとの PLY を連番で読み込む | 画質は中〜高（純粋な 3DGS）／自由視点は可 | SH0 PLY：1 フレーム約 10.9 MB → 1 本（75f）約 816 MB／35 本で約 28.6 GB。SH3：1 フレーム約 39.7 MB → 1 本約 2.98 GB。ExtSplats：1 本約 384 MB | 毎フレーム数 MB〜数十 MB の読み込み・解析・GPU 転送がボトルネックになり、25fps の連続再生は非現実的。静止画の確認に限られる | 不向き（容量・帯域が大きすぎる） |
| (c) Spark 2.x の LBS / DQ でリアルタイムに動かす | 画質は中〜高（純粋な 3DGS）／自由視点・60fps が可能 | 選手 1 人につき標準姿勢のファイル 1 つ（SH0 PLY 約 10.9 MB、`.spz` 圧縮なら約 1〜2 MB）＋ LBS ウェイト（160K × 16 B ＝ 2.56 MB）＋ 動きの JSON/バイナリ（1 本約 0.1〜0.3 MB）→ 2 選手・全 35 本の合計でも 30 MB 前後 | WebGL2 でコート・シャトルと奥行き合成できる。Three.js 0.180.0 への更新と `SplatSkinning` / dyno の実装が必要 | 最終構成の本命（推奨） |
| (d) 3DGS をメッシュ化して SkinnedMesh にする | 画質は低〜中（メッシュ抽出・テクスチャの焼き込みで劣化しやすい）／自由視点は可 | GLB 1 選手で数 MB〜十数 MB ＋ 動きのデータ数 MB | Three.js 0.160 のまま動き、影も落とせる。ただし LHM++ はメッシュ書き出しに対応していないので、別の変換パイプラインが要る | Spark を入れたくない場合の最後の手段 |

### 既存の 3D ビューア（y-up・メートル・床 y=0）との座標合わせ

既存の 3D ビューア（コート・シャトル軌道・棒人形）と同じシーンにアバターを重ねるときは、次の 3 ステップで座標を揃える。

1. **座標系を合わせる**
   - GVHMR の `smpl_params_global` は Three.js と同じ Y-up・メートル単位。
   - カメラ基準の `smpl_params_incam` や OpenCV 座標系（+X 右、+Y 下、+Z 奥）を Three.js（+X 右、+Y 上、+Z 手前）に変換する場合は、X 軸まわりに 180° 回す（回転行列 `diag(1, -1, -1)` で Y と Z を反転）。
2. **棒人形と一致させ、SMPL / SMPL-X の骨盤のずれを確認する**
   - 既存ビューアの棒人形がすでに GVHMR の `smpl_params_global` を基にコート上に置かれているなら、棒人形に掛けている「GVHMR 世界座標 → コート座標の剛体変換（Y 軸まわりのヨー回転 ＋ XZ の平行移動）」を、そのまま `SplatMesh` の親 `THREE.Group` に適用すれば、向きと軌跡が一致する。
   - 棒人形が SMPL 基準でアバターが SMPL-X 基準の場合、Y 方向に約 13.6 cm の骨盤の位置の差が出るので、次の床接地で吸収する。
3. **床 y=0 に正確に接地させる**
   - クリップ全体で、SMPL-X の左右の足先・足首の関節（または足裏の頂点）の Y 座標の最小値 `y_min` を求める。
   - 全フレームのルートの並進に一定のオフセット `Δy = -y_min` を足せば、浮き沈みなくコートの床 y=0 に接地させられる。

---

## 5. 権利・ライセンスと私的利用の整理

個人で完全に非公開・非商用（ローカルと自分専用の Google Colab の中で完結し、外部の公開サーバーへのアップロードも第三者との共有もしない）という前提での、各コンポーネントのライセンス状況：

| コンポーネント | ライセンス | 個人の非公開・非商用利用での注意点 |
|---|---|---|
| LHM++ のコード | Apache-2.0 | 問題なし |
| LHM++ の重み・Prior | `LICENSE_WEIGHT`・`LICENSE_NVIDIA`（本文は要確認）。Prior 内の 3 ファイルは Issue #12 で明確化待ち | 実行前に `LICENSE_WEIGHT` の原文を確認する。ライセンスの明確さを最優先するなら、重みも Apache-2.0 と開発者が明言している前身の LHM（Issue #175）が代わりの候補 |
| SMPL-X モデル | MPI の非商用研究ライセンス（登録制） | 非商用・非公開の利用は原則として適合。smpl-x.is.tue.mpg.de での利用者登録と規約への同意を正規に済ませておく |
| GVHMR | 非商用ライセンス（前提として確認済み） | 個人の非商用利用なら問題なし |
| Spark 2.x / Three.js | MIT | 問題なし |
| 前処理（SAM 2 / BiRefNet / rembg など） | Apache-2.0 / MIT などのオープンライセンス（ツール・重みごとに要確認） | 個人の非商用利用なら支障なし。超解像モデルを追加する場合は、その重みのライセンスをそのつど確認する |

**放送映像を私的に入力とすることの補足（日本の著作権法 30 条・30 条の 4）**
- 前回整理済みなので、新しい論点だけ簡潔に補足する。
- 今回は「放送映像から選手の外見を再現した 3D アバターを作り、最終的に自分がビューアで見て楽しむ」用途である。著作物の表現を享受する目的がある場合は 30 条の 4（非享受利用・情報解析）の適用外になり得るので、30 条（私的使用のための複製）の枠組みを主軸に整理するほうが実態に合っている。
- 技術的保護手段（暗号化・コピーガードなど）を回避して入手した映像でないことを確認しておく。
- 実在の著名選手（林丹・王適嫻）の肖像権・パブリシティ権の観点からも、予定どおり完全非公開（SNS へのスクリーンショット・動画の投稿や、GitHub Pages などでのデモ公開を一切しない）の運用を徹底するのが、最も確実なリスク管理になる。

---

## 付録：調査に使ったプロンプト（要約）

- 目的：放送映像の選手から、フィードフォワード型の人体再構成モデルで「SMPL-X で動かせる 3DGS アバター」を作り、GVHMR の SMPL-X パラメータで自作ビューア上で再生する。個人・非公開・非商用。
- 手元の素材：
  - `hmr4d_results.pt`（`smpl_params_global` / `smpl_params_incam`、`K_fullimg`、25fps、1 クリップ 50〜75 フレーム）。
  - 35 クリップ（林丹は 1080p、王適嫻は 720p、固定の放送カメラ、身長 150〜500px）。
  - YOLOv8-Pose のバウンディングボックスとキーポイント。
  - Three.js 0.160 の単一 HTML ビューア。
  - Colab L4 / T4 と Apple Silicon の Mac。
- 調べた項目：
  1. LHM++ の実行手順（環境・重み・ライセンス・入出力・スキニングウェイト）
  2. 自分の SMPL-X で動かす方法（形式・GVHMR からの変換・Issue #30・betas）
  3. 放送映像での品質向上（フレーム選定・前処理・単一 vs 多視点・代替モデル）
  4. ブラウザでの再生（Spark の LBS API、ウェイトの取り出し、再生 4 方式の比較、座標合わせ）
  5. 権利・ライセンス
- 除外：有料サービス、外部の公開サーバーへのアップロードが必要な方法、多視点同期カメラやスマホでの近接スキャンが必須の手法。
