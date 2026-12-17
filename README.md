# badminton-analysis

王適嫻（Wang Shixian）・林丹（Lin Dan）・安洗瑩（An Se-young）の競技データ・一次資料・試合映像を体系的に収集・解析し、最終的に **3D試合シミュレーション（デジタルツイン）** レベルの理解と再現を目指すプロジェクトリポジトリです。

## 4層アーキテクチャ

1. **Layer 1: 知識・戦績コーパス (`players/`, `pipelines/corpus/`)**
   - 時代・スタイル区分（`era_parameters_prior.json`）、戦術プレイブック（`tactical_playbook.md`）、構造化ナレッジベース（`knowledge_base.jsonl`）、代表試合カタログ（`match_catalog.csv`、固定カメラ高画質優先）、および字幕一括取得・知見抽出パイプライン。
2. **Layer 2: 2D→3D物理・骨格抽出 (`pipelines/cv/`)**
   - 映像取得・品質フィルタ、ラリー自動分割、コート Homography、TrackNetV3/V4（シャトル2D追跡＋補完）、MonoTrack/Adapted-HitNet（打点検出・3D軌道復元）、GVHMR（世界座標 SMPL 3D骨格復元）、自動 QA 異常検知、およびブラウザ QA レビューツール（`pipelines/cv/qa_viewer/index.html`）。
3. **Layer 3: 戦術・意思決定モデル (`pipelines/tactics/`, `docs/schema/`)**
   - ShuttleSet 互換の 3D 拡張1打単位スキーマ（`shuttleset_3d_schema.json`）、ShuttleSet 変換 CLI（`convert_shuttleset.py`）、時代別ベイズ事後パラメータ推定（`fit_era_posteriors.py`）、CoachAI+ 系の模倣学習＋KL正則化時代適応（`train_policy_bc.py`）、およびマッチアップ検証（`matchup_benchmark.py`）。
4. **Layer 4: 3D試合シミュレーション (`sim/`)**
   - 3Dシャトル空力物理（`shuttle_aerodynamics.py`）＋選手移動到達限界＋時代別方策・BC方策チェックポイント連携（`rally_simulator.py`）＋ Stage-2 SMPL-24 骨格モーションマッチング（`smpl_motion_library.py` / `--attach-skeleton`）＋ Three.js / WebGL 3Dリプレイビューワ（`sim/viewer/index.html`）。

## Quick Start

別の PC で作業を続けるときは [docs/new_machine_setup.md](docs/new_machine_setup.md) を参照してください。

Python 3.11 以上を推奨します。`sim/`・`pipelines/`・`scripts/` の CLI スクリプト群は Python 標準ライブラリのみで動作します（動画取得時は `yt-dlp` / `ffmpeg`、Colab GPU 推論時は `pipelines/cv/requirements.txt`、PyTorch 学習時は `torch` を任意利用）。

### 0. リポジトリ全体 End-to-End スモークテスト

全4層（空力物理・ShuttleSet変換・BC方策学習・Stage-2骨格付き3D試合シミュレーション・スキーマ検証・時代事後推定・ラリー分割・SMPL-24骨格セルフテスト・JSON/JSONL整合性）を一括検証できます。

```bash
python3 scripts/run_e2e_smoke.py
```

### 1. 3D リプレイビューワ / QA ビューワのプレビュー

ローカル HTTP サーバを起動してブラウザでビューワを開きます。`sim/viewer/index.html` では内蔵デモや Stage-1 / Stage-2（SMPL-24 骨格付き）リプレイ JSON を再生でき、`pipelines/cv/qa_viewer/index.html` では QA 異常キューの確認・ラベル修正ができます。

```bash
python3 -m http.server 8000
# 3D リプレイビューワ: http://localhost:8000/sim/viewer/index.html
# CV QA ビューワ:      http://localhost:8000/pipelines/cv/qa_viewer/index.html
```

### 2. 戦術方策学習・事後推定・Stage-2 SMPL-24 骨格付き 3D 試合シミュレーション

模倣学習（`train_policy_bc.py`）で時代条件付き方策チェックポイント `policy_checkpoint.json` を生成し、`rally_simulator.py` に `--policy-checkpoint` と `--attach-skeleton` を渡すことで、**1コマンドで Stage-2 SMPL-24 骨格（`skeleton_a` / `skeleton_b`）付きリプレイ JSON** を生成できます。

```bash
# 空力物理モデル & SMPL-24 モーションライブラリのセルフテスト
python3 sim/physics/shuttle_aerodynamics.py
python3 sim/motion/smpl_motion_library.py --self-test

# 時代別方策の模倣学習（BC + KL正則化）& ベイズ事後パラメータ推定の合成テスト
python3 pipelines/tactics/train_policy_bc.py --synthetic-test
python3 pipelines/tactics/fit_era_posteriors.py --synthetic-test

# 学習済み方策チェックポイント生成（実データ入力例）
python3 pipelines/tactics/train_policy_bc.py \
  --input data/processed/shuttleset_public_2d.jsonl \
  --out /tmp/policy_checkpoint.json \
  --backend auto

# Stage-2 SMPL-24 骨格付き 3D 試合シミュレーションの実行（例: 21点マッチ）
python3 -m sim.engine.rally_simulator \
  --player-a lin_dan_2012 \
  --player-b wang_shixian_2014 \
  --points 21 \
  --policy-checkpoint /tmp/policy_checkpoint.json \
  --policy-weight 0.5 \
  --attach-skeleton \
  --seed 42 \
  --out /tmp/match_replay_stage2.json

# ShuttleSet-3D レコードを抽出してスキーマ検証
python3 -c "import json; d = json.load(open('/tmp/match_replay_stage2.json', encoding='utf-8')); json.dump(d['shuttleset_3d_records'], open('/tmp/match_records.json', 'w', encoding='utf-8'), ensure_ascii=False)"
python3 pipelines/cv/scripts/validate_shuttleset_3d.py --input /tmp/match_records.json
```

※ `--policy-checkpoint` を省略した場合は組み込みの時代別ヒューリスティック方策で動作します。また既存の Stage-1 リプレイ JSON に後から骨格を付与する場合は `python3 sim/motion/smpl_motion_library.py --attach-to-replay <replay.json> --out <replay_skeleton.json>` を使用できます。

### 3. 自宅回線からの字幕・メタデータ一括取得＆構造化抽出

YouTube / Bilibili のレート制限・ボット判定を回避するため、字幕とメタデータの収集は自宅回線から `yt-dlp` ベース（再開可能な状態管理・ランダムジッタ付き）で実行します。

```bash
# 取得ジョブの事前確認（--dry-run）
python3 pipelines/corpus/fetch_subtitles_and_meta.py \
  --catalog players/lin_dan/match_catalog.csv \
  --platforms youtube,bilibili \
  --sub-langs ja,zh-Hans,zh-Hant,en \
  --dry-run

# 本実行（出力先: data/corpus/raw、中断しても再実行でレジューム可能）
python3 pipelines/corpus/fetch_subtitles_and_meta.py \
  --catalog players/lin_dan/match_catalog.csv \
  --catalog players/wang_shixian/match_catalog.csv \
  --output-dir data/corpus/raw

# 取得済み字幕・要旨から構造化知見を抽出（--dry-run でプロンプト確認、本実行時は GEMINI_API_KEY 等を設定）
python3 pipelines/corpus/extract_structured_insights.py \
  --input data/corpus/raw \
  --player-hint lin_dan \
  --era-hint lin_dan_2012 \
  --output data/corpus/insights_lin_dan.jsonl \
  --dry-run

# 抽出候補を検証・根拠照合（evidence_quote が字幕原文に逐語で含まれるか）・重複排除して knowledge_base.jsonl へマージ
python3 pipelines/corpus/prepare_extraction_inputs.py --raw-root data/corpus/raw --out-dir data/corpus/clean
python3 pipelines/corpus/merge_knowledge_base.py \
  --candidates data/corpus/insights_lin_dan.jsonl \
  --source-root data/corpus/raw --source-root players \
  --report data/corpus/merge_report.json          # --dry-run で書き込みなし / --validate-only で既存KB検証のみ
```

- YouTube の自動字幕は既定で **元言語 ASR トラック（`*-orig`）のみ**を取得します（`--auto-subs original`）。`ja` / `zh-Hans` の自動翻訳トラックを要求すると timedtext が HTTP 429 を返し、元言語トラックまで取得できなくなるためです。429 に当たったジョブは `failed` として記録されるので `--retry-failed` で再取得してください。
- Bilibili は Cookie なしの `yt-dlp` 検索が HTTP 412 で失敗することがあります。中国語解説の本文は次の手順で取得します（`pipelines/corpus/bilibili_audio_whisper.py`）。
  1. **一覧・メタ情報はログイン済み Chrome のページ内で取得**: 検索結果／スペースページの `a[href*="/video/BV"]` から BV ID を集め、bilibili.com のタブで `fetch('https://api.bilibili.com/x/web-interface/view?bvid=…', {credentials:'include'})`（0.3 秒間隔）。この Mac から `view` や検索 API を直接呼ぶとリスク制御で 412 / -352 になる。結果を `work/corpus/bilibili/meta.jsonl` に保存。
  2. **音声は Mac から直接**: `x/player/playurl?…&fnval=4048`（Referer = 動画 URL）→ CDN へは必ず `Range: bytes=N-` を付けて GET（無いと 567/403）。
  3. **mlx-whisper で文字起こし**（`mlx-community/whisper-large-v3-turbo`, zh, 約 14 倍速）→ `transcripts/<id>.txt`（1 セグメント 1 行・逐語照合の原文）＋ `.info.json`（出典）。
  ```bash
  python3 pipelines/corpus/bilibili_audio_whisper.py download   --meta work/corpus/bilibili/meta.jsonl --out work/corpus/bilibili
  python3 pipelines/corpus/bilibili_audio_whisper.py transcribe --meta work/corpus/bilibili/meta.jsonl --out work/corpus/bilibili
  ```

### 4. Colab 1試合 E2E パイロット

`pipelines/cv/notebooks/e2e_single_match_pilot.ipynb` を Google Colab（T4 / L4 GPU ランタイム推奨）で開き、セルを上から実行することで、1試合分の映像取得・ラリー分割・2D/3D 追跡・ShuttleSet-3D 変換・QA 検証までを一貫して試行できます。

ローカル環境でラリー分割のロジックを単体確認する場合は、合成データテストを利用できます。

```bash
python3 pipelines/cv/scripts/rally_segmenter.py --synthetic-test --out /tmp/rallies.json
```

#### 推奨フロー: ローカルでラリー単位クリップを作成 → Drive 経由で Colab（`PILOT_MODE="colab_bundle"`）

放送映像はサイド・低角・俯瞰・リプレイなど複数カメラが混在します。3D 復元に使える主カメラ（後方高位置の固定画角）だけを切り出して Colab に渡します（大容量ファイルは `work/` 配下、Git 管理外）。

```bash
# 1) 取得 + ffprobe 品質検証（H.264 指定で OpenCV / Colab 互換）
#    重複フレーム検査つき（要 numpy）: 25fps 放送を 30fps に水増しした動画（6 フレームに 1 回同じ画）は
#    filter_reasons に repeated_frames(...) が付き不合格。25fps に戻してから 2) へ進む（ARCHITECTURE.md ステージ 1）
python3 pipelines/cv/scripts/ingest_and_filter.py --catalog pipelines/cv/pilot_ingest_catalog.csv \
  --output-dir work/raw_videos --manifest work/raw_videos/manifest.json --vcodec-prefix avc1

# 2) 主カメラ画角のみのラリー区間抽出（要 opencv-python-headless）
python3 pipelines/cv/scripts/rally_segmenter.py --video work/raw_videos/LD_2012_OG_F.mp4 --match-id LD_2012_OG_F \
  --sample-fps 5 --main-view-only --adaptive-activity-factor 0.6 \
  --signals-cache work/rallies/LD_2012_OG_F_signals.json --output work/rallies/LD_2012_OG_F_rallies.json

# 3) ラリー単位クリップ + manifest + contact sheet（preview/contact_sheet.jpg を目視し、リプレイ等は --exclude）
python3 pipelines/cv/scripts/build_colab_bundle.py --video work/raw_videos/LD_2012_OG_F.mp4 \
  --rallies work/rallies/LD_2012_OG_F_rallies.json --ingest-manifest work/raw_videos/manifest.json \
  --player lin_dan --era lin_dan_2012 --out-dir work/colab_bundle/LD_2012_OG_F
```

**Colab CLI（推奨・ノートブック不要）**: `~/.local/bin/colab`（認証済み）で Mac から直接 GPU を使う。TrackNetV3 と YOLOv8-Pose を一括実行し、結果を Mac に逐次回収する（`pipelines/cv/colab/tracknet_players_colab.py`）。

```bash
colab new -s badminton-tn --gpu L4
# work/{colab_bundle,calib}+scripts を COPYFILE_DISABLE=1 tar → split -b 60m → upload → リモートで結合・sha1 照合・展開
colab exec -s badminton-tn -f pipelines/cv/colab/tracknet_players_colab.py \
  --env WORK=/content/ba --env MATCHES=LD_2012_OG_F,WSX-2014-AE-F --env TN_PAR=3 --timeout 0
# 実行中は colab ls / colab download で out/<match>/{tracknet,players}/ を数分おきに Mac へ回収
# 長いクリップは TN_PAR=3 だと GPU メモリ不足で落ちる → 最後に TN_PAR=1 で再実行して欠けを埋める
colab stop -s badminton-tn
```

- `colab exec` は同じカーネル上で直列実行される（2 本目の exec は待たされる）。並列化はスクリプト内で行う。
- クライアント接続が切れた VM は回収され `/content` が消える。成果物は必ず逐次回収する。
- 実績（2026-12-14）: 174 クリップの TrackNetV3 + YOLOv8-Pose で約 2 時間・約 8 compute units（L4 2.7 CU/h）。

ノートブックで回す場合は、、ノートブックで `PILOT_MODE = "colab_bundle"`・`PILOT_MATCH_ID` を設定して上から実行すると、TrackNetV3（＋任意で GVHMR）の結果が `MyDrive/badminton-analysis/colab_outputs/<match_id>/` に保存されます。Stage 4（2D→3D 復元）以降は現状テンプレート実装のため、このモードではスキップされます。

#### Stage 4: 実データ 2D→3D 復元（ローカル Mac / GPU 不要）

Colab から戻った TrackNetV3 の CSV（`colab_outputs/<match_id>/tracknet/*.csv`）を `work/colab_outputs/<match_id>/` に置いて実行します（要 `opencv-python`, `scipy`, `ultralytics`）。

**ワンコマンド（推奨）**: 校正（未作成時のみ）→ 選手検出（未処理クリップのみ）→ 3D 復元 → スキーマ検証 → QA キューまで一括・再開可能。

```bash
python3 pipelines/cv/scripts/run_stage4_match.py --match-id LD_2012_OG_F --workers 8
python3 pipelines/cv/scripts/run_stage4_match.py --match-id WSX-2014-AE-F --workers 8
# -> work/stage4/<match_id>/out/{shuttleset_3d.jsonl, qa_queue.json, replay_<match_id>.json, stage4_run_summary.json}
```

個別ステップ:

```bash
# 1) 試合ごとに 1 回: カメラ校正（手動ランドマーク 8 点 → 白線で精密化）＋確認用オーバーレイ
python3 pipelines/cv/scripts/court_calibration.py --video work/colab_bundle/LD_2012_OG_F/clips/rally_0001.mp4 --frame 0 \
  --points pipelines/cv/calib/LD_2012_OG_F.json --refine-lines \
  --out work/calib/LD_2012_OG_F_calib.json --overlay work/qa_court_calib_LD_2012_OG_F.png

# 2) 選手検出（YOLOv8-Pose, Apple MPS / CUDA）＋主カメラ画角スコア
python3 pipelines/cv/scripts/detect_players_yolo.py --bundle work/colab_bundle/LD_2012_OG_F \
  --calib work/calib/LD_2012_OG_F_calib.json --out-dir work/stage4/LD_2012_OG_F/players

# 3) 打点検出＋空力 ODE フィット → ShuttleSet-3D / QA 入力 / ビューワ用リプレイ
python3 pipelines/cv/scripts/reconstruct_3d_from_tracknet.py --bundle work/colab_bundle/LD_2012_OG_F \
  --tracknet-dir work/colab_outputs/LD_2012_OG_F/tracknet --calib work/calib/LD_2012_OG_F_calib.json \
  --players-dir work/stage4/LD_2012_OG_F/players --match-config pipelines/cv/calib/LD_2012_OG_F.json \
  --out-dir work/stage4/LD_2012_OG_F/out --overlays
python3 pipelines/cv/scripts/reconstruct_3d_from_tracknet.py --self-test   # 合成ラリーの往復検証

# 4) 検証と QA キュー
python3 pipelines/cv/scripts/validate_shuttleset_3d.py --input work/stage4/LD_2012_OG_F/out/shuttleset_3d.jsonl --schema docs/schema/shuttleset_3d_schema.json
python3 pipelines/cv/scripts/qa_anomaly_flagger.py --input work/stage4/LD_2012_OG_F/out/rally_outputs \
  --output-json work/stage4/LD_2012_OG_F/out/qa_queue.json --top-percent 5.0 --include-all-in-json
```

3D 再生は `python3 -m http.server 8000` の上で `http://localhost:8000/sim/viewer/index.html?replay=/work/stage4/LD_2012_OG_F/out/replay_LD_2012_OG_F.json` を開きます。

#### Clip Studio（試合動画の分析用クリップビューワー）

Stage 4 の出力から、ショット単位・ラリー単位の「仮想プレイリスト」を作ります。動画は複製せず、元の試合 MP4 と `start_sec`〜`end_sec` の区間だけを持ちます。これを `sim/viewer/clip_studio.html` で次のように使えます。

- 絞り込み：スマッシュ集、カット集、ベストラリー集、フェイント集など
- 連続再生
- 0.1〜1.0 倍のスロー、コマ送り、インパクトへのジャンプ、A–B ループ
- タグ・★・メモの付与と、手動でのクリップ登録

```bash
python3 pipelines/cv/scripts/build_clip_index.py        # -> work/clip_studio/clip_index.json（--pre/--post で打点前後の秒数）
python3 scripts/serve_viewer.py                         # 127.0.0.1:8778（Range 対応・注釈 API）
# http://127.0.0.1:8778/sim/viewer/clip_studio.html  （?preset=smash|cut|best|feint&player=lin_dan 等）
```

`scripts/serve_viewer.py` の動作は次のとおりです。

- 長い MP4 を途中から読み込めるよう、HTTP `Range`（206）に対応しています。
- タグ・★評価・メモ・手動クリップは `work/clip_studio/annotations.json` だけに保存します。同じオリジンからの JSON しか受け付けず、`work/clip_studio/` の外には書き込みません。
- API が使えない環境（`http.server` など）では、ブラウザ内に保存します。エクスポート／インポートで受け渡してください。
- `--work DIR` を付けると、`/work/...`（試合動画・Stage 4 の出力・クリップ索引）を `DIR` から読み、注釈も `DIR/clip_studio/` に保存します。作業データをファイルサーバーに置き、SMB 共有をマウントして使うときの形です（例：`python3 scripts/serve_viewer.py --work /Volumes/badminton/work`）。共有がマウントされていなければ起動時に止まります。
- `scripts/clip_studio.sh` は、共有のマウント（未接続なら `CLIP_STUDIO_SMB` をマウント。パスワードはキーチェーン）→ ビューアの起動 → ページを開く、までを 1 回で行います。`stop`・`status` もあります。共有の URL などは git に入れない `.clip_studio.env`（リポジトリ直下）に書きます。

**コレクションは「重なりなし・漏れなし」（MECE）です。**

ショットは、14 種類あるコレクションのちょうど 1 つに入ります。

| 球種 | コレクション |
| --- | --- |
| サーブ | ショート／ロング |
| スマッシュ | ジャンピング／ジャンプなし |
| カット／ドロップ | カット／ドロップ |
| クリア | クリア（1 つ） |
| ヘアピン／ネット | ヘアピン／押し込み |
| ショートレシーブ | ショートレシーブ |
| ロブ | ネット前から／強打を返す／その他 |
| その他 | ドライブ・不明（それぞれ 1 つ） |

ラリーは、長さ（時間）で次の 3 つに分けます。打球は約 1 秒に 1 本なので、5 秒は約 4 打、11 秒は約 10 打にあたります。

- 短い：5 秒以下
- 中くらい：5〜11 秒
- 長い：11 秒超

打数で分けないのは、Stage 4 が長いラリーの途中の打球を多く取りこぼしているためです（例：18 秒のラリーで検出は 2 打）。

これとは別に、ショットには次の「切り口」も付きます。どの切り口でも、各ショットは必ずどれか 1 つの値に入ります。

- 打者の位置
- 打点の高さ
- 打った側（フォア／バック、利き手を考慮）
- コース（ストレート／中間／クロス）
- ラリー内の局面
- 受けた球

ビューワーには次の機能があります。

- 「パターン表」：コレクション × 切り口の件数を表で見て、セルをクリックするとその組み合わせを連続再生します。
- 「✓ 確認済みにする」：見終えた組み合わせに印を付け、`annotations.json` の `reviewed` に保存します。
- `x` キー：見ている球に「分類ミス」タグを付けます。

Stage 4 の球種は、シャトルの動きだけから判定しています。そのため「ドロップ」に、ネット前の球や強打への短い返球も混ざります。インデックスでは短い返球を次の 3 つに分け直します。

| 分類 | 判定の材料 |
| --- | --- |
| カット／ドロップ | 中盤〜後方の高い打点 |
| ヘアピン／ネット | 打者がネット際にいる、またはネットショットへの返球 |
| ショートレシーブ／ブロック | スマッシュや速くて平らな球への短い返球 |

判定には次の 4 つを使います。

- 打者の重心とネットとの距離
- 打点の高さと、ネットからの距離
- 落下点
- 直前の相手の球（球種・初速・角度）

加えて、次の 2 つも Stage 4 の分類から修正します。

- **見落とされたサーブ**：ラリー最初の球で、打者が打つ前の 0.6 秒ほぼ動かず、打点が低く（1.4 m 以下）上向きの球は、Stage 4 がサーブと判定していなくてもサーブに分類します。
- **ロブ**：頂点が 3.5 m 以上で、1.3 秒以上飛ぶ上向きの球は、ロブ（後方から打った場合はクリア）に分類します。
- **クリア**：Stage 4 は「打点 1.9 m 以上で、落下点がネットから 4.3 m 以上」の球をクリアとしています。このうち打ち出しが平ら〜下向き（3° 未満）の球は、高い打点からのドライブ（下向きで 250 km/h 以上ならスマッシュ）に移します。
- **プッシュは使いません**：Stage 4 の「プッシュ」は低い打点の平らな球の総称で、ネット前のプッシュではありません。ドライブ／ネット／ロブに振り分けます。ネット前から押し込む球は「ネット前の押し込み」にあたります。
- **ドライブとカットは、受けた球で見分けます**：高い球（ロブ・クリア）を頭上から平ら〜下向きに打った球は、カット／ドロップ（下向きで 250 km/h 以上ならスマッシュ）にします。相手のドライブを中盤で頭の高さで返した球は、ドライブにします。
- **ハイクリアとアタッククリアは分けません**：この 2 試合のクリアは、次の球までの時間が 0.7〜1.6 秒の一つの山に集まっていて、守りの高いクリアだけのまとまりが見られなかったためです。

ショートレシーブとヘアピンについては、打った直後 0.9 秒の相手の動きでも確かめます（Stage 4 の選手トラッキングを使用）。

- **ショートレシーブ**：相手が 0.3 m 以上前に出たものに限ります。前に出なければドライブの打ち合い、後ろへ 0.4 m 以上下がれば長い返球（ロブ／ドライブ）に分類します。
- **ヘアピン／ネット**：相手が後ろへ 0.4 m 以上下がった上向きの球は、ネット前からのロブにします。
- **「強打」の範囲**：スマッシュと、速くて平らなドライブ・プッシュだけを強打とみなします。速いクリアやドロップへの返球は、カット（後方の高い打点）かネットとして扱います。

Stage 4 の元の判定は `stroke_group_stage4` に残し、分け直した理由は `refine_reason` に書きます。しきい値はスクリプト内の `REFINE` で調整でき、`--no-refine` を付けると Stage 4 の分類のまま出力します。

Stage 4 で解析していない動画（例：`WSX-2015-JO-SF`）にも、全編を開いて手動でクリップを登録できます。`--manual-clips work/clip_studio/annotations.json` を付けると、手動クリップをインデックスに取り込みます。

### 5. QA 異常検知・レビューフロー

CV パイプライン出力（1ラリー単位の JSON または集約 JSON）に対し、空力残差・欠損率・非物理的速度ジャンプ・骨格信頼度から異常スコアを算出し、上位 N% を人手レビュー用キューとして出力します。出力したキューは `pipelines/cv/qa_viewer/index.html` で視覚的にレビューできます。

```bash
# 異常スコア上位 5% をレビューキューとして JSON / CSV 出力
python3 pipelines/cv/scripts/qa_anomaly_flagger.py \
  --input <per_rally_json_or_dir> \
  --output-json /tmp/qa_queue.json \
  --output-csv /tmp/qa_queue.csv \
  --top-percent 5.0

# ShuttleSet-3D スキーマ整合性チェックとレポート出力
python3 pipelines/cv/scripts/validate_shuttleset_3d.py \
  --input <shuttleset_3d_records.json> \
  --report-json /tmp/validation_report.json
```

## ディレクトリ構成

```text
badminton-analysis/
├── README.md
├── docs/
│   ├── public_datasets_inventory.md           # 公開データセット棚卸し（ShuttleSet / TrackNet 等）
│   ├── roadmap.md                             # プロジェクト全体ロードマップ
│   ├── gaussian_avatar_lhmpp_guide.md         # 3DGSアバター（LHM++ × GVHMR × Spark）調査ガイド（手順1〜6は検証済み）
│   ├── new_machine_setup.md                   # 別PCで作業を続ける手順（clone・work/ 復元・環境構築）
│   └── schema/
│       └── shuttleset_3d_schema.json          # ShuttleSet-3D JSON Schema
├── players/
│   ├── an_seyoung/
│   │   ├── era_parameters_prior.json          # 安洗瑩：時代別方策パラメータ事前分布（2024/2026、literature_anchors に出典つき数値）
│   │   ├── knowledge_base.jsonl               # 安洗瑩：構造化戦術・技術ナレッジベース（JSONL）
│   │   ├── literature_and_sources.md          # 論文・記事・映像ソース（確認日と食い違いの注記つき）
│   │   ├── match_catalog.csv                  # 解析用公式フルマッチ 6 試合
│   │   ├── profile.md                         # 選手・時代別技術プロファイル（王適嫻との比較軸）
│   │   └── tactical_playbook.md               # 安洗瑩：戦術プレイブック
│   ├── lin_dan/
│   │   ├── era_parameters_prior.json          # 林丹：時代別方策パラメータ事前分布（2008/2012/2016）
│   │   ├── knowledge_base.jsonl               # 林丹：構造化戦術・技術ナレッジベース（JSONL）
│   │   ├── literature_and_sources.md          # 論文・技術資料・一次証言ソース
│   │   ├── match_catalog.csv                  # 代表試合カタログ
│   │   ├── profile.md                         # 選手・時代別技術プロファイル
│   │   └── tactical_playbook.md               # 林丹：時代別戦術プレイブック
│   └── wang_shixian/
│       ├── era_parameters_prior.json          # 王適嫻：時代別方策パラメータ事前分布（2011/2014）
│       ├── knowledge_base.jsonl               # 王適嫻：構造化戦術・技術ナレッジベース（JSONL）
│       ├── literature_and_sources.md          # 論文・技術資料・一次証言ソース
│       ├── match_catalog.csv                  # 代表試合カタログ
│       ├── profile.md                         # 選手・時代別技術プロファイル
│       └── tactical_playbook.md               # 王適嫻：時代別戦術プレイブック
├── pipelines/
│   ├── avatar/                                # LHM++ 3DGS アバター試作（出力は work/ のみ、公開しない）
│   │   ├── README.md                          # 手順と Colab 環境の注意点
│   │   ├── select_avatar_frames.py            # Stage-4 検出から入力フレーム（4方向・静止・鮮明）を自動選定
│   │   ├── gvhmr_to_lhmpp_motion.py           # GVHMR incam → LHM++ 動きフォルダ（SMPL-X JSON・マスク・bbox）
│   │   ├── build_avatar_bundle.py             # スキン可能コア → ブラウザ用 PLY・スキン・骨格（体型 betas を差し替え可）
│   │   ├── export_avatar_motion.py            # GVHMR 世界座標 SMPL-X → ビューア用動き JSON（Form Studio と同じ配置）
│   │   └── colab/                             # setup / 重み取得 / 人物切り抜き / 生成・比較動画 / スキン書き出し
│   ├── corpus/
│   │   ├── bilibili_audio_whisper.py          # Bilibili 音声取得（playurl + Range）・mlx-whisper 文字起こし
│   │   ├── extract_structured_insights.py     # 字幕・論文要旨からの構造化知見抽出 CLI
│   │   ├── fetch_subtitles_and_meta.py        # YouTube/Bilibili 字幕・メタデータ一括取得 CLI
│   │   ├── merge_knowledge_base.py            # 抽出知見の検証・根拠照合・重複排除・KB マージ CLI
│   │   ├── prepare_extraction_inputs.py       # 取得字幕を動画単位で重複排除・整形（抽出入力）
│   │   └── queries/                           # 技術解説動画の追加検索クエリ・文献記載動画 URL
│   ├── cv/
│   │   ├── ARCHITECTURE.md                    # 2D→3D CV パイプライン設計書
│   │   ├── requirements.txt                   # Colab / GPU 推論環境向け依存パッケージ
│   │   ├── calib/                             # 試合ごとの校正ランドマーク・選手ID/ユニフォーム色・era_tags
│   │   ├── pilot_ingest_catalog.csv           # Step 3-1 で選定した代表試合の動画 URL（公式チャンネル）
│   │   ├── notebooks/
│   │   │   └── e2e_single_match_pilot.ipynb   # Colab 1試合 E2E パイロットノートブック
│   │   ├── qa_viewer/
│   │   │   ├── README.md                      # QA ビューワ利用ガイド
│   │   │   └── index.html                     # CV 出力・異常キュー用ブラウザ QA ビューワ
│   │   └── scripts/
│   │       ├── build_clip_index.py            # Clip Studio 用インデックス（ショット／ラリー区間・球種・初速・アバター紐づけ）
│   │       ├── build_colab_bundle.py          # ラリー単位クリップ + manifest の Colab 受け渡しバンドル作成
│   │       ├── court_calibration.py           # コートランドマーク + 白線精密化による放送カメラ校正（K, R, t）
│   │       ├── detect_players_yolo.py         # YOLOv8-Pose 選手検出・コート平面位置・主画角スコア
│   │       ├── reconstruct_3d_from_tracknet.py # Stage 4: 打点 DP + 空力 ODE フィットで ShuttleSet-3D 出力
│   │       ├── run_stage4_match.py            # Stage 4 試合一括実行（校正→選手→3D→検証→QA）
│   │       ├── ingest_and_filter.py           # 放送映像取得・解像度/FPS フィルタ
│   │       ├── repeated_frame_check.py        # 重複フレーム（25p→30p 水増し）検出
│   │       ├── qa_anomaly_flagger.py          # ラリー異常スコア算出・QA キュー生成
│   │       ├── rally_segmenter.py             # 固定カメラ判定・ラリー区間自動分割
│   │       └── validate_shuttleset_3d.py      # ShuttleSet-3D スキーマ検証・QA サマリ
│   └── tactics/
│       ├── convert_shuttleset.py              # 公開 ShuttleSet CSV → ShuttleSet-3D JSONL 変換 CLI
│       ├── fit_era_posteriors.py              # 時代別ベイズ事後パラメータ推定 CLI
│       ├── matchup_benchmark.py               # 時代別プロファイル対決・感度ベンチマーク CLI
│       ├── policy_spec.md                     # 戦術・模倣学習方策仕様書
│       └── train_policy_bc.py                 # 時代条件付き模倣学習（BC + KL正則化）トレーナー
├── scripts/
│   ├── run_e2e_smoke.py                       # リポジトリ全体 End-to-End スモークテスト（11項目）
│   └── serve_viewer.py                        # ビューア用ローカルサーバ（Range 対応・Clip Studio 注釈 API）
└── sim/
    ├── ARCHITECTURE.md                        # 3D 試合シミュレータ 3段階アーキテクチャ設計書
    ├── engine/
    │   └── rally_simulator.py                 # Stage-1/2 3D 試合シミュレータ CLI（BC方策・骨格付与対応）
    ├── motion/
    │   └── smpl_motion_library.py             # Stage-2 SMPL-24 骨格モーションライブラリ & MotionMatcher
    ├── physics/
    │   └── shuttle_aerodynamics.py            # 3D シャトル空力物理・逆軌道ソルバ
    └── viewer/
        ├── index.html                         # Three.js / WebGL 3D リプレイビューワ（SMPL-24 骨格対応）
        ├── form_studio.html                   # 3D Form Studio（GVHMR 骨格の 360° 比較）
        ├── avatar_studio.html                 # 3DGS アバター再生（Three.js 0.180 + Spark 2.4 スキニング、データは work/）
        └── clip_studio.html                   # 試合動画の分析用クリップビューワー（球種別集・連続再生・スロー・タグ付け）
```
