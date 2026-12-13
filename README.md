# badminton-analysis

王適嫻（Wang Shixian）および林丹（Lin Dan）の競技データ・一次資料・試合映像を体系的に収集・解析し、最終的に **3D試合シミュレーション（デジタルツイン）** レベルの理解と再現を目指すプロジェクトリポジトリです。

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
```

### 4. Colab 1試合 E2E パイロット

`pipelines/cv/notebooks/e2e_single_match_pilot.ipynb` を Google Colab（T4 / L4 GPU ランタイム推奨）で開き、セルを上から実行することで、1試合分の映像取得・ラリー分割・2D/3D 追跡・ShuttleSet-3D 変換・QA 検証までを一貫して試行できます。

ローカル環境でラリー分割のロジックを単体確認する場合は、合成データテストを利用できます。

```bash
python3 pipelines/cv/scripts/rally_segmenter.py --synthetic-test --out /tmp/rallies.json
```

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
│   └── schema/
│       └── shuttleset_3d_schema.json          # ShuttleSet-3D JSON Schema
├── players/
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
│   ├── corpus/
│   │   ├── extract_structured_insights.py     # 字幕・論文要旨からの構造化知見抽出 CLI
│   │   └── fetch_subtitles_and_meta.py        # YouTube/Bilibili 字幕・メタデータ一括取得 CLI
│   ├── cv/
│   │   ├── ARCHITECTURE.md                    # 2D→3D CV パイプライン設計書
│   │   ├── requirements.txt                   # Colab / GPU 推論環境向け依存パッケージ
│   │   ├── notebooks/
│   │   │   └── e2e_single_match_pilot.ipynb   # Colab 1試合 E2E パイロットノートブック
│   │   ├── qa_viewer/
│   │   │   ├── README.md                      # QA ビューワ利用ガイド
│   │   │   └── index.html                     # CV 出力・異常キュー用ブラウザ QA ビューワ
│   │   └── scripts/
│   │       ├── ingest_and_filter.py           # 放送映像取得・解像度/FPS フィルタ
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
│   └── run_e2e_smoke.py                       # リポジトリ全体 End-to-End スモークテスト（9項目）
└── sim/
    ├── ARCHITECTURE.md                        # 3D 試合シミュレータ 3段階アーキテクチャ設計書
    ├── engine/
    │   └── rally_simulator.py                 # Stage-1/2 3D 試合シミュレータ CLI（BC方策・骨格付与対応）
    ├── motion/
    │   └── smpl_motion_library.py             # Stage-2 SMPL-24 骨格モーションライブラリ & MotionMatcher
    ├── physics/
    │   └── shuttle_aerodynamics.py            # 3D シャトル空力物理・逆軌道ソルバ
    └── viewer/
        └── index.html                         # Three.js / WebGL 3D リプレイビューワ（SMPL-24 骨格対応）
```
