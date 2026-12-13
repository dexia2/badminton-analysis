# badminton-analysis

王適嫻（Wang Shixian）および林丹（Lin Dan）の競技データ・一次資料・試合映像を体系的に収集・解析し、最終的に **3D試合シミュレーション（デジタルツイン）** レベルの理解と再現を目指すプロジェクトリポジトリです。

## 4層アーキテクチャ

1. **Layer 1: 知識・戦績コーパス (`players/`, `pipelines/corpus/`)**
   - 時代・スタイル区分（`era_parameters_prior.json`）、代表試合カタログ（`match_catalog.csv`、固定カメラ高画質優先）、学術論文・指導理論・証言の構造化アーカイブおよび字幕一括取得パイプライン。
2. **Layer 2: 2D→3D物理・骨格抽出 (`pipelines/cv/`)**
   - 映像取得・品質フィルタ、ラリー自動分割、コート Homography、TrackNetV3/V4（シャトル2D追跡＋補完）、MonoTrack/Adapted-HitNet（打点検出・3D軌道復元）、GVHMR（世界座標 SMPL 3D骨格復元）、および自動 QA 異常検知。
3. **Layer 3: 戦術・意思決定モデル (`pipelines/tactics/`, `docs/schema/`)**
   - ShuttleSet 互換の 3D 拡張1打単位スキーマ（`shuttleset_3d_schema.json`）、骨格ベース球種分類（BST 等）、CoachAI+ 系の模倣学習による選手・時代別方策 $\pi(a \mid s)$。
4. **Layer 4: 3D試合シミュレーション (`sim/`)**
   - 3Dシャトル空力物理（`shuttle_aerodynamics.py`）＋選手移動到達限界＋時代別方策（`rally_simulator.py`）＋ Three.js / WebGL 3Dリプレイビューワ（`sim/viewer/index.html`）。

## Quick Start

Python 3.11 以上を推奨します。`sim/` および `pipelines/` の CLI スクリプト群は Python 標準ライブラリのみで動作します（動画取得時は `yt-dlp` / `ffmpeg`、Colab GPU 推論時は `pipelines/cv/requirements.txt` を使用）。

### 1. 3D リプレイビューワのプレビュー

ローカル HTTP サーバを起動してブラウザで `sim/viewer/index.html` を開きます。内蔵デモの再生に加え、後述のシミュレータが出力したリプレイ JSON を読み込んで 3D 軌道・打点・選手位置を確認できます。

```bash
python3 -m http.server 8000
# ブラウザで http://localhost:8000/sim/viewer/index.html を開く
```

### 2. 3D 試合シミュレーション CLI とスキーマ検証

林丹（2008 / 2012 / 2016）と王適嫻（2011 / 2014）の時代別方策プロファイルを指定して試合をシミュレートし、出力された `shuttleset_3d_records` を公式スキーマで検証します。

```bash
# 空力物理モデルのセルフテスト
python3 sim/physics/shuttle_aerodynamics.py

# 3D 試合シミュレーションの実行（例: 21点マッチ）
python3 -m sim.engine.rally_simulator \
  --player-a lin_dan_2012 \
  --player-b wang_shixian_2014 \
  --points 21 \
  --seed 42 \
  --out /tmp/match_replay.json

# ShuttleSet-3D レコードを抽出してスキーマ検証
python3 -c "import json; d = json.load(open('/tmp/match_replay.json', encoding='utf-8')); json.dump(d['shuttleset_3d_records'], open('/tmp/match_records.json', 'w', encoding='utf-8'), ensure_ascii=False)"
python3 pipelines/cv/scripts/validate_shuttleset_3d.py --input /tmp/match_records.json
```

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

CV パイプライン出力（1ラリー単位の JSON または集約 JSON）に対し、空力残差・欠損率・非物理的速度ジャンプ・骨格信頼度から異常スコアを算出し、上位 N% を人手レビュー用キューとして出力します。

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
├── .github/
│   └── workflows/
│       └── ci.yml                             # GitHub Actions CI（構文・物理・シミュレータ・スキーマ・CLI検証）
├── README.md
├── docs/
│   ├── public_datasets_inventory.md           # 公開データセット棚卸し（ShuttleSet / TrackNet 等）
│   ├── roadmap.md                             # プロジェクト全体ロードマップ
│   └── schema/
│       └── shuttleset_3d_schema.json          # ShuttleSet-3D JSON Schema
├── players/
│   ├── lin_dan/
│   │   ├── era_parameters_prior.json          # 林丹：時代別方策パラメータ事前分布（2008/2012/2016）
│   │   ├── literature_and_sources.md          # 論文・技術資料・一次証言ソース
│   │   ├── match_catalog.csv                  # 代表試合カタログ
│   │   └── profile.md                         # 選手・時代別技術プロファイル
│   └── wang_shixian/
│       ├── era_parameters_prior.json          # 王適嫻：時代別方策パラメータ事前分布（2011/2014）
│       ├── literature_and_sources.md          # 論文・技術資料・一次証言ソース
│       ├── match_catalog.csv                  # 代表試合カタログ
│       └── profile.md                         # 選手・時代別技術プロファイル
├── pipelines/
│   ├── corpus/
│   │   ├── extract_structured_insights.py     # 字幕・論文要旨からの構造化知見抽出 CLI
│   │   └── fetch_subtitles_and_meta.py        # YouTube/Bilibili 字幕・メタデータ一括取得 CLI
│   ├── cv/
│   │   ├── ARCHITECTURE.md                    # 2D→3D CV パイプライン設計書
│   │   ├── requirements.txt                   # Colab / GPU 推論環境向け依存パッケージ
│   │   ├── notebooks/
│   │   │   └── e2e_single_match_pilot.ipynb   # Colab 1試合 E2E パイロットノートブック
│   │   └── scripts/
│   │       ├── ingest_and_filter.py           # 放送映像取得・解像度/FPS フィルタ
│   │       ├── qa_anomaly_flagger.py          # ラリー異常スコア算出・QA キュー生成
│   │       ├── rally_segmenter.py             # 固定カメラ判定・ラリー区間自動分割
│   │       └── validate_shuttleset_3d.py      # ShuttleSet-3D スキーマ検証・QA サマリ
│   └── tactics/
│       └── policy_spec.md                     # 戦術・模倣学習方策仕様書
└── sim/
    ├── ARCHITECTURE.md                        # 3D 試合シミュレータ 3段階アーキテクチャ設計書
    ├── engine/
    │   └── rally_simulator.py                 # Stage-1 3D 試合シミュレータ CLI
    ├── physics/
    │   └── shuttle_aerodynamics.py            # 3D シャトル空力物理・逆軌道ソルバ
    └── viewer/
        └── index.html                         # Three.js / WebGL 3D リプレイビューワ
```
