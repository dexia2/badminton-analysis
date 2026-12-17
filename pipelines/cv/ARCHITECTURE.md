# 単眼放送映像からの 3D バドミントン抽出パイプライン設計 (`pipelines/cv`)

## 概要

本ドキュメントは、BWF 国際大会などの単眼固定放送映像（YouTube 等）から、**シャトルコックの 3D 弾道**および**両選手のワールド座標接地 3D 人体メッシュ（SMPL）**を最小限の人的工数で自動抽出するエンドツーエンド CV パイプラインの設計仕様を定義する。

各ステージは中間ファイル（JSON / Parquet / NPZ）で疎結合に分離し、PyTorch 系（TrackNetV3 / GVHMR）と TensorFlow 系（Adapted-HitNet）の CUDA・ライブラリ依存衝突を回避する構成とする。

```mermaid
flowchart TD
    A["1. バッチ取り込み & フィルタ<br/>match_catalog.csv -> ingest_and_filter.py<br/>固定カメラ判定 & ラリー区間分割"] --> B["2. コート特徴点 & ホモグラフィ<br/>13.4m x 6.1m 座標系 + カメラ行列 P"]
    B --> C["3. シャトル 2D 追跡<br/>TrackNetV3 (+ InpaintNet) / TrackNetV4"]
    B --> E["5. ワールド接地 3D 人体復元<br/>YOLO+ByteTrack -> GVHMR (SMPL)"]
    C --> D["4. 交互打球検出 & 3D 軌道再構築<br/>MonoTrack / Adapted-HitNet + 空力物理モデル"]
    E --> D
    D --> F["6. 最小人的工数 QA 異常検知<br/>qa_anomaly_flagger.py (上位 5% 抽出)"]
    E --> F
```

---

## 上流リポジトリ一覧（検証済み）

| ステージ | リポジトリ / モデル | 役割 |
|---|---|---|
| シャトル 2D 追跡 | [qaz812345/TrackNetV3](https://github.com/qaz812345/TrackNetV3) | 背景推定付き軌道予測（TrackNet）＋オクルージョン補完（InpaintNet） |
| 3D 軌道再構築基盤 | [jhwang7628/monotrack](https://github.com/jhwang7628/monotrack) | コート検出・姿勢・打球検出（HitNet）・3D 軌道再構築の統合パイプライン |
| 打球検出・ショット分類 | [raneeng/Adapted-HitNet](https://github.com/raneeng/Adapted-HitNet) | MonoTrack HitNet の ShuttleSet/ShuttleSet22 適応版（サーブ検出・3クラス打球判定・LightGBM ショット種別分類） |
| 3D 人体 SMPL 復元 | [zju3dv/GVHMR](https://github.com/zju3dv/GVHMR) | Gravity-View 座標系による単眼動画からのワールド座標接地 SMPL モーション復元 |

---

## パイプライン各ステージ設計

### ステージ 1: バッチ取り込み・固定放送カメラフィルタリング・ラリー区間分割

1. **バッチ取り込み & メタデータ検証 (`scripts/ingest_and_filter.py`)**
   - `match_catalog.csv`（`match_id,title,url,query,tournament,date`）を入力とし、`yt-dlp` で対象動画を検索・取得する（`--dry-run` モードでダウンロード前の URL 解決・検証が可能）。
   - `ffprobe` により解像度・FPS・再生時間・コーデックを自動計測し、720p 未満や 25fps 未満など 3D 復元に不適な動画を除外した構造化 JSON マニフェスト（`manifest.json`）を出力する。
   - **重複フレーム検査 (`scripts/repeated_frame_check.py`)**: 25fps の放送を 30fps で上げ直した動画は 6 フレームに 1 回同じ画が入る。Stage 4 は等間隔のフレームを前提に羽根の軌道を当てはめるため、そのまま処理するとショットが半分ほどに減る（ASY_2024_MAS_F: 4.1 → 25fps に戻して 7.6 ショット/ラリー）。試合中の 30 秒 × 6 か所を小さい灰色画像で読み、動いている場面で前フレームとほぼ同じ画がどの間隔で出るかを調べる（1 本 5 秒ほど）。半数以上の区間で同じ間隔の重複が出たら `repeated_frames(...)` として不合格にする。`--skip-repeated-frame-check` で省略可。単体でも `repeated_frame_check.py VIDEO.mp4` で調べられる。
   - 不合格になった動画は、ラリー分割・Colab の前に元のフレームレートへ戻す。各 6 フレームの区間で前フレームとの差が最小のフレームを落として 25fps で書き出し（音声はそのまま）、`manifest.json` の fps を更新する。すでに Colab まで進めてしまった場合は、TrackNet CSV と選手 JSON のフレーム番号を新しいタイムラインに付け直せば、Colab をやり直さずに済む。
2. **固定放送カメラフィルタリング**
   - シーン境界検出（PySceneDetect / TransNetV2）で放送映像をショット単位に分割する。
   - 後方高所からの標準固定放送アングルのみを残すため、各ショットで以下を自動判定する。
     - **カメラ静止性**: 背景領域のオプティカルフロー中央値およびフレーム間特徴点変位が閾値以下であること（パン・ズーム・スローリプレイ・選手アップショットを除外）。
     - **コート視認性**: ステージ 2 のコート特徴点検出信頼度とコート面積比が一定範囲内であること。
3. **ラリー区間分割（In-Play Segmentation）**
   - 固定カメラ区間内からインターバル・サーブ準備・シャトル拾い区間を除外し、ラリー単位のクリップ区間 `[start_frame, end_frame]` を抽出する。
   - 判定シグナル: (a) シャトル検出の連続出現区間、(b) 両選手のコート内位置と移動量、(c) 放送スコアボード領域の変化点。

---

### ステージ 2: コート特徴点検出・ホモグラフィ変換（13.4m × 6.1m）

1. **標準コート座標系定義（BWF 規格）**
   - コート平面 $Z = 0$ を基準に、左手系または右手系ワールド座標 $(X, Y, Z)$ を定義する（推奨: コート中心または手前左角を原点とし、$X \in [0, 6.10]\,\text{m}$ を幅方向、$Y \in [0, 13.40]\,\text{m}$ を奥行き方向、$Z \ge 0$ を鉛直上向き）。
   - 主要幾何寸法:
     - ダブルスコート外寸: **13.40m × 6.10m**（シングルス幅: 5.18m）
     - ネット位置: $Y = 6.70\,\text{m}$、ネット高さ: 中央 **1.524m** / ポスト **1.55m**
     - ショートサービスライン: ネットから 1.98m、ダブルスロングサービスライン: バックバウンダリーから 0.76m
2. **コート特徴点検出 & ホモグラフィ行列 $H$ 算出**
   - `jhwang7628/monotrack` 内の `badminton-court-detection`（または HRNet 系キーポイント検出＋白線セグメンテーション・RANSAC 精査）を用いて、コート交点 14〜22 点を検出する。
   - 検出 2D 座標 $(u, v)$ と既知のコート 3D 平面座標 $(X, Y, 0)$ から、RANSAC 付きでホモグラフィ行列 $H \in \mathbb{R}^{3 \times 3}$ を推定し、再投影誤差（RMSE < 3px 目標）をログ出力する。
3. **カメラ内部・外部パラメータ推定 ($P = K[R \mid t]$)**
   - 平面ホモグラフィ $H$ に加え、ネット上端（$Z = 1.524\,\text{m}$〜$1.55\,\text{m}$）の 2D 検出点や既知の焦点距離事前分布を用いて `cv2.solvePnP` でカメラ行列 $K$、回転 $R$、並進 $t$ を推定する。
   - 固定放送カメラではラリー中は $K, R, t$ を一定として扱うことで、ステージ 4（シャトル 3D 復元）とステージ 5（GVHMR 座標統合）の基準フレームを一致させる。

> **実装状況（`scripts/court_calibration.py`）**: 主カメラは試合を通して固定であることを実データで確認した（LD_2012_OG_F 全 92 クリップ／WSX-2014-AE-F 全 82 クリップで白線一致率 ≥ 0.82）。このため**試合ごとに 1 回**、手動ランドマーク 8 点（ダブルス 4 隅＋ネットポスト上端・基部）で初期化し、焦点距離 1 次元探索＋`solvePnP` → 全コートラインの白線リッジへの ICP 的スナップ（約 830 点）で精密化する（LD: RMSE 0.69 px、WSX: 0.53 px）。座標系は `sim/physics/shuttle_aerodynamics.py` と同じコート中心原点（$x$ 幅方向・$y$ 奥向き・$z$ 上向き、手前半面 $y<0$）。手動点と試合設定は `pipelines/cv/calib/<match_id>.json`。クリップ先頭・末尾のパディングには前後ショットの別カメラが混入するため、フレームごとの白線一致率（`main_view_score`）でマスクする。

---

### ステージ 3: シャトルコック 2D 追跡（TrackNetV3 + InpaintNet / TrackNetV4）

1. **メインバックボーン: TrackNetV3 (`qaz812345/TrackNetV3`)**
   - **軌道予測モジュール（TrackNet）**: 連続フレーム群（8 フレーム入力）に加えて動画から推定した中央値背景を補助チャネルとして入力し、照明変化・観客席・コートライン等の背景干渉を抑制する。学習時の Mixup 拡張により高速移動・ブラー耐性が高い（Shuttlecock Trajectory Dataset テスト分割で Accuracy 97.51% / F1 98.56%）。
   - **軌道修復モジュール（InpaintNet）**: 選手やネットによる一時的なオクルージョン・モーションブラーで欠損したフレームに対し、修復マスクを自動生成して 2D 軌道 $(x, y)$ を補完・平滑化する。
   - **大容量動画対策**: 長時間試合動画では `--large_video` オプション（`IterableDataset`）を有効化し、CPU RAM 枯渇を防止する。なお、InpaintNet のウィンドウ長を超える長期欠損では固定パターン補完が発生し得るため、補完前後の可視フラグ（`raw_visible`, `inpainted`）を両方保持してステージ 6 の QA 指標に引き渡す。
2. **次世代差し替え枠: TrackNetV4**
   - Motion Attention / フレーム差分強調機構を備えた TrackNetV4 系モデルへ無停止で切り替えられるよう、ステージ 3 の出力は共通スキーマ `shuttle_2d.parquet`（`frame_idx, x, y, raw_visible, visible, inpainted, conf`）に統一する。

---

### ステージ 4: 交互打球検出・3D 軌道再構築（MonoTrack / Adapted-HitNet）

1. **打球イベント検出（Adapted-HitNet / MonoTrack HitNet）**
   - `raneeng/Adapted-HitNet`（`jhwang7628/monotrack` の HitNet 改良版）を使用し、シャトル 2D 軌道・選手姿勢キーポイント・コート座標のスライディングウィンドウを入力として、各フレームを 3 クラス分類する。
     - `0`: no-hit
     - `1`: bottom-player-hit（手前側選手）
     - `2`: top-player-hit（奥側選手）
   - Adapted-HitNet の v2 モデルはサーブ打球も検出対象に含み、後段の LightGBM ショット分類器（クリア・スマッシュ・ドロップ・ロブ等）とも連携可能。
2. **交互打球制約（Alternating-Hit Post-Processing）**
   - シングルスおよびラリー構造上、連続する有効打球は原則として手前側（`1`）と奥側（`2`）が交互に出現する。
   - 検出確率系列に対して最小打球間隔（例: 0.20 秒）と交互遷移制約を課した動的計画法（ビタビデコーディング）を適用し、ネット付近の誤検出・二重検出を除去して打球区間（ショットセグメント $[t_k, t_{k+1}]$）を確定する。
3. **空力物理モデル × 学習ハイブリッドによる 3D 軌道再構築**
   - 単眼カメラでは 2D 投影点 $(u_t, v_t)$ から奥行きが一意に決まらないが、バドミントンシャトルは終端速度 $v_T \approx 6.5\text{–}6.8\,\text{m/s}$ に支配される強い二次空気抵抗に従う。
     $$\frac{d\mathbf{v}}{dt} = \mathbf{g} - \frac{g}{v_T^2}\|\mathbf{v}\|\mathbf{v}$$
   - 各ショットセグメント $[t_k, t_{k+1}]$ について、打球点・着弾/次打球点の選手位置制約（コート平面＋打点高さ事前分布）とカメラ投影行列 $P$ による 2D 再投影誤差を最小化する初期位置・初速度 $(\mathbf{p}_0, \mathbf{v}_0)$ を最適化（または MonoTrack の GRU 3D 推定器と併用）し、3D 軌道 $(X(t), Y(t), Z(t))$ を復元する。
   - 物理モデルフィット時の 3D/2D 残差（`physics_drag_residual_m`）およびフレーム間速度を算出し、ステージ 6 の QA 異常検知へ出力する。

> **実装状況（`scripts/detect_players_yolo.py` + `scripts/reconstruct_3d_from_tracknet.py`）**: HitNet の代わりに、学習不要の物理整合型デコーダで実装した。
> 1. YOLOv8-Pose（CUDA / Apple MPS）で両選手の足元をコート平面へ投影し、胴体色（Lab）で選手 ID を判定する。
> 2. 2D 方向・速度不連続点を打点候補とし、「どの候補を打点とするか × 打者側（手前／奥の交互）」を動的計画法で選ぶ。区間コストは空力 ODE の 2D 再投影フィット（soft-L1）、打点追加の BIC 型ペナルティ、手首キーポイントとの距離事前分布（±2 フレーム最小）、区間内着地の禁止（＝最終ショットは着地で終了・以降はバウンド扱い）、未説明観測コストで構成する。
> 3. 打点は**境界制約**（打者足元から 2 m 以内・自陣・高さ 0.05–3.5 m）を課し、打点高さ別の初速上限（低打点 35 m/s〜オーバーヘッド 110 m/s）を事前分布とする。接触フレームは候補から +0〜3 フレームの範囲で最良のものを採る。
> 4. 出力は ShuttleSet-3D JSONL（`validate_shuttleset_3d.py` 準拠）、`qa_anomaly_flagger.py` 用ラリー JSON、`sim/viewer` 用リプレイ JSON（`?replay=` で読込）、再投影オーバーレイ。
>
> 追補（`scripts/pose_metrics.py`）: サーブ開始仮説（打点 0.5–1.25 m・サーバー足元 0.8 m 以内・ショートサービスライン後方・|v0| ≤ 40 m/s、打点が最初の検出より前にあるケースも評価）と、途中開始仮説を DP の開始状態として併置。YOLOv8-Pose キーポイントから `split_step_offset_ms`（ホップ後の最初の腰高さ極小）、`balance_score`（腰中心と両足首の支持基底の横方向距離＋体幹の横傾き）、`is_jump_stroke`（画像上の足首浮き上がり）、腰中心 3D を `com_pos_3d` として出力する。
>
> 既知の限界: 単眼の奥行き曖昧性により、フレーム数の少ないショット（特にサーブ）で打者側を取り違えることがある（`hit_frame_uncertain` を付与して QA に回す）。球種はルールベース（confidence ≤ 0.6）。`smpl_frame_ref` は GVHMR 結果の紐付けが未実装のため null。`--self-test` で合成ラリーの往復検証ができる。

---

### ステージ 5: ワールド座標接地 3D 人体 SMPL メッシュ復元（GVHMR）

1. **マルチパーソン検出・ID 固定**
   - コート内領域マスク（ステージ 2 のホモグラフィ逆投影）を用いて審判・線審・観客を除外し、手前選手（`player_bottom`）と奥選手（`player_top`）を YOLO + ByteTrack / BoT-SORT で追跡して人物別クロップ／BBox 系列を生成する。
2. **GVHMR による SMPL 復元 (`zju3dv/GVHMR`)**
   - Gravity-View 座標系で各選手の単眼動画からワールド座標接地 SMPL パラメータ（全身ポーズ $\theta \in \mathbb{R}^{T \times 21 \times 3}$、グローバル姿勢・並進、体型 $\beta \in \mathbb{R}^{10}$）を復元する。
   - **固定放送カメラ向け設定**:
     - GVHMR はデフォルトで SimpleVO を使用するが、固定カメラ映像ではカメラ回転・移動をゼロ固定（静止カメラオプション）とし、ステージ 2 で推定したカメラ焦点距離（`--f_mm`、整数丸めに注意）を指定してスケール・パースペクティブのドリフトを抑制する。
     - 選手単位で独立推論した後、両足接地フレームの足首・踵 3D 座標とステージ 2 のコート平面（$Z = 0$）およびホモグラフィ 2D 接地点を剛体アラインメント（$R_z, \mathbf{t}_{xy}$）することで、両選手とシャトルを完全に同一の 13.4m × 6.1m コートワールド座標系へ統合する。
3. **信頼度メタデータ出力**
   - GVHMR 内部の 2D ポーズ推定器（ViTPose 等）から得られるフレーム別キーポイント信頼度を保存し、オクルージョンや左腕・ラケット腕の破綻をステージ 6 で自動検知できるようにする。

---

### ステージ 6: 最小人的工数 QA 異常検知フラグ (`scripts/qa_anomaly_flagger.py`)

全試合・全ラリー（数百〜数千ラリー）を人手で全件検証するのは非現実的であるため、物理整合性と追跡信頼度に基づく自動スコアリングにより**異常度上位 5% のラリーのみを人手レビューキューへ送る**運用とする。

| 指標キー | 算出内容 | デフォルト重み | 主な検知対象 |
|---|---:|---:|---|
| `physics_drag_residual_m` | 空力抗力モデルに対する 3D 軌道フィッティング残差 (m) | 0.35 | 誤打球分割・3D 奥行き破綻・カメラキャリブレーションずれ |
| `missing_frame_ratio` | シャトル欠損フレーム比率（可視フレーム欠落率） | 0.25 | 高速スマッシュ見失い・カメラ遮蔽・長期 Inpaint 領域 |
| `impossible_velocity_jumps` | 物理上限速度（デフォルト 145 m/s ≒ 522 km/h）超えのジャンプ頻度 | 0.25 | 背景誤検出への飛び移り・ID スワップ・ホモグラフィ破綻 |
| `low_pose_confidence_ratio` | 姿勢信頼度が閾値（デフォルト 0.50）未満のフレーム比率 | 0.15 | 選手交錯・見切れ・GVHMR 腕部トラッキング破綻 |

- 各指標はバッチ全体の中央値と MAD（Median Absolute Deviation）を用いたロバスト正規化でスケールを揃え、重み付き合成異常スコア（`composite_anomaly_score`）を算出する。
- 出力: `qa_review_queue.json` およびオプションの `qa_review_queue.csv`（順位・パーセンタイル・異常理由リスト付き）。レビュー担当者は上位 5% のみを確認し、除外または再処理（パラメータ調整）を判断する。

---

## ディレクトリ構成とデータ契約

```text
pipelines/cv/
├── ARCHITECTURE.md                  # 本設計書
├── requirements.txt                 # 依存ライブラリ & 環境分離・Colab GPU ガイド
└── scripts/
    ├── ingest_and_filter.py         # Stage 1: match_catalog.csv -> yt-dlp / ffprobe -> manifest.json
    ├── repeated_frame_check.py      # Stage 1: 重複フレーム（25p -> 30p 水増し）検出
    └── qa_anomaly_flagger.py        # Stage 6: per-rally JSON -> 上位 5% QA レビューキュー出力
```

### ラリー出力 JSON スキーマ（Stage 4/5 → Stage 6 インターフェース）

```json
{
  "match_id": "2024_all_england_ms_final",
  "rally_id": "rally_0012",
  "fps": 30.0,
  "physics_drag_residual_m": 0.082,
  "frames": [
    {
      "frame_idx": 0,
      "visible": true,
      "pos_3d": [2.41, 1.85, 1.62],
      "pose_confidence": 0.91
    }
  ]
}
```
