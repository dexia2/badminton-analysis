# Public Badminton Datasets & Pretrained Benchmarks Inventory

本ドキュメントは、林丹（Lin Dan）および王適嫻（Wang Shixian）の 3D 試合デジタルツイン構築にあたり、転移学習（Transfer Learning）・事前学習済みモデル（Pretrained Models）・評価ベンチマークとして活用可能な主要公開バドミントンデータセットおよび関連コードベースを整理した検証済みインベントリである。

---

## 1. 公開データセット・関連モデル一覧

| 名称 | 出典 / 学会 | 収録年代 | 規模（試合・ストローク等） | 主なアノテーション / 特徴 | 検証済み URL |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **ShuttleSet** | KDD 2023 (Wang et al., NYCU) | 2018–2021 | 44 試合 / 36,492 ストローク | 専門家による人手ストローク記録（打球種別・打点/着地エリア・選手位置・バックハンド/ラウンド・得点理由等） | [GitHub (ShuttleSet)](https://github.com/wywyWang/CoachAI-Projects/tree/main/ShuttleSet) / [arXiv](https://arxiv.org/abs/2306.04948) |
| **ShuttleSet22** | IJCAI 2024 Demo / IJCAI 2023 Workshop (Wang et al., NYCU) | 2022 | 58 試合 / 33,612 ストローク | ShuttleSet の 2022 年拡張版。Stroke Forecasting ベンチマーク（Train/Val/Test 分割済み） | [GitHub (CoachAI Challenge Track 2)](https://github.com/wywyWang/CoachAI-Projects/tree/main/CoachAI-Challenge-IJCAI2023/Track%202%3A%20Stroke%20Forecasting) / [IJCAI 2024 PDF](https://www.ijcai.org/proceedings/2024/1042.pdf) / [arXiv PDF](https://arxiv.org/pdf/2306.15664) |
| **BadmintonDB** | ACM MMSports 2022 (Ban et al.) | 2018–2020 | 9 試合 / 9,671 ストローク | 特定対戦カード（Ginting vs Momota）中心の選手固有分析向け EAF / JSON アノテーション（カメラ視点・可視性・エラー分類付き） | [GitHub (kwban/badminton-db)](https://github.com/kwban/badminton-db) |
| **TrackNetV2 / TrackNetV3 Datasets** | ACM MM Asia 2023 (Chen & Wang) ほか | 2018 以降の放送映像中心 | 試合動画フレーム単位の 2D シャトル座標・可視性ラベル | 微小・高速移動シャトルの 2D 追跡およびオクルージョン時の Trajectory Rectification (Inpainting) 用データ・学習済み重み | [Shuttlecock Trajectory Dataset](https://hackmd.io/@TUIK/rJkRW54cU) / [TrackNetV3 GitHub (PyTorch)](https://github.com/qaz812345/TrackNetV3) / [TrackNetV3 Paper PDF](https://people.cs.nycu.edu.tw/~yushuen/data/TrackNetV3.pdf) / [TrackNetV3 Attention版](https://github.com/alenzenx/TrackNetV3) |
| **MonoTrack / Adapted-HitNet** | CVPR 2022 Workshop CVSports (Liu & Wang) ＋ ShuttleSet 適応版 | 放送映像＋合成 3D 軌道 | 単眼放送映像からの 3D 軌道復元パイプライン＆打球検出モデル | コート検出・姿勢推定・TrackNet・HitNet（打球検出）・空気抵抗付き 3D 弾道再構成のエンドツーエンド実装。Adapted-HitNet は ShuttleSet 上で再学習・適応 | [MonoTrack GitHub](https://github.com/jhwang7628/monotrack) / [MonoTrack arXiv](https://arxiv.org/abs/2204.01899) / [CVF Paper PDF](https://openaccess.thecvf.com/content/CVPR2022W/CVSports/papers/Liu_MonoTrack_Shuttle_Trajectory_Reconstruction_From_Monocular_Badminton_Video_CVPRW_2022_paper.pdf) / [Adapted-HitNet GitHub](https://github.com/raneeng/Adapted-HitNet) |
| **BST (Badminton Stroke-type Transformer)** | CVPR 2026 Workshop CVsports (Chang, NTHU) | ShuttleSet / BadmintonDB で評価 | 骨格＋シャトル軌跡＋コート位置を入力とする打球種別分類 Transformer | スイング区間自動クリッピング＋Human Pose・シャトル軌道・コート線の統合により、ShuttleSet および BadmintonDB で SOTA を達成 | [BST GitHub](https://github.com/Va6lue/BST-Badminton-Stroke-type-Transformer) / [CVF Open Access](https://openaccess.thecvf.com/content/CVPR2026W/CVsports/html/Chang_BST_Badminton_Stroke-type_Transformer_for_Skeleton-based_Action_Recognition_in_Racket_CVPRW_2026_paper.html) |

> **補足（関連シミュレータ・基盤リポジトリ）**: CoachAI プロジェクト全体の研究コードは [wywywang/coachai-projects](https://github.com/wywywang/coachai-projects)、強化学習・模倣学習環境は [KuangDW/CoachAI-Plus](https://github.com/KuangDW/CoachAI-Plus) にて公開されている。

---

## 2. なぜ王適嫻（2016 年引退）と全盛期林丹（2008–2013）は 2018 年以降の公開データセットに含まれないのか

既存の主要ストロークデータセット（ShuttleSet、ShuttleSet22、BadmintonDB）はすべて **2018 年以降の BWF 国際大会**を対象として構築されており、本プロジェクトの主対象である 2 選手の核心期とは以下の構造的ギャップが存在する。

1. **収録期間と選手キャリアの不一致（Temporal Coverage Gap）**
   - **王適嫻（Wang Shixian）**: 2010–2016 年が国際大会での主な活動期であり、**2016 年に国際舞台から引退**している。そのため、2018 年以降を対象とする ShuttleSet / ShuttleSet22 / BadmintonDB には 1 試合も収録されていない。
   - **林丹（Lin Dan）**: 2008 年北京五輪〜2013 年世界選手権が身体的・戦術的全盛期（`lin_dan_prime_2008_2013`）である。2018–2019 年にも一部国際大会に出場しているが、この時期はキャリア最晩年（35–36 歳）にあたり、全盛期特有の爆発的フットワーク・跳躍スマッシュと省エネ配球の対比を分析するには 2008–2013 年の映像が不可欠となる。
2. **放送品質と BWF 映像規格の差異（Broadcast & Domain Shift）**
   - 2018 年以降の BWF World Tour 映像は 1080p / 50–60fps・固定高角度バックカメラが標準化されており、コンピュータビジョンによる自動前処理・アノテーションに適している。
   - 一方、2008–2016 年のアーカイブ映像は 480p/720p・25–30fps・強いモーションブラー・大会ごとのカメラ画角のばらつきが多く、公開データセット作成時に除外されやすかった。
3. **ルールおよび戦術環境の変遷（Rule & Era Shift）**
   - 2018 年に導入された**1.15m 固定サービス高さルール**（`post_115cm_service_rule`）の前後で、サーブおよびレシーブの 1–3 球目の戦術構造が変化している。2018 年以降のデータのみでは旧ルール期（`pre_115cm_service_rule`）の配球特性を直接再現できない。

---

## 3. 公開データセットの活用戦略（Pretrained Models & Transfer-Learning Benchmarks）

対象選手の試合が直接含まれないとしても、上記公開データセットは **人手アノテーションを最小化するための事前学習基盤・ベンチマーク**として極めて高い価値を持つ。本プロジェクトでは以下の 4 段階で転移活用する。

### 3.1 2D シャトル追跡の事前学習（TrackNetV2 / TrackNetV3）
- **活用法**: TrackNetV3 の公開学習済み重み（Trajectory Prediction + Inpainting による Trajectory Rectification）をそのまま初期推論器として投入する。
- **ドメイン適応**: 2008–2016 年の低解像度・低 FPS 映像で発生するモーションブラーやコート線同化による欠損フレームのみを Active-Learning Anomaly QA で抽出し、少数サンプルでファインチューニングを行う。

### 3.2 打球検出と 3D 弾道復元の転移（MonoTrack / Adapted-HitNet）
- **活用法**: MonoTrack の空気抵抗付き 3D 軌道再構成アルゴリズムおよび ShuttleSet で適応済みの Adapted-HitNet をベースラインとして採用し、`shuttleset_3d_schema.json` の `hit_pos_3d`、`landing_pos_3d`、`init_vel_3d`、`launch_angle_deg`、`drag_residual_m` を自動生成する。
- **検証ベンチマーク**: まず ShuttleSet / ShuttleSet22 の既知ストローク区間に対してパイプラインを評価し、打球検出誤差と物理残差の許容基準を確定させたうえで、林丹・王適嫻の映像へバッチ展開する。

### 3.3 打球種別の自動分類（BST: CVPR 2026 Workshop）
- **活用法**: ShuttleSet および BadmintonDB で SOTA 性能を持つ BST（骨格＋シャトル軌道＋コート位置を入力とする Transformer）を事前学習済み分類器として利用し、新規抽出ラリーに対して 18 クラスの `stroke_type` と `stroke_type_confidence` を自動付与する。
- **人手削減効果**: 予測エントロピーが高いサンプル（`stroke_type_high_entropy`）のみをレビュー対象に絞ることで、全打球の人手分類を不要にする。

### 3.4 汎用戦術ポリシーの事前学習と現代選手比較（ShuttleSet / ShuttleSet22 / BadmintonDB）
- **活用法**:
  1. ShuttleSet（36,492 ストローク）＋ ShuttleSet22（33,612 ストローク）の計約 70,000 ストロークを用いて、バドミントン共通の配球遷移・ラリー構造を学習した**基盤戦術ポリシー（Foundation Tactical Policy）**を事前学習する。
  2. 林丹・王適嫻の抽出データで選手固有ファインチューニング（Player-Conditioned Fine-Tuning）を実施し、少ない試合数でも過学習を抑えたデジタルツインを構築する。
  3. BadmintonDB（特定対戦カード特化）を「少数試合から選手固有性を再現できるか」の検証ベンチマーク（Ablation Study）として活用する。
  4. Phase 4 の 3D シミュレータにおいて、ShuttleSet22 ベースの現代トップ選手モデルと林丹・王適嫻デジタルツインを仮想対戦させ、時代間の戦術・物理差を定量比較する。
