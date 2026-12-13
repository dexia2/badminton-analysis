# badminton-analysis

王適嫻（Wang Shixian）および林丹（Lin Dan）の競技データ・一次資料・試合映像を体系的に収集・解析し、最終的に **3D試合シミュレーション（デジタルツイン）** レベルの理解と再現を目指すプロジェクトリポジトリ。

## 4層アーキテクチャ

1. **Layer 1: 知識・戦績コーパス (`players/`)**
   - 時代・スタイル区分、代表試合カタログ（固定カメラ高画質優先）、学術論文・指導理論・証言の構造化アーカイブ。
2. **Layer 2: 2D→3D物理・骨格抽出 (`pipelines/cv/`)**
   - コートHomography、TrackNetV3/V4（シャトル2D追跡＋補完）、MonoTrack/Adapted-HitNet（打点検出・3D軌道復元）、GVHMR（世界座標SMPL 3D骨格復元）。
3. **Layer 3: 戦術・意思決定モデル (`pipelines/tactics/`)**
   - ShuttleSet互換の3D拡張1打単位スキーマ、骨格ベース球種分類（BST等）、CoachAI+系の模倣学習による選手固有方策 $\pi(a \mid s)$。
4. **Layer 4: 3D試合シミュレーション (`sim/`)**
   - 3Dシャトル空力物理＋選手移動到達限界＋学習済み方策＋3Dリプレイ/仮想対戦ビューア。

## ディレクトリ構成（計画）

```text
badminton-analysis/
├── docs/                  # ロードマップ・データスキーマ・検収フロー
├── players/
│   ├── lin_dan/           # 林丹：時期区分・試合カタログ・論文/技術プロファイル
│   └── wang_shixian/      # 王適嫻：時期区分・試合カタログ・論文/技術プロファイル
├── pipelines/
│   ├── cv/                # 映像収集・ラリー分割・TrackNet/MonoTrack/GVHMRパイプライン
│   └── tactics/           # ShuttleSet互換変換・球種分類・模倣学習
└── sim/                   # 3D空力物理・戦術シミュレータ・3Dビューア
```
