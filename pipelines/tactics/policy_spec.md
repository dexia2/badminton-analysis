# 戦術方策パイプライン仕様書（ShuttleSet-3D / BST / CoachAI+ 時代別選手方策）

本仕様書は、映像解析・構造化ラリーデータ（**ShuttleSet 3D スキーマ**）から、骨格ベース・ストローク認識（**BST**）および **CoachAI+ 系模倣学習** を経て、3D シミュレータ（`sim/ARCHITECTURE.md`）上で動作する **時代条件付き選手方策（Era-Conditioned Player Policies）** を構築・評価するためのインターフェースと設計仕様を定義する。

---

## 1. エンドツーエンド データフロー

```mermaid
flowchart TD
    V["試合映像 (BWF 2008–2016 等)"] --> P["2D/3D 骨格推定 + シャトル追跡 + コート射影"]
    P --> BST["BST (骨格ベース・ストローク認識)"]
    P --> INV["3D空力逆ソルバ (shuttle_aerodynamics.py)"]
    BST --> SS3D["ShuttleSet-3D 統合データセット"]
    INV --> SS3D
    SS3D --> POL["CoachAI+ / 時代条件付き模倣方策 (BC + Offline RL)"]
    POL --> SIM["Stage 1–3 3Dシミュレータ実行 & What-If 検証"]
```

---

## 2. ShuttleSet-3D スキーマ仕様

標準の **ShuttleSet**（ショット単位テーブル）を後方互換のまま拡張し、3D 物理量・骨格特徴量・時代プロファイル識別子を統合した **ShuttleSet-3D** スキーマを定義する。座標系は `sim/physics/shuttle_aerodynamics.py` と同一の BWF コート中心右手系（単位: メートル）を用いる。

### 2.1 ショットレコード（`shots.parquet`）

| カラム名 | 型 | 由来 | 説明 |
| :--- | :--- | :--- | :--- |
| `match_id` | `string` | ShuttleSet | 試合一意ID（例: `2008_og_ms_final_ld_lcw`） |
| `rally_id` | `int32` | ShuttleSet | 試合内ラリー番号 |
| `ball_round` | `int16` | ShuttleSet | ラリー内の打球順（1始まり） |
| `player_id` | `string` | ShuttleSet | 打球選手ID |
| `era_policy_id` | `string` | 拡張 | 時代条件付きプロファイルID（例: `lin_dan_2012`） |
| `frame_num` | `int32` | ShuttleSet | インパクト時刻の映像フレーム番号 |
| `timestamp_s` | `float32` | 拡張 | ラリー開始からの経過秒数 |
| `shot_type` | `string` | ShuttleSet / BST | 標準ショット種別（セクション 3.2 参照） |
| `shot_type_conf` | `float32` | BST | BST によるショット分類信頼度 `[0, 1]` |
| `hit_pos_3d` | `float32[3]` | 拡張 | 3D 打点座標 `(x, y, z)`（`z` は 3D 骨格手首・ラケット長から推定） |
| `landing_pos_3d` | `float32[3]` | 拡張 | 3D 着弾／次打点座標 `(x, y, z)` |
| `init_vel_3d` | `float32[3]` | 逆ソルバ | `shuttle_aerodynamics.py` で復元した初速 `(vx, vy, vz)` [m/s] |
| `flight_time_s` | `float32` | 拡張 | 次打点または床着弾までの滞空時間 [s] |
| `net_clearance_m` | `float32` | 逆ソルバ | ネット通過時の上端クリアランス [m] |
| `apex_z_m` | `float32` | 逆ソルバ | 弾道最高点高さ [m] |
| `player_pos_xy` | `float32[2]` | ShuttleSet | 打球時の自選手コート座標 `(x, y)` |
| `opponent_pos_xy` | `float32[2]` | ShuttleSet | 打球時の相手選手コート座標 `(x, y)` |
| `balance_score` | `float32` | 骨格推定 | 体勢崩れ度 `[0, 1]`（0=完全安定、1=限界体勢） |
| `roundscore_A` / `B` | `int16` | ShuttleSet | ラリー開始時スコア |
| `clutch_index` | `float32` | 拡張 | クラッチ指標 `[0, 1]`（18点以降・デュース・接戦度） |
| `lose_reason` | `string` | ShuttleSet | ラリー終了理由（`in_play`, `winner`, `net_fault`, `out`, `unforced_error`） |

### 2.2 物理整合性バリデーション（逆ソルバ連携）

ShuttleSet-3D 生成時、全ショットに対して `solve_initial_velocity_for_flight_time`（または `estimate_initial_velocity`）を適用し、以下の品質ゲートを通過したサンプルを学習用に採用する。

- 復元位置誤差 `position_error < 0.05 m`
- 初速上限 `speed <= 135.0 m/s`（BWF 男子スマッシュ上限域の安全枠）
- `in_play` ショットについては `net_clearance_m >= -0.05 m`（ネットイン許容幅含む）

---

## 3. 骨格ベース・ストローク認識（BST）連携仕様

映像データに手動アノテーションが存在しない試合（特に 2008–2016 年代のアーカイブ映像）を自動ラベル化するため、**BST（Badminton Stroke Transformer）** を前段パイプラインとして統合する。

### 3.1 入力特徴量とモデル構造

- **時間窓**: インパクト中心に前後 $T = 30$ フレーム（30 fps 換算で 1.0 秒、60 fps 時は等間隔サンプリング）。
- **骨格ストリーム**: 骨盤中心正規化済み 2D/3D 関節座標（COCO 17 関節または SMPL 24 関節）＋関節速度＋ラケット保持手（利き手）の対コート相対高さ。
- **コンテキストストリーム**: 打球前後のシャトル相対軌跡（TrackNet 系出力）＋自他選手のコート正規化位置。
- **アーキテクチャ**: Spatial-Temporal Transformer Encoder（関節間アテンション → 時間軸アテンション）＋ Classification Head。

### 3.2 標準ショットタクソノミ（ShuttleSet 互換）

| カテゴリ | `shot_type` ID | 主な特徴・物理プロファイル |
| :--- | :--- | :--- |
| サービス | `short_service`, `long_service` | 低打点・ネット際またはバックライン奥 |
| オーバーヘッド攻撃 | `smash`, `half_smash`, `drop`, `slice_drop`, `clear`, `attacking_clear` | 高打点（`z > 2.2 m`）、急降下〜高弾道 |
| ネット・前衛 | `net_shot`, `cross_net`, `net_kill`, `push`, `rush` | 前衛低〜中打点、微小ネットクリアランス |
| 中衛・ドライブ | `drive`, `flat_lift` | 中打点・水平高速弾道 |
| 守備・ロブ | `lob`, `defensive_return`, `block` | 低打点からの回復・カウンター |

- **信頼度フィルタリング**: 推論確信度 `shot_type_conf < 0.65` のショットは弱教師重み減衰、または人手スポット監査キューへ送る。

---

## 4. CoachAI+ 系 時代条件付き模倣方策（Era-Conditioned Policy）

CoachAI+ の「ラリー状態遷移モデリング＋戦術価値評価」を 3D 物理シミュレータ向けに拡張し、**状態表現・行動表現・時代条件付け・学習手順** を以下のように定義する。

### 4.1 状態空間 $s_t$

時刻 $t$（打球直前）の観測を、直近 $H = 4$ ショットのシーケンスとして Transformer Policy に入力する。

- **空間・物理状態**: 自他コート座標、移動速度ベクトル、3D 打点位置 $\mathbf{p}_{\text{hit}}$、飛来シャトルの到達速度・入射角、体勢崩れ度 `balance_score`
- **ラリー履歴**: 過去 $H$ ショットの `(shot_type_id, landing_xy, flight_time_s, net_clearance_m)`
- **試合・生理コンテキスト**: スコア差、ゲーム番号、クラッチ指標 `clutch_index`、急性／慢性疲労度（Stage 1 ではラリー長・累積移動距離で近似）
- **条件付けベクトル**: 時代・選手埋め込み $e(\text{era\_policy\_id}) \in \mathbb{R}^{32}$ および対戦相手スタイル埋め込み

### 4.2 行動空間 $a_t$（階層的・確率的出力）

方策 $\pi_\theta(a_t \mid s_t, e)$ は、単一の決定論的ショットではなく「人間らしい戦術的揺らぎ」を再現するため、以下の結合分布を出力する。

1. **ショット種別**: カテゴリカル分布 $P(\text{shot\_type} \mid s_t, e)$
2. **目標着弾点 $(x^*, y^*)$**: ショット種別に条件付けた 2D ガウス混合分布（GMM / MDN、$K = 5$ 成分）
3. **弾道プロファイル**: 目標滞空時間 $T^*$ または打出し仰角 $\theta^*$ の条件付きガウス分布
4. **次回帰ポジション $(x_{\text{rec}}, y_{\text{rec}})$**: 打球後に戻るベース位置の 2D ガウス分布

> **物理実行可能性チェック**: サンプリングされた行動 $(x^*, y^*, T^*)$ は `shuttle_aerodynamics.py` の逆ソルバで検証され、物理的にネット通過不能・初速上限超過となる場合は体勢崩れ度に応じたフォールバック（ロブ／ブロック）またはミスイベントへ変換される。

### 4.3 学習パイプライン

1. **Pre-training（汎用 Behavior Cloning）**: ShuttleSet 全シングルス試合データでベース戦術 Transformer を事前学習（交差エントロピー損失＋着弾点 GMM 負の対数尤度）。
2. **Era-Conditioned Fine-tuning**: 対象選手・年代の試合データに対し、`era_policy_id` 埋め込みと LoRA / Adapter 層を学習（少数試合データでの過学習を防ぐため、KL 正則化 $\beta D_{\text{KL}}(\pi_\theta \| \pi_{\text{base}})$ を導入）。
3. **CoachAI+ ラリー価値関数・Offline RL 補正**: ラリー勝敗を末端報酬、相手への移動負荷・体勢崩れ誘発を中間シェーピング報酬とする価値関数 $V_\phi(s_t)$ を学習し、Advantage-Weighted Regression (AWR) により非現実的な自滅ショットを抑制しつつスタイル固有の勝負勘を保持する。

---

## 5. 時代条件付き選手プロファイル定義

初期ターゲットとして、男子・女子シングルスの戦術進化を比較・対戦シミュレーション可能な **5 つの時代プロファイル** を定義する。

| `era_policy_id` | 選手・対象年代 | 戦術アイデンティティ（再現すべき特徴） | 想定物理・行動バイアス（基準比） |
| :--- | :--- | :--- | :--- |
| `lin_dan_2008` | Lin Dan（2007–2009 / 北京五輪期） | 爆発的フットワークとジャンプスマッシュ主体の高速攻撃。ネット前から一気に主導権を奪う圧迫型。 | 移動速度・跳躍高：**最高** / スマッシュ比率：**高** / ラリーテンポ：**高速** |
| `lin_dan_2012` | Lin Dan（2011–2013 / ロンドン五輪期） | 攻撃力と配球コントロールの黄金バランス。緩急・ディセプションと終盤のギアチェンジ。 | 全指標が高水準で均衡 / クラッチ局面のミス率：**極小** / 配球エントロピー：**高** |
| `lin_dan_2016` | Lin Dan（2015–2016 / リオ五輪期） | 極限の省エネ・予測重視。高精度クリア・ドロップで相手を走らせ、守備からの精密カウンターを狙う。 | 最大スプリント抑えめ・反応予測：**高** / クリア・ドロップ比率：**高** / 疲労蓄積耐性：**高** |
| `wang_shixian_2011` | Wang Shixian（2010–2012 / 全英制覇期） | 女子シングルス屈指の前後揺さぶりと精密なネットプレイ・ヘアピン。ハイテンポな展開で相手を崩す。 | ネットクリアランス：**極小（高精度）** / 前後配球分散：**高** / フットワーク俊敏性：**高** |
| `wang_shixian_2014` | Wang Shixian（2013–2015 / 成熟期） | ラリーコントロールとコートカバレッジの深化。パワーヒッターに対するディフェンス〜カウンター戦術と安定配球。 | ラリー継続力・守備カバー：**高** / 強打被弾時のロブ・ブロック精度：**高** / 終盤安定性：**高** |

---

## 6. 評価指標（KPI）とシミュレータ推論インターフェース

### 6.1 オフライン／ロールアウト評価指標

- **ショット予測精度**: Top-1 / Top-3 ショット種別一致率、Brier Score
- **着弾点分布一致度**: 実試合とシミュレータ生成着弾点の 2D Wasserstein 距離 / MMD（ショット種別ごと）
- **ラリーマクロ統計**: ラリー長分布の KL ダイバージェンス、ウィナー／アンフォーストエラー比率、コート前後移動距離分布
- **スタイル識別精度（Style Fidelity）**: 実試合データで学習した時代識別器（例：`lin_dan_2008` vs `lin_dan_2016`）をシミュレータ生成ラリーに適用した際の正答率（目標 `>= 75%`）

### 6.2 シミュレータ連携 API（Python / ONNX 契約）

```python
class EraTacticalPolicy(Protocol):
    policy_id: str  # e.g. "lin_dan_2012"

    def sample_action(
        self,
        state: RallyState,
        temperature: float = 1.0,
        seed: Optional[int] = None,
    ) -> ShotAction:
        """Return shot_type, target_landing_xy, flight_profile, and recovery_xy."""
        ...
```

この契約により、Stage 1 の高速ロールアウト、Stage 2 のアバター可視化、Stage 3 の物理制御ツインのすべてから同一の時代別方策モジュールを透過的に呼び出すことができる。
