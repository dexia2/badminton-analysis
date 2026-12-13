# Badminton 3D CV — QA Anomaly Review UI

`pipelines/cv/scripts/qa_anomaly_flagger.py` が抽出した上位 5% の異常ラリー（`qa_queue.json`）を、最小限の人手コストで高速レビューするためのゼロビルド・単一 HTML ファイル型 QA ツールです。

外部 CDN やビルド手順は不要で、`pipelines/cv/qa_viewer/index.html` をブラウザで直接開くだけで動作します（初回起動時は 5 ラリー分のサンプルデータと `ShuttleSet-3D` 軌道が自動ロードされます）。

---

## 1. クイックスタート

1. `pipelines/cv/qa_viewer/index.html` をブラウザで開く（ローカルの `file://` でそのまま動作します）。
2. 必要に応じて以下のファイルを画面上へドラッグ＆ドロップ（またはヘッダーのボタンから選択）します。
   - **QA キュー JSON**（`qa_anomaly_flagger.py` の出力 `qa_review_queue.json` / `qa_queue.json`）
   - **ShuttleSet-3D JSON / JSONL**（任意：`docs/schema/shuttleset_3d_schema.json` 準拠のストローク配列。読み込むとコート上面図・側面高度プロット・ストローク一覧が表示されます）
   - **ローカル MP4 クリップ**（任意：0.25x / 0.5x スロー再生・1 フレーム送りに対応。`time_sec` を持つストローク行をクリックすると該当時刻へシークします）
3. 1 キー操作で判定を進め、完了後に **Export `qa_decisions.json`** をクリックして判定結果を保存します。

---

## 2. キーボードファースト QA ワークフロー

異常スコア（MAD 合成スコア・空気抵抗残差・欠損フレーム率・非物理速度ジャンプ・姿勢信頼度）と 2D コート／側面軌道プロット（異常ストロークを赤色ハイライト）を一目で確認し、手をキーボードから離さずに判定できます。

| キー | 動作 |
| :--- | :--- |
| `A` | **Approve**（学習データ採用：`human_verified`） |
| `R` | **Reject**（学習データ除外：`rejected`） |
| `F` | **Flag for Re-track**（再トラッキング対象：`needs_review`） |
| `N` / `→` | 次のラリーへ移動 |
| `P` / `←` | 前のラリーへ移動 |
| `/` | 任意メモ入力欄にフォーカス（`Enter` または `Esc` で確定してショートカット復帰） |

- デフォルトで **Auto-next** が有効になっており、`A` / `R` / `F` を押すと即座に次のラリーへ進みます。
- 判定途中の状態はブラウザの `localStorage` に自動保存されるため、誤ってリロードしても作業が失われません。

---

## 3. `qa_decisions.json` 出力フォーマット

`Export qa_decisions.json` で出力される JSON は、`docs/schema/shuttleset_3d_schema.json` の `qa_flags` 定義および後段の時代別事後分布推定（`fit_era_posteriors.py`）でのフィルタリングに直接利用できます。

```json
{
  "schema_version": "1.0.0",
  "exported_at_utc": "2026-12-13T07:05:00.000Z",
  "source_queue_file": "qa_review_queue.json",
  "summary": {
    "total_in_queue": 5,
    "reviewed": 5,
    "approved": 2,
    "rejected": 2,
    "retrack": 1,
    "pending": 0
  },
  "decisions": [
    {
      "match_id": "2012_london_olympics_ms_final_ld_lcw",
      "rally_id": "19",
      "set_id": 3,
      "source_file": "data/cv_rallies/2012_london_olympics_ms_final_ld_lcw/set3_rally19.json",
      "decision": "approve",
      "review_status": "human_verified",
      "include_in_training": true,
      "retrack_requested": false,
      "qa_flag_to_add": "verified_by_human",
      "composite_anomaly_score": 4.8921,
      "flag_reasons": [
        "high_drag_residual(0.642m)",
        "high_missing_frames(24.2%)",
        "velocity_jumps(3)"
      ],
      "note": "Net cord deflection caused residual spike; stroke labels OK",
      "decided_at_utc": "2026-12-13T07:04:12.000Z"
    }
  ]
}
```

### 各判定のマッピング仕様

| UI 判定 (`decision`) | `review_status` | `include_in_training` | `retrack_requested` | `qa_flag_to_add` |
| :--- | :--- | :---: | :---: | :--- |
| `approve` (`A`) | `human_verified` | `true` | `false` | `verified_by_human` |
| `reject` (`R`) | `rejected` | `false` | `false` | `excluded_from_training` |
| `retrack` (`F`) | `needs_review` | `false` | `true` | `null` |
