# 別の PC で作業を続けるための手順

コードと文書は GitHub にあります。動画・フレーム・アバター・モデルなど Git に入れない作業ファイル（`work/`）は、手元の非公開バックアップ（rclone で Dropbox / Google Drive にコピー）から戻します。

## 1. リポジトリを取得する

```bash
git clone https://github.com/dexia2/badminton-analysis.git
cd badminton-analysis
python3 scripts/run_e2e_smoke.py      # 標準ライブラリだけで 11/11 PASS になること
```

## 2. 作業ファイル（`work/`）を戻す

バックアップの置き場所は `<remote>:badminton-analysis-backup/` で、次の 3 つに分かれています。

| バックアップ側 | 戻し先 |
| --- | --- |
| `work/` | `work/` |
| `work_pilot/` | `work_pilot/` |
| `claude_memory/` | Claude Code のプロジェクトメモリ（下記） |

```bash
brew install rclone
rclone config                       # dropbox / gdrive のリモートを作る（ブラウザで本人が認証）
rclone copy dropbox:badminton-analysis-backup/work       work       --transfers 4 -P
rclone copy dropbox:badminton-analysis-backup/work_pilot work_pilot --transfers 4 -P
```

- 合計は約 6 GiB で、そのうち約 3.6 GiB が `work/raw_videos/` です。必要なものだけ戻すには、たとえば `.../work/avatar_lhmpp` のようにパスを絞って指定します。
- Google Drive から戻す場合は `dropbox:` を `gdrive:` に読み替えます。rclone 共有の client_id は廃止予定なので、新しく作るなら自分の client_id を使ってください。
- バックアップ用のスクリプトとフィルタは `work/backup/backup.sh` と `work/backup/filter.txt` にあります（`work/` と一緒に戻ります）。コピーするだけで、リモート側のファイルは消しません。共有リンクも作りません。

### バックアップに入れていないもの（新しい PC で作り直す）

| もの | 作り直し方 |
| --- | --- |
| `work/.venv` | 下記 3. |
| `work/frames/`、`*.tar`、`colab_cli/`、`colab_bundle/` | 必要になったときにスクリプトで再生成する |
| SMPL / SMPL-X の重み | 再配布できないため、公式サイトでライセンスに同意して取得する。置き場所は任意で、`SMPLX_NEUTRAL_NPZ=/path/to/SMPLX_NEUTRAL.npz` で指定する |

## 3. Python 環境（Mac）

```bash
python3 -m venv work/.venv
work/.venv/bin/pip install numpy scipy pillow opencv-python torch torchvision ultralytics mlx-whisper
brew install yt-dlp ffmpeg gh
```

- 主な CLI スクリプトは標準ライブラリだけで動きます。
- 上の venv は、フレーム選定（YOLOv8-pose）、アバター書き出し、字幕の文字起こしで使います。
- Colab で動かす GPU 処理（GVHMR、LHM++）の依存は、`pipelines/cv/requirements.txt` と `pipelines/avatar/colab/` に入っています。

## 4. 重みとモデル

- **GVHMR のチェックポイント**: 自分の Google Drive に置き、Colab から drivemount で読み込みます。
- **LHM++ の重み**: Colab 上で `pipelines/avatar/colab/download_weights.sh` を実行して公式配布元から取得します。
- **YOLO の重み**: `work/models/` に入っています（Ultralytics 公式）。

## 5. ビューア

```bash
python3 -m http.server 8777 --bind 127.0.0.1
# http://127.0.0.1:8777/sim/viewer/avatar_studio.html?a=lin_dan&am=1&b=wang_shixian
```

`work/avatar_lhmpp/web/` が戻っていれば、アバターを再生できます。

## 6. Claude Code のメモリ（任意）

バックアップの `claude_memory/` を、新しい PC のプロジェクトメモリのフォルダへコピーします。

- フォルダは `~/.claude/projects/<リポジトリの絶対パスの / を - にした名前>/memory/` です。
- 作業の経緯は `work/SESSION_LOG.md` にまとまっています。

## 守ること（再掲）

- `work/` の中身、選手画像、アバター、PLY、重みは Git に入れません。このリポジトリは公開です。
- フレームなどを公開サービスへアップロードしません。処理は手元の Mac と自分の Colab だけで行います。
