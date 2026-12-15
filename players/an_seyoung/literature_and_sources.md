# 安洗瑩 / 안세영（An Se-young）関連文献・記事・映像リソース一覧

ページを実際に開いて内容を確かめた出典だけを載せている（確認日：2026-12-15）。

- 引用の原文は `knowledge_base.jsonl` の `evidence_quote` にある。
- BWF のページは Cloudflare のため自動取得できず、ブラウザで表示して確認した。
- 確認の途中で、依頼時の要約と食い違う点が見つかった。各項目の「注意」に書いている。

---

## 1. 学術論文

### 1.1 安洗瑩を直接の分析対象とした論文

1. **Yuan H, Wang Y, Yang K, Bin Y（2024）**
   - **題名**：*Prediction model and technical and tactical decision analysis of women's badminton singles based on machine learning*
   - **掲載誌**：PLoS ONE 19(11): e0312801（2024-11-14）、DOI `10.1371/journal.pone.0312801`、CC BY 4.0
   - **URL**：https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0312801
   - **データ**：2023 年の対世界 2〜5 位（陳雨菲・山口茜・戴資穎・マリン）18 試合から 10 試合を選んで分析。記録時間は計 10 時間 32 分で、実プレー時間は 140 分 49 秒。
   - **入力**：打数、得失点時の落下エリア、最後の 3 打の技術とエリア、サーブのエリア。
   - **手法と結果**：決定木・ランダムフォレスト・XGBoost・SVM・KNN を比べ、RBF カーネルの SVM が正解率 87.5% で最も高かった。
   - **主な数値**
     - 得点ラリーの 61% が多球ラリー（失点ラリーでは 53%）。
     - 失点ラリーでは、相手がサーブレシーブ局面で得点する割合が 17%。
     - 最後から 2 打目：得点ラリーはクリア/ロブ 26%・スマッシュ 14%・ドロップ 11%・ネットキル 9%。失点ラリーはブロック 20%・ロブ 22%。
     - 後方からの組み立ての 60% が、ロブやハイクリアを通じて得点につながる。
   - **注意**
     - 「失点はサーブレシーブ 17%・受動的ブロック 20%」という要約は不正確。
       - 17% は相手の得点経路（サーブレシーブ局面）の割合である。
       - 20% は失点ラリーの最後から 2 打目に占めるブロックの割合である。
       - 「受動的（passive）」という語は論文に出てこない。
     - 表 4 と本文で、決定木と XGBoost の正解率（56.25% / 62.5%）が入れ替わっている。
     - 図のキャプションで名前が "An So-young" と誤記されている。

2. **李传升, 李晓倩, 徐志华（2024）**
   - **原題**：《羽毛球女子单打运动员陈雨菲、安洗莹、戴资颖的技术对比研究》
   - **掲載誌**：体育科学进展 12(2): 362–372、DOI `10.12677/aps.2024.122052`（池州学院体育学院）
   - **URL**：https://pdf.hanspub.org/aps2024122_113080981.pdf
   - **データ**：6 試合 15 ゲーム。安洗瑩が出た試合は 2023 年アジア大会決勝（対陳雨菲）、インドネシア OP 準決勝（対陳雨菲・敗戦）、中国 OP（対戴資穎）、韓国 OP 決勝（対戴資穎）。
   - **主な記述**
     - 前衛の配分：ロブ 55%・ヘアピン 34%・クロスネット 9%。
     - サーブ：前方の 1 番・5 番エリアへのバックハンドが中心。
     - 非強制ミスが少ない。
     - 中央へ積極的に戻るところを、ネット前の対角で逆手に取られる。
     - 決定打はクロスのカットスマッシュ。
     - 後方の能力が高いので、相手に球を上げさせるべき。
   - **注意**
     - ページ範囲は 362–370 ではなく 362–372。
     - アジア大会決勝の日付が「2023.1」とあるが、実際は 2023 年 10 月。
     - ヘアピンの割合が本文では 34%、表 3 では 36% で一致しない。

3. **石晏勇（2024）**
   - **原題**：《2023年世界羽毛球锦标赛女子单打半决赛安洗莹与陈雨菲的技战术对比分析》
   - **掲載誌**：体育科技文献通报 32(6): 11–13、DOI `10.19379/j.cnki.issn.1005-0256.2024.06.004`
   - **URL**：https://search.napstic.cn/literature/periodical/010tykjwxtb202406004
   - 要旨だけ確認した。体力と多球ラリーの中で得点機会を見つける力で、陳雨菲を上回ったとしている。

4. **蒋明旭, 张杰, 吴正杨（2024）**
   - **原題**：《2024年巴黎奥运会羽毛球赛女子单打冠亚军技战术分析》
   - **掲載誌**：体育科技文献通报 32(11): 6–8, 16、DOI `10.19379/j.cnki.issn.1005-0256.2024.11.002`
   - **URL**：https://search.napstic.cn/literature/periodical/010tykjwxtb202411002
   - 要旨だけ確認した。多球ラリーの中で緩急を変え、クリアとドロップを組み合わせ、ラウンドからのクロススマッシュで決めるとしている。
   - 要旨の原文を取得できなかったため、知識ベースには入れていない。

5. **郭庆凯（2024）**
   - **原題**：《"冠军环境"视域下羽毛球女子单打运动员安洗莹的制胜规律研究》
   - **掲載誌**：体育科技文献通报 32(1): 60–62, 130、DOI `10.19379/j.cnki.issn.1005-0256.2024.01.016`
   - **URL**：https://search.napstic.cn/literature/periodical/010tykjwxtb202401016
   - 要旨だけ確認した。当時の上位 5 人（陳雨菲・戴資穎・山口茜・マリン）に勝つパターンを分析しており、対象は PLOS ONE 論文と同じ顔ぶれ。

6. **刘浩然, 李欣怡（2024）**
   - **原題**：《第19届杭州亚运会羽毛球比赛陈雨菲与安洗莹技战术对比分析》
   - **掲載誌**：当代体育科技 14(5): 20–22、DOI `10.16655/j.cnki.2095-2813.2024.05.006`
   - **URL**：https://search.napstic.cn/literature/periodical/010ddtykj202405006
   - 要旨だけ確認した。陳雨菲のサーブはロブを中心に返し、相手の後方からの攻撃を抑え、ミスを少なくしたとしている。

7. **Yeoh Shaun Wei Jiun（2025）**
   - **題名**：*Analysis of Technical Variables and Tactical Play for Badminton Women's Singles Player An Se Young*
   - **種別**：TAR UMT の学部卒業研究（査読なし）
   - **URL**：https://eprints.tarc.edu.my/33892/
   - 要旨だけ確認した。3 大会でプッシュが最も多く、狙うエリアは 8・5・4・10 番の順だった。
   - 査読がないため、知識ベースには入れていない。

### 1.2 見つからなかったもの

- 安洗瑩を扱った韓国 KCI の論文は見つからなかった。koreascience の PDF（JAKO202427843208569）は開けず、内容を確認できなかった。

---

## 2. 指導者・本人の発言（一次に近い記事）

1. **BWF「A Vantage Point Like No Other」**（Dev Sukumar、2026-12-08）
   - イ・ヒョニルコーチへの取材。
   - **URL**：https://bwfworldtourfinals.bwfbadminton.com/news-single/2026/12/08/an-carries-her-own-thoughts-into-training
   - 練習の主眼は、相手を多く動かして自分は動かないこと。相手の不意を突く球を常に考えている。
   - 2026 年全英決勝は、試合中に戦術で上回られた。
   - WTF 前の時点で 72 戦 71 勝、55 連勝。

2. **연합뉴스 via 서플「코트 곁에서 본 '최강' 안세영…이현일 코치가 짚은 독주의 비결」**（오명언、2026-12-13）
   - **URL**：https://supple.kr/news/cmxkyx4g9l182vrxh0tuoywo8
   - 相手の体力を削りつつ自分の体力を温存する、効率の良いプレーを重視している。
   - 強いスマッシュより、攻撃するタイミングを重視している。

3. **Korea Times「'It's about who can wait longer'…」**（韓国日報の AI 翻訳、2026-11-30）
   - **URL**：https://www.koreatimes.co.kr/sports/20261130/its-about-who-can-wait-longer-badminton-no-1-an-se-young-reveals-winning-strategy
   - 本人の言葉。我慢比べであり、相手のリズムを崩して勝つ競技だと語っている。

4. **BWF「India Open: An Still in Pursuit of Perfection」**（Tanmoy Mookherjee、2026-01-17）
   - **URL**：https://bwfworldtourfinals.bwfbadminton.com/news-single/2026/01/17/india-open-an-still-in-pursuit-of-perfection/
   - インタノンの言葉。安洗瑩は相手ごとにスタイルを変え、弱点を突いてくる。

5. **BWF「An Seyoung Looks to Bolster Attack」**（Dev Sukumar、2022-03-31）
   - **URL**：https://bwfworldtourfinals.bwfbadminton.com/news-single/2022/03/31/an-seyoung-looks-to-bolster-attack
   - 本人が「弱点は攻撃」と述べている。攻撃強化の前の基準になる記事。

## 3. メディアの戦術分析

1. **India Today「Racket Science: Inside An Se Young's extraordinary badminton dominance」**（Akshay Ramesh、2026-10-31）
   - **URL**：https://www.indiatoday.in/sports/badminton/story/an-se-young-profile-badminton-unbeatable-great-south-korea-3029189-2026-10-31
   - 早い準備と体勢の安定。長いラリーを組み立てる力。スマッシュは強さより配球の精度。風に関係なくクリアの深さを保てる。
   - 解説はヴィマル・クマールとアビジート・クルカルニ。
   - **注意**：全英決勝で止まった連勝を 37 としているが、Wikipedia では 36。

2. **BWF「An Se Young's Epic Quest Ends」**（Dev Sukumar、2026-12-11）
   - **URL**：https://bwfworldtourfinals.bwfbadminton.com/news-single/2026/12/11/ans-epic-quest-ends
   - WTF グループ最終戦で王祉怡に 11-21, 15-21 で敗れ、57 連勝が止まった。シーズン 75 戦で 2 敗目だった。
   - **注意**：記事は「Group A」としているが、BWF の選手ページの表示は「GROUP B」。

3. **엑스포츠뉴스**（윤준석、2026-10-29。Sportstar（インド）の分析の要約）
   - **URL**：https://www.xportsnews.com/article/2212883
   - 相手を一角へ追い込んでから、もう一度同じ側へ動かす配球。クロスのドロップや強打で決める。
   - Sportstar の元記事は見つからなかった。

4. **더팩트 유병철 コラム「안세영의 진화가 무서운 이유」**（2026-08-25）
   - **URL**：https://news.tf.co.kr/read/ogmeta/2357426.htm
   - 長いラリーで耐える型から、緩急の調整と速い攻撃転換で試合を短くする型へ移りつつある、という見方。

## 4. 公式プロフィール・記録

- **BWF 選手ページ**：https://bwfbadminton.com/player/87442/an-se-young
  - 身長 170、右利き、Gwangju、世界ランク 1 位、賞金総額 $3,219,116 と表示されている。
  - 生年月日・コーチ・タイトル数は表示されない。
- **Wikipedia**：https://en.wikipedia.org/wiki/An_Se-young（2026-12-13 版）
  - 生年月日 2002-02-05、コーチはイ・ヒョニル、通算 432 勝 75 敗、49 タイトル（ワールドツアー 42）。
  - 2025 年と 2026 年はそれぞれ 11 タイトル。
  - 世界選手権は 2023 年金・2025 年銅・2026 年金。

## 5. 映像（解析用の公式フルマッチ）

- 6 試合とも公式チャンネル（Olympic Games / BWF TV）に 1080p で上がっていることを、yt-dlp のメタデータで確かめた。
- スコアは Wikipedia の記録で確かめた（`match_catalog.csv`）。

| match_id | 試合 | URL | 長さ |
| --- | --- | --- | --- |
| ASY_2024_OG_F | パリ五輪決勝 vs 何冰嬌 | https://www.youtube.com/watch?v=tGTCaUf-LN4 | 1:08:29 |
| ASY_2026_WC_SF | 2026 世界選手権準決勝 vs 王祉怡 | https://www.youtube.com/watch?v=7XPUAD74usE | 1:13:05 |
| ASY_2026_WC_F | 2026 世界選手権決勝 vs 山口茜 | https://www.youtube.com/watch?v=99riPBazzfk | 1:10:30 |
| ASY_2026_IDO_SF | 2026 インドネシア OP 準決勝 vs 陳雨菲 | https://www.youtube.com/watch?v=hIU_wZ5yEq4 | 1:29:15 |
| ASY_2024_MAS_F | 2024 マレーシア OP 決勝 vs 戴資穎 | https://www.youtube.com/watch?v=Q80LBwN35i0 | 1:11:10 |
| ASY_2025_AE_F | 2025 全英 OP 決勝 vs 王祉怡 | https://www.youtube.com/watch?v=XOmknKbM0Jw | 1:57:50 |

**フットワーク解説動画**
- M K Dan「An Se Young's Footwork Mechanics | 4 Things to Copy」（2026-10-24、5:01）：https://www.youtube.com/watch?v=kZ0g1pU--BM
- 存在は確認したが、字幕は未取得。`pipelines/corpus/fetch_subtitles_and_meta.py` で字幕を取得してから知識ベースに入れる候補。

## 6. 知識ベースの更新手順

1. 字幕や論文の本文を `work/corpus/raw/` に取得する（`fetch_subtitles_and_meta.py`）。
2. `extract_structured_insights.py --player-hint an_seyoung` で候補を抽出する。時代 ID は `an_seyoung_2024` / `an_seyoung_2026` / `general`。
3. `merge_knowledge_base.py` で、引用が原文にそのまま含まれるかを確かめてから `players/an_seyoung/knowledge_base.jsonl` に追加する。
