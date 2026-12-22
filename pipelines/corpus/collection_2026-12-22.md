# 情報収集 第一弾: 発見リストと出典一覧（2026-12-22）

林丹・王適嫻・安洗瑩について、学術論文・一次証言/敗戦対策・解説動画/フルマッチ実況の候補を集めた一覧。
取り込み済みの知見は各選手の `knowledge_base.jsonl` と `era_parameters_prior.json` の `literature_anchors` にある。
動画・音声・字幕ファイルはリポジトリのルールどおりコミットしていない（`work/` のみ）。

## 注意

- YouTube字幕は yt-dlp で元言語トラック（`*-orig`）のみ取得確認済み（2本）。自動翻訳トラックは HTTP 429 になることがある。
- Bilibili は検索APIが HTTP 412 で弾かれるため、本文取得はログイン済みChrome＋Whisper経路が前提。
- 学術論文は選手個人名の定量研究が英語圏にほぼ無く、プール値・集団統計が中心。個人値として読まないこと。
- 候補は既存KB・match_catalog の出典と重複照合済み（2026-12-22時点）。

## 学術論文（21件）

| 年 | 論文 | DOI/URL | 関係する選手・時代 |
|---|---|---|---|
| 2015 | Changes in the Game Characteristics of a Badminton Match: A Longitudinal Study through the Olympic Game Finals Analysis in Men's Singles (Laffaye G, Phomsoupha M, Dor F) | https://pmc.ncbi.nlm.nih.gov/articles/PMC4541123/ | lin_dan (2008/2012 Olympic finals pooled both finalists); era baseline |
| 2014 | Notational comparison of men's singles badminton matches between Olympic Games in Beijing and London (Abián P, Castanedo A, Feng XQ) | 10.1080/24748668.2014.11868701 | lin_dan era (Beijing 2008 vs London 2012 MS, 20 games each) |
| 2013 | Temporal and notational comparison of badminton matches between men's singles and women's singles (Abian-Vicen J, Castanedo A, Abián P) | 10.1080/24748668.2013.11868650 | lin_dan / wang_shixian era baseline (Beijing 2008, 10 MS + 10 WS matches) |
| 2020 | Changes in Duration and Intensity of the World's Top-Level Badminton Matches: A Consideration of the Increased Acute Injuries among Elite Women's Singles Players (Iizuka T, Hirano K, Atomi T) | 10.3390/sports8020019 | wang_shixian (2007-2017 WS trend) / an_seyoung (pre-era WS baseline); also MS tables |
| 2019 | Statistical Differences in Set Analysis in Badminton at the RIO 2016 Olympic Games (Torres-Luque G, Fernández-García ÁI, Blanca-Torres JC) | 10.3389/fpsyg.2019.00731 | lin_dan_2016 / wang_shixian_2014 era (Rio 2016, 125 MS sets, 108 WS sets) |
| 2020 | Statistical Comparison of Singles Badminton Matches at the London 2012 and Rio De Janeiro 2016 Olympic Games (Torres-Luque G, Blanca-Torres JC, Cabello-Manrique D) | 10.2478/hukin-2020-0046 | lin_dan (2012/2016) / wang_shixian era WS |
| 2019 | Performance Differences of Temporal Parameters and Point Outcome between Elite Men's and Women's Badminton Players According to Match-Related Contexts (Gomez MÁ, Rivas F, Connor JD) | 10.3390/ijerph16214057 | all three: population rally-length distribution by match duration class (60 MS + 60 WS matches) |
| 2020 | Long rallies and next rally performances in elite men's and women's badminton (Gomez MA, Leicht AS, Rivas F) | 10.1371/journal.pone.0229604 | all three: long-rally tail definition and next-rally fatigue effect (2015 Super Series/Worlds) |
| 2021 | The Influence of Technical and Contextual Variables of the Last Stroke on Point Outcome in Men's and Women's Singles Badminton (Sheng Y, Yi Q, Gómez-Ruano MÁ) | 10.3389/fpsyg.2021.802179 | all three: last-stroke winner/error structure (2018-2019, 100 matches) |
| 2025 | Predicting badminton outcomes through machine learning and technical action frequencies (Sheng Y, Liu C, Yi Q) | 10.1038/s41598-025-87610-7 | an_seyoung era population (international 2019-2023, 23 technical actions; not An-specific) |
| 2024 | Performance of Elite Women's Singles Badminton Players: The Influence of Left-Handed Players (Zhang Y, Leng B) | 10.5114/jhk/172783 | wang_shixian / an_seyoung (right-handed WS vs left-handers); technique-frequency baseline for WS |
| 2020 | Serving Patterns of Women's Badminton Medalists in the Rio 2016 Olympic Games (Gómez-Ruano MÁ, Cid A, Rivas F) | 10.3389/fpsyg.2020.00136 | wang_shixian era WS service baseline (Rio 2016 medalists, 14 matches, 1052 rallies) |
| 2023 | ShuttleSet: A Human-Annotated Stroke-Level Singles Dataset for Badminton Tactical Analysis (Wang WY, et al.) | 10.1145/3580305.3599906 | an_seyoung era / general: stroke-level prior estimation source (2018-2021 top singles) |
| 2025 | Characteristics of split-step skills of the world's top athletes in badminton (Shishido H, Nishijima T) | 10.1371/journal.pone.0316632 | lin_dan footwork prior analogue (2023 Worlds MS top-4, forehand rear-court movement) |
| 2025 | Using Inertial Measurement Units to Quantify External Load in Men's Singles Badminton Matches: Insights from Set Outcomes and Score Gaps (Guo Z, Jiang L, Liu C) | 10.52082/jssm.2025.901 | lin_dan economy-of-movement analogue (18 highly trained MS players, 110 sets) |
| 2026 | Shuttlecock velocity decay after smash and slice shots in badminton (Collet E) | 10.1088/1402-4896/ae5361 | all three: smash/slice flight physics; left-handed slice spin (lin_dan) and reverse slice (wang/an) |
| 2015 | The science of badminton: game characteristics, anthropometry, physiology, visual fitness and biomechanics (Phomsoupha M, Laffaye G) | 10.1007/s40279-014-0287-2 | all three: review-level temporal/physiological baseline |
| 2003 | Analysis of the characteristics of competitive badminton (Cabello Manrique D, González-Badillo JJ) | 10.1136/bjsm.37.1.62 | pre-2006 scoring baseline only (1999 Spanish International, 11 international players, 14 samples) - use as historical contrast, not era prior |
| 2025 | Match-play data according to playing categories in badminton: a systematic review (Winata B, Brochhagen J, Apriantono T) | 10.3389/fspor.2025.1466778 | all three: category-difference effect sizes, sanity check MS vs WS priors |
| 2024 | Metabolic profile in elite badminton match play and training drills (Edel A, Vuong JL, Kaufmann S) | 10.1002/ejsc.12196 | fatigue_resistance_index context (11 male + 5 female elite, training matches) |
| 2025 | Comparison of the temporal and technical-tactical characteristics in badminton men's singles under different competition formats (Zhao Y, Zhu A, Zhang S) | 10.3389/fpsyg.2025.1634776 | general MS (2024 World Youth; 21-pt vs 11-pt relay) - format sensitivity, not elite-adult prior |

数値の要旨は `era_parameters_prior.json` の `literature_anchors` に、定義差・プール値の注記付きで取り込んだ。

## 一次証言・敗戦/対策（20件）

| ID | 選手 | 種別 | 題目 | 出典 |
|---|---|---|---|---|
| an-01 | an_seyoung | 一次証言 | 攻撃は「置き換え」ではなく「追加」— ウェイトと攻撃開始タイミング | [The Straits Times（Olympics.comインタビュー引用）](https://www.straitstimes.com/sport/discipline-the-key-to-badminton-queen-an-se-youngs-record-haul-of-10-titles) 2025-11-28 |
| an-02 | an_seyoung | 一次証言 | スタイル変更は「進行中」— 中国マスターズ優勝直後も本人が不安を吐露 | [The Straits Times](https://www.straitstimes.com/sport/seventh-title-of-2025-but-not-seventh-heaven-yet-for-badminton-world-no-1-an-se-young) 2025-09-21 |
| an-03 | an_seyoung | 敗戦分析 | 2025世界選手権準決勝 陳雨菲戦 15-21,17-21 — フォア側を突かれ自滅 | [Xinhua](https://english.news.cn/20250831/0fa8e0e1912a47abaa04d0c31fa82fbc/c.html) 2025-08-31 |
| an-04 | an_seyoung | 対策 | 山口茜の対策転換 — ラリー勝負を捨て攻撃継続で韓国OP決勝勝利（2025） | [BWF World Tour公式](https://bwfworldtour.bwfbadminton.com/news-single/2025/09/28/korea-open-yamaguchi-eclipses-home-icon) 2025-09-28 |
| an-05 | an_seyoung | 対策 | 王祉怡 2026全英決勝勝利 — 軌道を絞り多球ラリーを最後まで耐える | [BWF World Tour公式](https://bwfworldtour.bwfbadminton.com/news-single/2026/03/09/wang-zhi-yi-triumph-of-tenacity) 2026-03-09 |
| an-06 | an_seyoung | 一次証言 | 男子選手とのスパーリングで攻撃化 — 守備・体力は維持が前提（2026年初） | [Archysport（OSEN報道・BWF TVインタビューの二次報道）](https://www.archysport.com/2026/01/ahn-se-young-attack-focus-training-with-male-athletes-bwf-interview/) 2026-01 |
| an-07 | an_seyoung | 対策 | 王祉怡 2026 WTFで57連勝を止める — リード時・多球・体力限界局面まで想定した準備 | [Chosun English（OSEN）](https://www.chosun.com/english/sports-en/2026/12/13/GNAW3MY57RBWHC2VGHEHDPDEZM/) 2026-12-13 |
| lin-01 | lin_dan | 一次証言 | アクセルセン証言 — 林丹はラリー型で、李宗偉より『まだ戦えた』 | [Stadium Astro（アクセルセンTwitch Q&A）](https://english.stadiumastro.com/sports-badminton/axelsen-it-was-harder-play-chong-wei-compared-lin-dan-273980?amp=1) 2024-09-30 |
| lin-02 | lin_dan | 敗戦分析 | リオ2016準決勝 李宗偉戦 21-15,11-21,20-22 — 第2ゲームの温存と20-20のネットミス | [BWF Olympics公式](https://olympics.bwfbadminton.com/news-single/2016/08/19/lin-dan-dethroned-mens-singles-semi-finals-rio-2016/) 2016-08-19 |
| lin-03 | lin_dan | 敗戦分析 | 2017世界選手権決勝 アクセルセン戦 20-22,16-21 — ゲームポイントのミスが圧力を反転 | [Xinhua](http://big5.news.cn/gate/big5/www.xinhuanet.com//english/2017-08/28/c_136560565.htm) 2017-08-28 |
| lin-04 | lin_dan | 一次証言 | 対戦相手4人の証言 — 2009-10年に爆発型からラリー型へ、弱点はバック側守備 | [The New Indian Express](https://www.newindianexpress.com/sport/other/2020/Jul/07/he-was-the-shoaib-akhtar-of-the-badminton-world-indian-shuttlers-all-praise-for-lin-dan-2166692.html) 2020-07-07 |
| lin-05 | lin_dan | 敗戦分析 | 2018世界選手権 石宇奇戦 15-21,9-21 — 世代交代圧力下の大敗 | [The Straits Times（AFP）](https://www.straitstimes.com/sport/badminton-proud-lin-dan-vows-to-plough-on-after-crushing-defeat) 2018-08-02 |
| lin-06 | lin_dan | 一次証言 | 引退声明とBWF評 — 痛みと怪我、30代でも若手を上回る技巧 | [BWF公式](https://bwfbadminton.com/news-single/2020/07/04/lin-dan-calls-it-a-day) 2020-07-04 |
| wang-01 | wang_shixian | 敗戦分析 | 2013世界選手権 シンドゥ戦 18-21,17-21 — 長いラリー型を『攻撃的だが賢く』崩す | [Pune Mirror](https://punemirror.com/news/the-new-world-order/) 2013-08 |
| wang-02 | wang_shixian | 敗戦分析 | 2014世界選手権 シンドゥ戦 21-19,19-21,15-21 — 終盤バックハンドを狙われ4連続失点 | [IBTimes India](https://www.ibtimes.co.in/badminton-world-championships-results-sindhu-guarantees-bronze-saina-suffers-another-quarterfinal-607938) 2014-08-29 |
| wang-03 | wang_shixian | 一次証言 | 陳金コーチ証言（2015全英後）— マリンは女子男性化の代表、王は『急ぎ』が課題 | [新浪体育（『羽毛球』誌2015年第4期転載）](http://sports.sina.com.cn/2015-05-29/doc-icczmvup2506892.shtml) 2015-05-29 |
| wang-04 | wang_shixian | 敗戦分析 | 2015世界選手権8強 マリン戦敗退と中国勢全滅 — 『打法が遅れている』 | [新浪体育](http://sports.sina.com.cn/others/badmin/2015-08-16/doc-ifxfxrai1679010.shtml) 2015-08-16 |
| wang-05 | wang_shixian | 敗戦分析 | 2015フランスOP決勝 マリン戦 18-21,10-21 — 爆発力にエラーを強いられる | [YONEX公式ブログ](https://www.yonex.com/blogs/badminton/yonex-french-open-2015-lee-chong-wei-and-carolina-marin-dominate-in-paris) 2015-10 |
| wang-06 | wang_shixian | 対策 | 2016ユーバー杯 マリン戦87分逆転勝ち — 拖（引きずり込む）が効く条件と本人の対策意識 | [e南洋](https://www.enanyang.my/news/20160519/Sport/12540) 2016-05-19 |
| wang-07 | wang_shixian | 敗戦分析 | リオ周期の構造分析 — 攻撃が鋭くなく拉吊中心のまま速度力量時代に取り残される | [界面新闻](https://www.jiemian.com/article/638353.html) 2016-05-05 |

全件をKBスキーマへ変換して各選手の `knowledge_base.jsonl` に追加済み。

## 解説動画・フルマッチ実況候補（37件）

### 次回取得の優先順位（2026-12-22 レビュー反映）

- **スキップ（取り込み済み）**: VC05・VC11 は本PRで `badminton_cowork` 経由で `players/an_seyoung/knowledge_base.jsonl` に取り込み済みのため、次回のVM取得対象から外す（下表の想定用途欄に「スキップ」と明記）。
- **除外**: VC12 等のAI生成風チャンネルは根拠照合コストが高いため取得対象から外す。
- **優先（YouTube・高優先＋未収録に絞る）**: 韓国語解説 VC01〜VC04、BWF本人企画 VC13、フルマッチ実況 VC18〜VC21・VC27・VC32〜VC33。
- **Mac側経路（ログイン済みChrome＋Whisper）**: Bilibili の VC15〜VC17・VC23〜VC24・VC31。VMでは取得しない。

| ID | 選手 | 種別 | 言語 | 優先 | タイトル | チャンネル | 字幕 | 想定用途 | URL |
|---|---|---|---|---|---|---|---|---|---|
| VC01 | an_seyoung | 技術解説 | ko | 高 | 배드민턴 네트 앞 싸움의 종결자! 안세영 선수의 #크로스헤어핀 #스핀헤어핀 ㅣ 배드민턴 14편 | 건강의 벗 | 確認済: ko-orig自動字幕取得・保存済 | KB拡充（ネット前・ヘアピン） | https://www.youtube.com/watch?v=GXlUIBrW_pA |
| VC02 | an_seyoung | 技術解説 | ko | 高 | '76승 레전드' 이용대도 탐내는 안세영 기술 "풋워크!" / JTBC 뉴스룸 | JTBC 뉴스룸 | 不明（ko-orig要確認） | KB拡充（最小フットワーク） | https://www.youtube.com/watch?v=U6Sh-AQPtzw |
| VC03 | an_seyoung | 戦術分析 | ko | 中 | 27년만의 금메달 안세영에게 유니폼교환을 묻다. 안세영 vs 타이추잉 준결승 경기 리뷰 [리뷰자들] | 원더플레이 | 不明（ko-orig要確認） | KB拡充（対戴資穎・五輪SF） | https://www.youtube.com/watch?v=c392m_VoJ24 |
| VC04 | an_seyoung | 戦術分析 | ko | 中 | 57연승이 끝난 날, 안세영이 눈물을 삼키며 꺼낸 말 | EBS 다큐/디깅 | 不明（ko-orig要確認） | KB拡充（対王祉怡敗戦・適応） | https://www.youtube.com/watch?v=ibdGkq67TFk |
| VC05 | an_seyoung | 技術解説 | en | スキップ | Learn These 3 FUNDAMENTAL Skills From The 2024 Paris Olympics Gold Medalist An Se Young | Get Good At Badminton | 確認済: en-orig自動字幕取得・保存済 | **スキップ（cowork経由でKB取り込み済み）** | https://www.youtube.com/watch?v=QIBIvy9hB8I |
| VC06 | an_seyoung | 戦術分析 | en | 高 | How To Adapt To Your Opponents Like An Se Young | Get Good At Badminton | 不明（en-orig見込み） | KB拡充（相手別適応）/Stage4タグ付け | https://www.youtube.com/watch?v=27L5oTLbynM |
| VC07 | an_seyoung | 技術解説 | zh | 高 | LEARN AN SE-YOUNG'S FOOTWORK! AND WHAT ABOUT MOMOTA'S AND LEE CHONGWEI'S?【JONLEE李宇轩教练】 | JonLee李宇轩教练 | 不明（zh-orig/en要確認） | KB拡充（フットワーク比較） | https://www.youtube.com/watch?v=xS9DURJD_YI |
| VC08 | an_seyoung | 技術解説 | en | 中 | An Se Young’s Footwork Mechanics / 4 Things to Copy | M K Dan | 不明（en-orig見込み） | KB拡充（フットワーク機構） | https://www.youtube.com/watch?v=kZ0g1pU--BM |
| VC09 | an_seyoung | 戦術分析 | en | 中 | An Se Young's Badminton Strategy That Helped Her Win The 2024 Paris Olympics | Get Good At Badminton | 不明（en-orig見込み） | KB拡充（2024五輪戦術） | https://www.youtube.com/watch?v=tnrnglfrsjc |
| VC10 | an_seyoung | 戦術分析 | en | 中 | What Makes An Se Young So Dominant In Women Singles? | All About Badminton | 不明（en-orig見込み） | KB拡充（支配要因） | https://www.youtube.com/watch?v=o2djPRe-ANM |
| VC11 | an_seyoung | 戦術分析 | en | スキップ | How Wang Zhi Yi Finally Figured Out An Se Young | Get Good At Badminton | 不明（en-orig見込み） | **スキップ（cowork経由でKB取り込み済み）** | https://www.youtube.com/watch?v=Gr7Ln1Cshbg |
| VC12 | an_seyoung | 戦術分析 | en | 除外 | Can ANYONE Stop An Se-young in 2026? / PV Sindhu, Wang Zhiyi | Isha Badminton | 不明（en-orig見込み） | **除外（AI生成風チャンネル）** | https://www.youtube.com/watch?v=igs-dGBoQiA |
| VC13 | an_seyoung | 本人レッスン | en | 高 | An Se Young: Greatness Redefined / Badminton Unlimited | BWF TV | 不明（en-orig見込み） | KB拡充（本人証言） | https://www.youtube.com/watch?v=I0-NvA538Pc |
| VC14 | an_seyoung | 戦術分析 | en | 中 | Why An Se Young is the Queen of #Badminton | BWF TV | 不明（en-orig見込み） | KB拡充（公式総括） | https://www.youtube.com/watch?v=qTKjfMwNzEs |
| VC15 | an_seyoung | 技術解説 | zh | 高 | 羽毛球启动步的秘密！如何实现移动中连贯启动步！G哥帮你总结安洗莹的启动步 | 大G羽毛球系 | 不明（whisper zh経路） | KB拡充（起動歩/スプリットステップ） | https://www.bilibili.com/video/BV1CmcRepECr |
| VC16 | an_seyoung | 戦術分析 | zh | 中 | 女单打法男单化，安洗莹打法超人化！ | 羽剪琉羊 | 不明（whisper zh経路） | KB拡充（男単化・攻撃進化） | https://www.bilibili.com/video/BV1vyaZ6gEhW |
| VC17 | an_seyoung | 技術解説 | zh | 低 | An Se-young Slow Motion Appreciation: Every Step, Every Shot, Is a Textbook | Bilibili転載 | 不明（音声解説有無要確認） | Stage4タグ付け（スロー動作参照） | https://www.bilibili.com/video/BV18VHA62Edy |
| VC18 | an_seyoung | フルマッチ実況 | en | 高 | YEOSU VICTOR Korea Open 2026 / An Se Young (KOR) [1] vs Akane Yamaguchi (JPN) [2] / F | BWF TV | 不明（en-orig見込み） | Stage4タグ付け/KB拡充（実況） | https://www.youtube.com/watch?v=0ELXrVMipWE |
| VC19 | an_seyoung | フルマッチ実況 | en | 高 | YONEX French Open 2026 / An Se Young (KOR) [1] vs Pusarla V. Sindhu (IND) / F | BWF TV | 不明（en-orig見込み） | Stage4タグ付け/KB拡充（戦術変化） | https://www.youtube.com/watch?v=KVcI4ekh5hU |
| VC20 | an_seyoung | フルマッチ実況 | en | 高 | VICTOR Denmark Open 2026 / An Se Young (KOR) [1] vs Akane Yamaguchi (JPN) [3] / F | BWF TV | 不明（en-orig見込み） | Stage4タグ付け/KB拡充（実況） | https://www.youtube.com/watch?v=TdQsj6BELQE |
| VC21 | an_seyoung | フルマッチ実況 | en | 高 | HSBC BWF World Tour Finals 2026 / An Se Young (KOR) [2] vs Wang Zhi Yi (CHN) [3] / Group B | BWF TV | 不明（en-orig見込み） | KB拡充（敗戦・Clark/Pedersen実況） | https://www.youtube.com/watch?v=IXwMx2pLjHQ |
| VC22 | an_seyoung | フルマッチ実況 | en | 中 | HSBC BWF World Tour Finals 2026 / An Se Young (KOR) [2] vs Tomoka Miyazaki (JPN) [5] / Group B | BWF TV | 不明（en-orig見込み） | Stage4タグ付け（適応） | https://www.youtube.com/watch?v=n9irMto_kQs |
| VC23 | lin_dan | 戦術分析 | zh | 中 | 林丹：赢第一局？让你看看什么叫做林三局！（赛事复盘解说） | 光影的故事 | 不明（whisper zh経路） | KB拡充（晩年・対Lakshya Sen） | https://www.bilibili.com/video/BV1LF411H7D7 |
| VC24 | lin_dan | 戦術分析 | zh | 中 | Lin Dan: Winning with a carefree stroll! The truly terrifying thing is the Tai Chi-like ball control | Bilibili | 不明（whisper zh経路） | KB拡充（太極コントロール） | https://www.bilibili.com/video/BV1gM411e74u |
| VC25 | lin_dan | 技術解説 | en | 中 | LIN DAN'S Legendary FOOTWORK : Forehand anticipation | Shuttle Flash | 不明（en-orig見込み） | KB拡充（フォア側予測） | https://www.youtube.com/watch?v=CBgcPzbA9Kw |
| VC26 | lin_dan | 技術解説 | en | 低 | Lin Dan Footwork NICE ANGLE - Visualization Training #2 | Badminton Soul | 不明 | Stage4タグ付け（歩法可視化） | https://www.youtube.com/watch?v=IlLnRMsFVRU |
| VC27 | lin_dan | フルマッチ実況 | en | 高 | Lin Dan v Lee C.W./MS-F/ Wang Lao Ji BWF World Champ. 2013 | BWF TV | 不明（en-orig見込み） | Stage4タグ付け/KB拡充（実況） | https://www.youtube.com/watch?v=1E2sxfqC15A |
| VC28 | lin_dan | フルマッチ実況 | en | 中 | L.Dan v C. Long /MS-QF/ Wang Lao Ji BWF World Champ. 2013 | BWF TV | 不明（en-orig見込み） | KB拡充（対諶龍） | https://www.youtube.com/watch?v=-pnq5but1xM |
| VC29 | lin_dan | フルマッチ実況 | en | 中 | L.Dan v Nguyen T.M. /MS-SF/ BWF World Champ. 2013 | BWF TV | 不明（en-orig見込み） | KB拡充（対守備型） | https://www.youtube.com/watch?v=kT26EgDV_co |
| VC30 | lin_dan | フルマッチ実況 | en | 中 | Thaihot China Open 2015 / Badminton SF M3-WS / Lin Dan vs Lee Chong Wei | BWF TV | 不明（en-orig見込み） | Stage4タグ付け/KB拡充 | https://www.youtube.com/watch?v=zR-R5uuyO1U |
| VC31 | wang_shixian | 戦術分析 | zh | 中 | 来看王适娴和山口茜在体能极限时的极致表现！！ | 一只理智策 | 不明（whisper zh経路） | KB拡充（体能限界・ラリー持続） | https://www.bilibili.com/video/BV1qtPpeoEc2 |
| VC32 | wang_shixian | フルマッチ実況 | en | 高 | BCA Indonesia Open 2015 / Badminton SF M4-WS / R. Intanon vs Wang SX | BWF TV | 不明（en-orig見込み） | Stage4タグ付け/KB拡充（対Intanon網前） | https://www.youtube.com/watch?v=39ozlyoYqjg |
| VC33 | wang_shixian | フルマッチ実況 | en | 高 | Yonex Japan Open 2015 / Badminton SF M3-WS / Wang Shixian vs Akane Yamaguchi | BWF TV | 不明（en-orig見込み） | Stage4タグ付け（83分消耗戦） | https://www.youtube.com/watch?v=ra_CUdcGRQw |
| VC34 | wang_shixian | フルマッチ実況 | en | 中 | SF - WS - Wang Shixian vs Tai Tzu Ying - 2013 WSS Finals | BWF TV | 不明（en-orig見込み） | KB拡充（対戴資穎フェイント） | https://www.youtube.com/watch?v=0jqn5go1e30 |
| VC35 | wang_shixian | フルマッチ実況 | en | 中 | F - WS - Wang Yihan vs. Wang Shixian - 2013 Hong Kong Open | BWF TV | 不明（en-orig見込み） | KB拡充（中国内対決） | https://www.youtube.com/watch?v=-PaGkpO9a1o |
| VC36 | wang_shixian | 技術解説 | en | 低 | Perfect Net Shots by Ratchanok Intanon and Wang Shixian | Badminton Bay紹介 | 不明 | KB拡充（網前タンブリング） | https://www.youtube.com/watch?v=C4lqN-JgQWY |
| VC37 | wang_shixian | 本人レッスン | zh | 高 | [荣誉殿堂]王适娴的教学思路竟是把谌龙当对立面 | CCTV | 不明（CCTV字幕要確認） | KB拡充（本人教学観） | https://sports.cctv.com/2021/12/30/VIDEtyfIxpA0dCSsNafqOph0211230.shtml |

字幕取得済みは VC01（ko-orig）と VC05（en-orig）の2本のみで、字幕ファイル自体は未コミット。VC05・VC11 の知見は `badminton_cowork` 経由で本PRのKBに取り込み済みのため、次回取得ではスキップする。
