# 情報収集 第二弾: 取り込み結果と出典一覧（2026-12-23）

第一弾（`collection_2026-12-22.md`）の「次回取得」と、手元にある試合解説・技術解説の文字起こし、新しく探したWeb資料から、林丹・王適嫻・安洗瑩の知見を根拠の引用つきで抜き出して `players/*/knowledge_base.jsonl` に足した。
動画・音声・字幕・記事本文はコミットしていない（`work/corpus/` のみ）。

## 結果

| 選手 | 取り込み前 | 追加 | 取り込み後 | 文字起こし | YouTube字幕 | Web |
|---|---|---|---|---|---|---|
| 林丹 | 265 | 422 | 687 | 356 | 12 | 54 |
| 安洗瑩 | 51 | 343 | 394 | 246 | 48 | 51 |
| 王適嫻 | 130 | 47 | 177 | 0 | 12 | 35 |

- 候補 822 件のうち 812 件を採用、10 件は引用の重複で除外。採用分は全件、`evidence_quote` が出典の本文に逐語で存在することを `merge_knowledge_base.py` で確かめた。
- 時代別の追加件数: `lin_dan_2016` 303、`an_seyoung_2024` 187、`an_seyoung_2026` 151、`lin_dan_2012` 69、`general` 35、`wang_shixian_2011` 19、`lin_dan_2008` 20、`wang_shixian_2014` 28。
- 抽出はLLM（Claude）のサブエージェント31組で行い、人は全件を読み直していない。抜き取りで読んだのは10件。

## 注意

- **出典の偏り。** 林丹の追加分の約7割は `lin_dan_2016`（2014年以降）で、多くが中国語の試合解説チャンネルによる（光影的故事だけで林丹の追加422件中250件、安洗瑩の343件中170件）。同じ解説者の見立てが件数を押し上げているので、件数の多さを確度の高さとして読まない。
- **音声認識の誤り。** 文字起こしはWhisperやYouTube自動字幕で、人名・用語が化けている（例: 安洗瑩→「安息營」、林丹→「单」）。`evidence_quote` は化けたままの逐語。意味が確かに取れる所だけを使うよう指示したが、解釈の誤りは残りうる。
- **引用が短いものがある。** 字幕の1行が短いため、12字未満の引用が 59 件ある。文字起こし由来の引用からは時刻印を除いた。
- **解説者の印象と数値。** 動画内の出典不明の数値（守備成功率など）は、知見の本文にその旨を書いた。論文の値は対象（誰の・何試合の値か）を本文に書いた。
- **王適嫻は資料が少ない。** 追加は47件で、試合実況2本とWeb記事16本による。個人名の技戦術論文3本は本文を取得できていない（下の一覧）。
- 王適嫻の時代は `era_parameters_prior.json` の対象年（2010-2012／2013-2015）に合わせ、2013年の試合の8件は `wang_shixian_2014` にした。
- 解析の結果は各選手の `tactical_playbook.md` の末尾「第二弾の知見の解析」に書いた。事前値（`era_parameters_prior.json`）との食い違いは見直し候補として文章で挙げただけで、値は変えていない。
- `sim_parameter_hint.parameter` は自由記述のままで、既存の事前値のキーとは突き合わせていない。

## YouTube字幕（第一弾の「次回取得」26本）

元言語の自動字幕（`*-orig`）だけを yt-dlp で取得した。

| 選手 | 題 | 字幕 | 採用 | URL |
|---|---|---|---|---|
| 安洗瑩 | 배드민턴 네트 앞 싸움의 종결자! 안세영 선수의 #크로스헤어핀 #스핀헤어핀 ㅣ 배드민턴 14편 | ko-orig | 1 | https://www.youtube.com/watch?v=GXlUIBrW_pA |
| 安洗瑩 | '76승 레전드' 이용대도 탐내는 안세영 기술 "풋워크!" / JTBC 뉴스룸 | ko-orig | 1 | https://www.youtube.com/watch?v=U6Sh-AQPtzw |
| 安洗瑩 | 27년만의 금메달 안세영에게 유니폼교환을 묻다. 안세영 vs 타이추잉 준결승 경기 리뷰 [리뷰자들] | ko-orig | 2 | https://www.youtube.com/watch?v=c392m_VoJ24 |
| 安洗瑩 | How To Adapt To Your Opponents Like An Se Young | en-orig | 4 | https://www.youtube.com/watch?v=27L5oTLbynM |
| 安洗瑩 | An Se Young’s Footwork Mechanics ／ 4 Things to Copy ／ #badminton | ta-orig | 1 | https://www.youtube.com/watch?v=kZ0g1pU--BM |
| 安洗瑩 | An Se Young's Badminton Strategy That Helped Her Win The 2024 Paris Olympics | en-orig | 4 | https://www.youtube.com/watch?v=tnrnglfrsjc |
| 安洗瑩 | What Makes An Se Young So Dominant In Women Singles? | en-orig | 3 | https://www.youtube.com/watch?v=o2djPRe-ANM |
| 安洗瑩 | An Se Young: Greatness Redefined ／ Badminton Unlimited | ko-orig | 3 | https://www.youtube.com/watch?v=I0-NvA538Pc |
| 安洗瑩 | Why An Se Young is the Queen of #Badminton | en-orig | 1 | https://www.youtube.com/watch?v=qTKjfMwNzEs |
| 安洗瑩 | YEOSU VICTOR Korea Open 2026 ／ An Se Young (KOR) [1] vs Akane Yamaguchi (JPN) [2] ／ F | en-orig | 4 | https://www.youtube.com/watch?v=0ELXrVMipWE |
| 安洗瑩 | YONEX French Open 2026 ／ An Se Young (KOR) [1] vs Pusarla V. Sindhu (IND) ／ F | en-orig | 6 | https://www.youtube.com/watch?v=KVcI4ekh5hU |
| 安洗瑩 | VICTOR Denmark Open 2026 ／ An Se Young (KOR) [1] vs Akane Yamaguchi (JPN) [3] ／ F | en-orig | 6 | https://www.youtube.com/watch?v=TdQsj6BELQE |
| 安洗瑩 | HSBC BWF World Tour Finals 2026 ／ An Se Young (KOR) [2] vs Wang Zhi Yi (CHN) [3] ／ Group B | en-orig | 6 | https://www.youtube.com/watch?v=IXwMx2pLjHQ |
| 安洗瑩 | HSBC BWF World Tour Finals 2026 ／ An Se Young (KOR) [2] vs Tomoka Miyazaki (JPN) [5] ／ Group B | en-orig | 6 | https://www.youtube.com/watch?v=n9irMto_kQs |
| 林丹 | LIN DAN'S Legendary FOOTWORK : Forehand anticipation | en-orig | 0 | https://www.youtube.com/watch?v=CBgcPzbA9Kw |
| 林丹 | L.Dan v Nguyen T.M. ／MS-SF／ BWF World Champ. 2013 | en-orig | 6 | https://www.youtube.com/watch?v=kT26EgDV_co |
| 林丹 | Thaihot China Open 2015 ／ Badminton SF M3-MS ／ Lin Dan vs Lee Chong Wei | en-orig | 6 | https://www.youtube.com/watch?v=zR-R5uuyO1U |
| 王適嫻 | BCA Indonesia Open 2015  ／ Badminton SF M4-WS ／ R. Intanon vs Wang SX | en-orig | 6 | https://www.youtube.com/watch?v=39ozlyoYqjg |
| 王適嫻 | Yonex Japan Open 2015 ／ Badminton SF M3-WS ／ Wang Shixian vs Akane Yamaguchi | en-orig | 6 | https://www.youtube.com/watch?v=ra_CUdcGRQw |
| 王適嫻 | Play Of The Day ／ Badminton SF - BCA Indonesia Open 2015 | en-orig | 0 | https://www.youtube.com/watch?v=C4lqN-JgQWY |

取得できなかったもの: 字幕なし5本（`xS9DURJD_YI` 李宇轩の安洗瑩フットワーク解説、`1E2sxfqC15A`・`-pnq5but1xM` 林丹の2013年世界選手権 決勝・準々決勝、`0jqn5go1e30`・`-PaGkpO9a1o` 王適嫻の2013年の2試合）、取得エラー1本（`ibdGkq67TFk`）。音声を取得して文字起こしすれば使える。Bilibili の VC15〜VC17・VC24・VC31 と CCTV の VC37 は今回取得していない（VC23 は下の文字起こしに含まれる）。

## 試合解説・技術解説の文字起こし（149本）

手元にあった文字起こし（YouTube自動字幕、またはBilibili音声のWhisper文字起こし）。採用0の動画は、戦績・経歴の紹介だけ、文字起こしの崩れ、対象選手の話がない、のいずれか。

| 選手 | チャンネル | 題 | 採用 | URL |
|---|---|---|---|---|
| 安洗瑩 | Get Good At Badminton | An Se Young's Badminton Strategy That Helped Her Win The 2024 Paris Olympics | 6 | https://www.youtube.com/watch?v=tnrnglfrsjc |
| 安洗瑩 | Get Good At Badminton | How To Adapt To Your Opponents Like An Se Young | 6 | https://www.youtube.com/watch?v=27L5oTLbynM |
| 安洗瑩 | Get Good At Badminton | Is An Se Young The Most Dominant Women's Singles Player Ever? | 6 | https://www.youtube.com/watch?v=FnuYp846pow |
| 安洗瑩 | Get Good At Badminton | Learn These 3 FUNDAMENTAL Skills From The 2024 Paris Olympics Gold Medalist An Se Young | 3 | https://www.youtube.com/watch?v=QIBIvy9hB8I |
| 安洗瑩 | Tobias Wadenka | An Se Young Mania ／ German Open Vlog Part 3 | 0 | https://www.youtube.com/watch?v=q45yDwz6Fcg |
| 安洗瑩 | 光影的故事 | 100分钟的史诗级大战！安洗莹恐怖三局提速进攻冲破王祉怡跟随！2026年亚锦赛 | 6 | https://www.bilibili.com/video/BV1i3opBYEYT/ |
| 安洗瑩 | 光影的故事 | 8分惨案！陈雨菲坚决的抢攻逼压杀穿安洗莹！成功晋级决赛！2023年印尼公开赛 | 3 | https://www.bilibili.com/video/BV1Vo4y1K75C/ |
| 安洗瑩 | 光影的故事 | 何冰娇挑战安洗莹冲击金牌！马林意外退赛！安赛龙冲击卫冕！2024年奥运羽球报 | 4 | https://www.bilibili.com/video/BV19H4y1c7Bb/ |
| 安洗瑩 | 光影的故事 | 何冰娇摘银！安洗莹夺得巴黎奥运会女单金牌！2024年巴黎奥运会羽球报 | 3 | https://www.bilibili.com/video/BV114421Z7tD/ |
| 安洗瑩 | 光影的故事 | 女单超级男单化！鱼跃劈杀样样全！陈雨菲VS安洗莹23年大马赛 | 5 | https://www.bilibili.com/video/BV19G4y1c7n8/ |
| 安洗瑩 | 光影的故事 | 将安洗莹打到不过十！陈雨菲凶猛的大斜线杀球直接打穿防守！2023年日本大师赛 | 6 | https://www.bilibili.com/video/BV1YG411D7FS/ |
| 安洗瑩 | 光影的故事 | 崴脚依然疯狂燃命去拼！陈雨菲惊人变速杀穿安洗莹！2025年世锦赛 | 6 | https://www.bilibili.com/video/BV1bDhBzDErK/ |
| 安洗瑩 | 光影的故事 | 平推大斜线转身的胜利！安洗莹成功夺走山口茜背靠背夺冠的希望！ | 4 | https://www.bilibili.com/video/BV1yR4y1a7wT/ |
| 安洗瑩 | 光影的故事 | 底线控到死让山口茜无法摆脱！安洗莹展现强大控制调整能力夺冠！2023年中国公开赛 | 6 | https://www.bilibili.com/video/BV1rk4y1c7Ub/ |
| 安洗瑩 | 光影的故事 | 快速连贯加之不失误的压迫！安洗莹力克戴资颖夺得韩国公开赛冠军！2023年韩国公开赛 | 6 | https://www.bilibili.com/video/BV1yu411V7dW/ |
| 安洗瑩 | 光影的故事 | 惊人两局横扫安洗莹！王祉怡全程速度压制夺得丹麦公开赛冠军！ | 5 | https://www.bilibili.com/video/BV1tcDVYEErj/ |
| 安洗瑩 | 光影的故事 | 惊艳变速抓推的战术执行！陈雨菲血战三局复仇安洗莹夺冠！2024年印尼公开赛B站 | 6 | https://www.bilibili.com/video/BV1xS411P7ZA/ |
| 安洗瑩 | 光影的故事 | 惊艳手法不及超强稳定多拍跟随！安洗莹耐心拉吊带崩戴资颖！2023年日本公开赛 | 4 | https://www.bilibili.com/video/BV1Fu411V7rG/ |
| 安洗瑩 | 光影的故事 | 惊艳攻防两端拿下世界第一安洗莹突破自我！何冰娇打破七连败晋级！2024年亚锦赛 | 6 | https://www.bilibili.com/video/BV1GJ4m1H75m/ |
| 安洗瑩 | 光影的故事 | 打出7分惨案！安洗莹快速连贯抢点叠加优势压制王祉怡夺冠！2025年马来西亚公开赛 | 6 | https://www.bilibili.com/video/BV1Q4ArzoEsr/ |
| 安洗瑩 | 光影的故事 | 打法成功转型暴力突击流！陈雨菲将安洗莹杀懵实现小组第一出线！ | 2 | https://www.bilibili.com/video/BV1TG4y137hM/ |
| 安洗瑩 | 光影的故事 | 打破十连败梦魇！王祉怡逆天跟随挣扎杀穿安洗莹夺冠！2026年全英公开赛 | 2 | https://www.bilibili.com/video/BV12acfzbEGj/ |
| 安洗瑩 | 光影的故事 | 打破安洗莹不败神话！陈雨菲超神攻防拉吊稳定实现复仇！2025年新加坡公开赛 | 5 | https://www.bilibili.com/video/BV1SF7Sz7EU1/ |
| 安洗瑩 | 光影的故事 | 拼命提速抢攻却被速度带崩盘！安洗莹强大的连贯打崩马林夺冠！2023年世锦赛 | 6 | https://www.bilibili.com/video/BV1XF411r7Ui/ |
| 安洗瑩 | 光影的故事 | 控制底线的战术针对不给连贯！安洗莹成功打崩山口茜体能夺冠！2024年法国公开赛 | 6 | https://www.bilibili.com/video/BV1hz421k7R1/ |
| 安洗瑩 | 光影的故事 | 控底线抓过渡！王祉怡两局轻松拿下安洗莹晋级决赛！2024年世界羽联总决赛 | 6 | https://www.bilibili.com/video/BV1JXCnYgEKV/ |
| 安洗瑩 | 光影的故事 | 控网抢攻与快推拉开限制的强强对抗！陈雨菲与安洗莹打出焦灼鏖战！ | 5 | https://www.bilibili.com/video/BV1e24y1E79U/ |
| 安洗瑩 | 光影的故事 | 提速抢攻疯狂给安洗莹施加压力！陈雨菲两局获胜为中国锁定苏迪曼杯三连冠！ | 4 | https://www.bilibili.com/video/BV1oc411w74n/ |
| 安洗瑩 | 光影的故事 | 杀不死拉不过！速度小马达也无法突破安洗莹！2023年新加坡公开赛 | 5 | https://www.bilibili.com/video/BV1Gu4y1o7sg/ |
| 安洗瑩 | 光影的故事 | 没有花里胡哨全是提速打进攻硬刚！戴资颖杀穿安洗莹登顶亚锦赛！ | 2 | https://www.bilibili.com/video/BV13h4y1H7PU/ |
| 安洗瑩 | 光影的故事 | 疯狂提速抢攻连贯推压也打不穿的跟随能力！安洗莹力克何冰娇夺冠！2023年日本公开赛 | 6 | https://www.bilibili.com/video/BV1xk4y137Be/ |
| 安洗瑩 | 光影的故事 | 离谱的跟随能力逼出频频抢攻突破！安洗莹与戴资颖打出精彩对抗！2023年苏迪曼杯 | 6 | https://www.bilibili.com/video/BV1vX4y1C7is/ |
| 安洗瑩 | 光影的故事 | 精彩的变速突击战术针对却没能顶住速度劣势！陈雨菲惜败安洗莹！2023年世锦赛 | 6 | https://www.bilibili.com/video/BV1im4y1u7LM/ |
| 安洗瑩 | 光影的故事 | 赛季11冠创造历史！安洗莹拼到大腿抽筋血拼夺冠！2025年世界羽联总决赛 | 6 | https://www.bilibili.com/video/BV1bivsBBEQc/ |
| 安洗瑩 | 光影的故事 | 赛点大心脏连续追分可惜没能逆转！陈雨菲与安洗莹打出焦灼对抗！2023年韩国公开赛 | 4 | https://www.bilibili.com/video/BV1QN411Y7iG/ |
| 安洗瑩 | 光影的故事 | 超快抢点完全速度压制！山口茜爆炸状态拉爆安洗莹！2025年韩国公开赛 | 5 | https://www.bilibili.com/video/BV13KHAzaEzR/ |
| 安洗瑩 | 光影的故事 | 超级无限续航的小马达山口茜！将安洗莹磨空体能槽夺得大马赛冠军！ | 6 | https://www.bilibili.com/video/BV1184y1h7T1/ |
| 安洗瑩 | 光影的故事 | 载入史册的12-1不可思议大逆转！戴资颖疯狂进攻打懵安洗莹翻盘！2023年世界羽联总决赛 | 6 | https://www.bilibili.com/video/BV14C4y1g7qE/ |
| 安洗瑩 | 光影的故事 | 顶住戴资颖燃命提速抢攻！安洗莹完成总决赛复仇夺得马来西亚公开赛冠军！ | 6 | https://www.bilibili.com/video/BV1B5411e7pa/ |
| 安洗瑩 | 大话羽界 | 为何输的如此狼狈？这枚银牌竟然是她亚锦赛最好的成绩！戴资颖VS安洗莹#羽毛球 #badminton #badmintonasiachampionships #anseyoung | 6 | https://www.youtube.com/watch?v=ai11TDZd99Q |
| 安洗瑩 | 大话羽界 | 她是所有女单球员最大的噩梦，更是最令人信服的世界第一！安洗莹 | 6 | https://www.youtube.com/watch?v=MpNtxB3WBFg |
| 安洗瑩 | 大话羽界 | 安洗莹独步羽坛的四大特点！张军：一个人打不过你，我们十个人打#羽毛球 #badminton #anseyoung #安洗莹 | 6 | https://www.youtube.com/watch?v=h-RK1npbfZg |
| 安洗瑩 | 大话羽界 | 开年第一站，每一场决赛都很有看点！石宇奇的争议最大！#羽毛球#马来西亚羽毛球公开赛#石宇奇#安洗莹#王祉怡#badminton #malaysiaopen | 1 | https://www.youtube.com/watch?v=0wl5Lv0FCJY |
| 安洗瑩 | 大话羽界 | 燃命王祉怡！全程提速将安洗莹淘汰出局！2026年终总决赛王祉怡VS安洗莹#年终总决赛#羽毛球#王祉怡#安洗莹#badminton #bwfworldtourfinals #anseyoung | 5 | https://www.youtube.com/watch?v=h1BVQEQYDoQ |
| 安洗瑩 | 大话羽界 | 盤點羽壇2024年度人氣流量最高的5位球員，第一位實至名歸！｜羽毛球｜競技體育｜世界羽聯｜badminton｜石宇奇｜安賽龍｜安東森｜安洗瑩｜雅思組合｜鄭思維黃雅瓊｜盤點2024 | 0 | https://www.youtube.com/watch?v=Wpe-3HW-64U |
| 安洗瑩 | 大话羽界 | 赢在哪里？王祉怡突破最大苦主安洗莹，彻底封住了所有的质疑声！2026全英羽毛球公开赛王祉怡VS安洗莹 | 6 | https://www.bilibili.com/video/BV1k9P9zSErK/ |
| 安洗瑩 | 大话羽界 | 超越众多前辈！安洗莹到底牛到什么程度？她还能创造怎样的传奇？#badminton #anseyoung #羽毛球 #安洗莹 | 0 | https://www.youtube.com/watch?v=iBAX3p2pZnI |
| 安洗瑩 | 李宇轩教练 | 学习安洗莹的漂亮步伐！她怎么动的如此轻盈？桃田，李宗伟步伐又有什么区别呢？【李宇轩教练】 | 0 | https://www.bilibili.com/video/BV1794y177Dp/ |
| 安洗瑩 | 杰哥--羽毛球进阶思考 | 2025年的安洗莹艳压群雄，来看看她都获得了哪些冠军！ #羽毛球 #安洗莹 #羽毛球精彩片段 | 2 | https://www.youtube.com/watch?v=B6klzzKSV-U |
| 安洗瑩 | 田児賢一 | 【アン・セヨン選手の攻略法】絶対王者に勝つ条件とは？！　第７００話🐵 | 2 | https://www.youtube.com/watch?v=B98fytQIZmU |
| 安洗瑩 | 田児賢一 | 【アン・セヨン選手の攻略法】絶対王者に勝つ条件とは？！　第７００話🐵 | 2 | https://www.youtube.com/watch?v=lyRepgYvWr8 |
| 安洗瑩 | 陈金羽毛球 | 如何战胜安洗莹2.0丨全英公开赛慢评 | 6 | https://www.bilibili.com/video/BV1SJZzY1E7s/ |
| 安洗瑩 | 陈金羽毛球 | 如何战胜安洗莹？丨奥尔良公开赛慢评 | 6 | https://www.bilibili.com/video/BV1SNXaY5EJS/ |
| 安洗瑩 | 陈金羽毛球 | 赛事慢评丨言出法随 陈雨菲再胜安洗莹 | 5 | https://www.bilibili.com/video/BV1SqgfztE1c/ |
| 安洗瑩 | 콕콕배드민턴cokcokbadminton | 배드민턴 국가대표 허광희를 이겼던 김경태 단식 복귀전! 상대는 국가대표 안세영과 같은 기술을 사용하는 화성시청 현역 김호연 선수ㅣbadminton player | 0 | https://www.youtube.com/watch?v=43ivgO_UPMk |
| 安洗瑩 | 콕콕배드민턴cokcokbadminton | 배드민턴 스매시 이런 방법도 있다? 국가대표 안세영 선수의 스매시! 채널 최초 페인팅 스매시! (ft.김호연선수) badminton lesson | 1 | https://www.youtube.com/watch?v=BfIxG3Sgjaw |
| 林丹 | Aylex Badminton Academy | 5 Steps to SLICE SMASH like Lin Dan (badminton tutorial) | 2 | https://www.youtube.com/watch?v=134oCwFhPMg |
| 林丹 | Badminton Famly | 3 Corner Footwork - Learn from the Pros | 4 | https://www.youtube.com/watch?v=YkogEWWsZ2o |
| 林丹 | Get Good At Badminton | Why Prime Axelsen Can Beat Prime Lin Dan | 4 | https://www.youtube.com/watch?v=CnLEXbUib90 |
| 林丹 | SATV badminton | [林李大戰分析+教學]如何找出對手痛腳,林丹 一個想法一個動作就輕鬆得分! | 5 | https://www.youtube.com/watch?v=qGrI02YwxxM |
| 林丹 | SATV badminton | [比賽分析+教學]林丹輸給中國小將石宇奇?!教你擘殺,正手突擊,讓你更容易殺死對手 | 6 | https://www.youtube.com/watch?v=C_7iFxEkUWA |
| 林丹 | SATV badminton | [經典分析+教學]李宗偉VS林丹!!!8000字分析+教學,30分鐘全是細節,看完包你學到東西!失誤多與你手法無關!林李大戰 | 6 | https://www.youtube.com/watch?v=Yjw7YpGdi20 |
| 林丹 | Steve's Badminton | Steve's Monologue on False Movement Deception - Badminton Training with Steve 20250517 | 4 | https://www.youtube.com/watch?v=jxA5L_dkCxk |
| 林丹 | Steve's Badminton | Steve's Monologue on the Swing - Badminton Training with Steve 20250222 | 2 | https://www.youtube.com/watch?v=63d-jZ5Wu0E |
| 林丹 | Tobias Wadenka | 5 Statistics about Lin Dan that will amaze you! | 0 | https://www.youtube.com/watch?v=YRrh1Objez0 |
| 林丹 | Tobias Wadenka | Footwork like Lee Chong Wei, Lin Dan and Kento Momota | 1 | https://www.youtube.com/watch?v=PGwrspAkO0E |
| 林丹 | 光影的故事 | 34岁铸就十次参加全英的神话！林丹打崩黄宇翔冲击全英七冠梦！ | 3 | https://www.bilibili.com/video/BV11D4y1g7Sd/ |
| 林丹 | 光影的故事 | 【复盘解说】丹神林氏太极惨遭破解，石头究竟出何奇招？（上） | 6 | https://www.bilibili.com/video/BV1HR4y1E7ig/ |
| 林丹 | 光影的故事 | 【复盘解说】丹神林氏太极惨遭破解，石头究竟出何奇招？（下） | 4 | https://www.bilibili.com/video/BV1CT4y1d74a/ |
| 林丹 | 光影的故事 | 【赛事复盘解说】乔：当林丹拖地的时候我害怕极了 | 6 | https://www.bilibili.com/video/BV1cb4y117Wo/ |
| 林丹 | 光影的故事 | 【赛事复盘解说】岁月无情，唯有时间可以击败丹神 | 6 | https://www.bilibili.com/video/BV13Q4y1r7YR/ |
| 林丹 | 光影的故事 | 【赛事复盘解说】林丹：就是你小子学我太极是吧？快交学费！ | 5 | https://www.bilibili.com/video/BV19L411T7L2/ |
| 林丹 | 光影的故事 | 亚运会向着卫冕前进！林丹冲击前无古人的双圈大满贯传奇荣耀！2014年亚运会 | 6 | https://www.bilibili.com/video/BV1hH4y1Z7J9/ |
| 林丹 | 光影的故事 | 出神入化的太极之术！36岁的林丹用手法证明了什么叫做越老越妖！ | 6 | https://www.bilibili.com/video/BV1Qg4y137aJ/ |
| 林丹 | 光影的故事 | 别样的第41次林李大战！双打黑洞林丹对阵游刃有余李宗伟！ | 0 | https://www.bilibili.com/video/BV1qa4y1c7HE/ |
| 林丹 | 光影的故事 | 双圈大满贯荣誉达成！林丹亚运会击败谌龙成为羽坛传奇第一人！ | 6 | https://www.bilibili.com/video/BV1yu411T7GP/ |
| 林丹 | 光影的故事 | 在球场把人打吐是一种什么感觉？林丹：我可太熟了！东根过来一下！ | 5 | https://www.bilibili.com/video/BV1kT411M7DL/ |
| 林丹 | 光影的故事 | 孙完虎的太极磨死个人？林丹亲身经历告诉你：要用太极打败太极！ | 5 | https://www.bilibili.com/video/BV1De4y1p7bA/ |
| 林丹 | 光影的故事 | 将人打到流鼻血！林丹：咱可不兴碰瓷！我忙着冲击世锦赛六冠王呢！ | 3 | https://www.bilibili.com/video/BV1c24y1w7DB/ |
| 林丹 | 光影的故事 | 将虎式太极打到支离破碎！林丹轻松调动直接打穿孙完虎！2016年德国公开赛 | 4 | https://www.bilibili.com/video/BV1A7Tkz4ECy/ |
| 林丹 | 光影的故事 | 局点实现六分超级大逆转！大心脏的林丹在亚运会翻盘李宗伟！2014年亚运会 | 6 | https://www.bilibili.com/video/BV1qN411H712/ |
| 林丹 | 光影的故事 | 当太极控制完全服务于进攻！论被林丹小巅峰末期进攻支配的恐惧！ | 6 | https://www.bilibili.com/video/BV15T411U7Jb/ |
| 林丹 | 光影的故事 | 打出陶菲克8分超级惨案！林丹掉拍再捡的被动救球名场面！2012年全英公开赛B站 | 6 | https://www.bilibili.com/video/BV1Pb421J7aK/ |
| 林丹 | 光影的故事 | 控制李宗伟正手底线的神奇绝招！林丹在亚运会将老李打到不过10！2014年亚运会 | 5 | https://www.bilibili.com/video/BV1qh4y187QN/ |
| 林丹 | 光影的故事 | 最后一届世锦赛的老年顶级折磨？论暮年林丹的太极思路的奇妙取舍！ | 6 | https://www.bilibili.com/video/BV12e4y1S715/ |
| 林丹 | 光影的故事 | 最后一次林李大战！林丹与李宗伟的精彩攻防对抗！2018年全英公开赛 | 5 | https://www.bilibili.com/video/BV1vFZCBsE26/ |
| 林丹 | 光影的故事 | 最后的顶级太极拉扯！林丹击败石宇奇冲击职业生涯最后一冠！ | 6 | https://www.bilibili.com/video/BV1qg4y1g79m/ |
| 林丹 | 光影的故事 | 末期太极控球对阵变速突击冲击！22岁石宇奇对34岁林丹的冲击！2018年世锦赛 | 5 | https://www.bilibili.com/video/BV1LS411w7Zc/ |
| 林丹 | 光影的故事 | 极致攻防大师谌龙确定退役！曾在巅峰期将林丹打到体能不足！ | 5 | https://www.bilibili.com/video/BV1RT41147Rg/ |
| 林丹 | 光影的故事 | 极致节奏控制的太极球路！33岁林丹给年轻的石宇奇上课！2017年瑞士公开赛 | 6 | https://www.bilibili.com/video/BV1yGcWzxEKo/ |
| 林丹 | 光影的故事 | 林丹：几天不打就上房揭瓦！还得我来收拾你……等会！？ | 5 | https://www.bilibili.com/video/BV1GT4y1U7bU/ |
| 林丹 | 光影的故事 | 林丹：办个小屁孩还能多费劲……等会？有点不对！ | 6 | https://www.bilibili.com/video/BV1dS4y1j7Dt/ |
| 林丹 | 光影的故事 | 林丹：危难中的定心丸，吾乃定海神针！ | 6 | https://www.bilibili.com/video/BV1E44y1n7E1/ |
| 林丹 | 光影的故事 | 林丹：团体人，团体魂，团体我就是战神！ | 5 | https://www.bilibili.com/video/BV1u5411o7MW/ |
| 林丹 | 光影的故事 | 林丹：团体赛稳如老狗？多谢夸奖！ | 6 | https://www.bilibili.com/video/BV1oq4y1C79y/ |
| 林丹 | 光影的故事 | 林丹：我都抱裁判大腿了，你还想赢？ | 6 | https://www.bilibili.com/video/BV1BM4y1c79u/ |
| 林丹 | 光影的故事 | 林丹：拼尽全力，只为与你站在一起！（一） | 6 | https://www.bilibili.com/video/BV1qr4y1Q7Fp/ |
| 林丹 | 光影的故事 | 林丹：用太极打不过就想提速莽我？虎子你可太小瞧我林氏太极了！ | 5 | https://www.bilibili.com/video/BV1Ng411H7Ld/ |
| 林丹 | 光影的故事 | 林丹：真男人从来不回头看得分！ | 6 | https://www.bilibili.com/video/BV1Zr4y1a7xC/ |
| 林丹 | 光影的故事 | 林丹：第一局打我个位数？我告诉你！你完蛋了！ | 6 | https://www.bilibili.com/video/BV1bF411b7BZ/ |
| 林丹 | 光影的故事 | 林丹：舍身拼命，只为与你相拥！ | 6 | https://www.bilibili.com/video/BV1nL4y1H7fm/ |
| 林丹 | 光影的故事 | 林丹：赢第一局？让你看看什么叫做林三局！ | 5 | https://www.bilibili.com/video/BV1LF411H7D7/ |
| 林丹 | 光影的故事 | 林丹：这比赛也打的太容易了！鱼塘王子我帮你要个挑战给你加点分吧！ | 5 | https://www.bilibili.com/video/BV1DG411d7oo/ |
| 林丹 | 光影的故事 | 林丹：随心所欲的散步赢球！自信不提速的太极控球才是真的恐怖！ | 6 | https://www.bilibili.com/video/BV1gM411e74u/ |
| 林丹 | 光影的故事 | 正牌丹大爷给“小林丹”的生动教学课！林丹丰富停顿手法全程限制提速！2016年中国大师赛 | 6 | https://www.bilibili.com/video/BV1kfyRBqEHJ/ |
| 林丹 | 光影的故事 | 气到摔拍子！林丹罕见出现连丢14分崩盘局！乔斌完成惊天大逆转！ | 5 | https://www.bilibili.com/video/BV1jV4y1Z7Mn/ |
| 林丹 | 光影的故事 | 王者归来！排名104位的林丹实力砸场子！复出后首战比赛即夺冠！2014年中国大师赛b站 | 4 | https://www.bilibili.com/video/BV1ru4m1P7fr/ |
| 林丹 | 光影的故事 | 疯狂控正手抓摆脱！林丹球路针李宗伟杀疯了！2018年全英公开赛 | 5 | https://www.bilibili.com/video/BV17oZkBtEAt/ |
| 林丹 | 光影的故事 | 相遇最后的世锦！林丹进一步老年化转型的精简暮年太极玄机何在？ | 6 | https://www.bilibili.com/video/BV11V4y157BH/ |
| 林丹 | 光影的故事 | 破解林氏太极阵法！坚定的战术执行！乔斌逆转林丹实现自我突破！ | 6 | https://www.bilibili.com/video/BV12P411S7ot/ |
| 林丹 | 光影的故事 | 老当益壮！33岁的林丹依旧为团体赛战神！将对手打到不过十！ | 6 | https://www.bilibili.com/video/BV1Fz4y187iS/ |
| 林丹 | 光影的故事 | 被打出15-1的超级惨案！“林丹杀手”被林丹拿捏打成表演赛！2011年中国大师赛 | 6 | https://www.bilibili.com/video/BV1Su4AemEka/ |
| 林丹 | 光影的故事 | 让观众心跳过山车这方面还得看林丹！三局丹再次演绎超级鏖战！ | 6 | https://www.bilibili.com/video/BV16j411c7BU/ |
| 林丹 | 大话羽界 | 2004年国羽大事记，时隔12年重夺汤杯，“林一轮”“炒鸡蛋”，张军高崚混双卫冕奥运冠军 | 1 | https://www.bilibili.com/video/BV1DL411f7ex/ |
| 林丹 | 大话羽界 | “全程火力压制，全英新王诞生”！世界羽坛从此彻底发生了改变！2018年全英赛男单决赛石宇奇VS林丹 | 6 | https://www.bilibili.com/video/BV1HbPjzGE7w/ |
| 林丹 | 大话羽界 | “全运会经典人物回顾”带你走进林丹、石宇奇、王懿律黄东萍的全运会故事！ | 0 | https://www.bilibili.com/video/BV1wukfB6EjG/ |
| 林丹 | 大话羽界 | “旧王退位，新王登基”为什么安赛龙觉得李宗伟比林丹更难打？安赛龙经典赛事回顾！#羽毛球 #badminton #安赛龙 #林丹 #世锦赛 | 6 | https://www.youtube.com/watch?v=Cs5LlsVCaug |
| 林丹 | 大话羽界 | “旧王退位，新王登基”安赛龙经典赛事回顾，2017羽毛球世锦赛安赛龙VS林丹 | 5 | https://www.bilibili.com/video/BV18RoNBgEFG/ |
| 林丹 | 大话羽界 | 世界真的欠他一个冠军吗？故事写完我才恍然大悟!#羽毛球 #badminton #李宗伟 #林丹 #leechongwei #lindan | 2 | https://www.youtube.com/watch?v=O0F9JYiezmg |
| 林丹 | 大话羽界 | 世界真的欠他一个冠军吗？故事写完我才恍然大悟！ | 1 | https://www.bilibili.com/video/BV1dAuBzTENF/ |
| 林丹 | 大话羽界 | 全程无尿点！32岁曾经的王者VS24岁风头正盛的林丹杯冠军！#林丹杯#武汉林丹杯#桃田贤斗#王正行#羽毛球#badminton #kentomomota | 2 | https://www.youtube.com/watch?v=aa-nQnAruUg |
| 林丹 | 大话羽界 | 到底是现在的技术退步了，还是他们太过于优秀了？#羽毛球#中国羽毛球大师赛#林丹#谌龙#badminton #chinamasters | 6 | https://www.youtube.com/watch?v=9TVyUZZWyZI |
| 林丹 | 大话羽界 | 外卡争议+空调事件始末！2013羽毛球世锦赛男单决赛林丹VS李宗伟 | 0 | https://www.bilibili.com/video/BV1Gu4y1X7u2/ |
| 林丹 | 大话羽界 | 天赋最强的陶菲克四大特点！丹神：他就像篮球里的科比！#羽毛球 #taufikhidayat #hidayat #badminton #lindan #陶菲克 #林丹 | 0 | https://www.youtube.com/watch?v=0PmAzCvrITQ |
| 林丹 | 大话羽界 | 天赋最强的陶菲克四大特点！神：他就像篮球里的科比！ | 1 | https://www.bilibili.com/video/BV1bKu3znEe8/ |
| 林丹 | 大话羽界 | 小众运动？网球的奖金是羽毛球的24倍之多！林丹：这次去劳伦斯，我发现没有人知道羽毛球是个什么东西｜羽毛球｜林丹｜网球｜德约科维奇｜郑钦文｜竞技体育｜年终决赛｜奖金｜安赛龙 | 0 | https://www.youtube.com/watch?v=5zjUz4Eh3Ss |
| 林丹 | 大话羽界 | 曾经是宿敌？林丹和陶菲克的三次亚运会情结！林丹VS陶菲克#羽毛球 #竞技体育 #林丹 #陶菲克 | 0 | https://www.youtube.com/watch?v=fcwOKEVSNe4 |
| 林丹 | 大话羽界 | 李诗沣2比0安赛龙，两届奥运冠军是状态下滑OR缺少目标和追求？#羽毛球#日本羽毛球大师赛#李诗沣#安赛龙 | 0 | https://www.youtube.com/watch?v=YRw-qlWlYcc |
| 林丹 | 大话羽界 | 王小羽VS南京萝卜到底谁更强？这是很多人喜欢讨论的话题#羽毛球#林丹杯#晋城林丹杯 | 0 | https://www.youtube.com/watch?v=c2G1_Hov0ks |
| 林丹 | 大话羽界 | 盤點故事超多的馬來西亞羽毛球公開賽，第一個為當之無愧的大馬守護神｜羽毛球｜桃田賢斗｜林丹｜李宗偉｜諶龍｜馬來西亞羽毛球公開賽｜馬來西亞羽毛球大師賽｜競技體育｜世界羽聯｜badminton | 1 | https://www.youtube.com/watch?v=LVKjnNcPNso |
| 林丹 | 大话羽界 | 空调到底关了没？外卡争议+空调事件始末！#羽毛球#竞技体育 | 1 | https://www.youtube.com/watch?v=fRBc0hj9g6w |
| 林丹 | 大话羽界 | 第1/3集：狂躁症林丹，成年人的世界从来没有容易二字！燃到流泪，这里有林丹的一切！ | 2 | https://www.youtube.com/watch?v=TNnSWP8gwSo |
| 林丹 | 大话羽界 | 第2/3集：《林丹大型纪录片》之厌倦羽毛球的林丹！（这里有林丹的一切） | 1 | https://www.youtube.com/watch?v=89sDKTHhE7Q |
| 林丹 | 大话羽界 | 第3/3集：《林丹大型纪录片》之落选奥运会的林丹！（这里有林丹的一切） | 0 | https://www.youtube.com/watch?v=l0ep1YAjB88 |
| 林丹 | 大话羽界 | 草台班子？中國和馬來西亞的主場，球迷的差異太大了，如果天王杯有了鷹眼的加持，世界羽聯會怕嗎？｜羽毛球｜2025馬來西亞羽毛球公開賽｜場地漏水｜鷹眼失靈｜林丹｜天王杯｜安賽龍｜李梓嘉 | 0 | https://www.youtube.com/watch?v=dIWXBCUJdzU |
| 林丹 | 大话羽界 | 谁会是GOAT？数据对比安赛龙VS林丹 | 0 | https://www.bilibili.com/video/BV12b421E7XA/ |
| 林丹 | 大话羽界 | 这三场决赛牵动了所有马来西亚民众的心，无论是马来人，印度人还是华人都坐在电视机前为三队选手的表现感到自豪 | 5 | https://www.bilibili.com/video/BV1ZLCnYvEgk/ |
| 林丹 | 大话羽界 | 这是被公认为含金量最高、无法超越的男单天花板！#羽毛球#世锦赛#林李大战#体育名场面#经典永流传 | 6 | https://www.youtube.com/watch?v=9OjoEbhbRws |
| 林丹 | 李宇轩教练 | #秘诀教学【怎么单打接杀挡斜线如：李宗伟，桃田，林丹，李梓佳】和【 双打混双中场球挡斜线】防守斜线的秘诀！「李宇轩教练」 | 3 | https://www.bilibili.com/video/BV1zC4y1n7FJ/ |
| 林丹 | 李宇轩教练 | 完整正反手过渡直线，斜线教学！怎么打得像李梓佳，安赛龙，林丹等！【李宇轩教练】 | 0 | https://www.bilibili.com/video/BV13N411g7sS/ |
| 林丹 | 李宇轩教练 | 林丹【劈杀对角】必杀技！轻松学会！【李宇轩教练】 | 2 | https://www.bilibili.com/video/BV1hG9hYyEAS/ |
| 林丹 | 李宇轩教练 | 超级丹【断腕杀】正确发力和使用方法！再也不用怕别人打你平高球，或担心杀球得不了分！ | 3 | https://www.bilibili.com/video/BV1xQfwBaEZL/ |
| 林丹 | 杰哥--羽毛球进阶思考 | 看林丹球路，学羽毛球意识(4) #羽毛球 #羽毛球教学 | 4 | https://www.youtube.com/watch?v=SOkfsrm8fLw |
| 林丹 | 田児賢一 | 【バドミントン】バドミントン評論家！TAGOKEN！第一弾🐵リン・ダン選手の軸足🙉【林丹】【Lin Dan】 | 3 | https://www.youtube.com/watch?v=ob55tdlApls |
| 林丹 | 田児賢一 | 【翻訳禁止！】全盛期のピーター・ゲードVSリン・ダンどっちが強い？第７３７話 (short) | 0 | https://www.youtube.com/watch?v=adwpMTQwzMY |
| 林丹 | 田児賢一 | 【翻訳禁止！】全盛期のピーター・ゲードVSリン・ダンどっちが強い？🔥第７３７話🐵 | 2 | https://www.youtube.com/watch?v=adwpMTQwzMY |
| 林丹 | 田児賢一 | 第２０６話🐵【お手上げ】衝撃的すぎる🔥リン・ダン選手は凄すぎた…🔥 ヤバすぎた❗️【レジェンド】 | 6 | https://www.youtube.com/watch?v=a5XdIYq3Ch4 |
| 林丹 | 田児賢一 | 第３０４話🐵【１ラリー解説】林丹のカバー力🔥v.sリー・チョンウェイ🔥２０１６ リオ五輪❗️ | 4 | https://www.youtube.com/watch?v=OuiuP4TFNKM |
| 王適嫻 | 大话羽界 | 王适娴：混双影响家庭关系！业余混双搭档为何那么容易吵架？#羽毛球#情侣#夫妻#搭档 | 0 | https://www.youtube.com/watch?v=JozgtHNEfNk |

## Web資料（選手別）

### 林丹


第一弾（`pipelines/corpus/collection_2026-12-22.md`）にある資料は除いた。本文は `work/corpus/web/lin_dan_<名前>.txt`、知見は `work/corpus/insights/web_lin_dan.jsonl`（54件）。
ESPN・BWF公式の記事は元サイトが自動取得を拒むため、Internet Archive の保存版から本文を取った（URL欄は元のURL）。

#### 使った資料（22件）

| 年 | 種別 | 題 | 媒体 | URL | 一言メモ | 保存ファイル |
|---|---|---|---|---|---|---|
| 2016 | 論文 | 焦灼态势下16分后阶段林丹与李宗伟近年比赛技、战术特征比较分析 | 《中国体育科技》2016年第3期（张铁军ほか） | https://search.napstic.cn/literature/periodical/010zgtykj201603018 | 摘要のみ取得。対李宗偉の接戦・16点以降の得点手段。数値表は未取得 | lin_dan_csst_2016_after16_abstract.txt |
| 2011 | 論文 | 化繁為簡－羽球男單比賽的技術型態比較 | 華藝線上圖書館（台湾の期刊論文） | https://www.airitilibrary.com/Publication/Index/18182623-201112-201304020021-201304020021-41-51 | 摘要のみ取得。対李宗偉 2008〜2010年の4試合・10ゲームの標記分析 | lin_dan_tw_2011_notational_abstract.txt |
| 2012 | 技術解説 | 少林功夫中糅入太极神功 | 新民晚报 2012-05-28 A22版（记者 王志灵） | https://xmwb.xinmin.cn/resfile/2012-05-28/A22/A22.pdf | 北京後の打ち方の変化を本人発言つきで整理。省エネ化の一次資料として最良。PDFのため数字が一部文字化け | lin_dan_xmwb_2012_taiji.txt |
| 2020 | 一次証言 | 'Lin Dan is undoubtedly the greatest. He is alone at the top' | ESPN | https://www.espn.com/badminton/story/_/id/29409549/lin-dan-undoubtedly-greatest-alone-top | インド5世代の対戦相手の証言（ゴピチャンド、スリダール、バット、プラノイ）。第一弾 lin-04 とは別記事 | lin_dan_espn_2020_indian_rivals.txt |
| 2017 | 技術解説 | Lin Dan -- magic at twilight | ESPN | https://www.espn.com/badminton/story/_/id/18887838/lin-dan-magic-twilight | 2017年マレーシアOPの対アクセルセン・対石宇奇の具体的な場面描写 | lin_dan_espn_2017_twilight.txt |
| 2020 | 技術解説 | Lin Dan: An Appreciation | BWF Olympics（公式） | https://olympics.bwfbadminton.com/news-single/2020/07/09/lin-dan-an-appreciation | 引退時の公式総括。攻撃期の球種と2014年以降の転換 | lin_dan_bwf_2020_appreciation.txt |
| 2019 | 技術解説 | New Lustre to the Legend | BWF Olympics（公式） | https://olympics.bwfbadminton.com/news-single/2019/04/10/new-lustre-to-the-legend/ | 2019年マレーシアOP優勝。張軍コーチの評 | lin_dan_bwf_2019_new_lustre.txt |
| 2013 | 敗戦分析 | Wang Lao Ji BWF World Championships 2013 – Day 7 | BWF World Championships（公式） | https://bwfworldchampionships.bwfbadminton.com/news-single/2013/08/11/wang-lao-ji-bwf-world-championships-2013-day-7-lin-dans-high-five-intanon-triumphs | 対李宗偉の決勝。第2ゲームの遅いペースと高い球（李宗偉側の敗因） | lin_dan_bwf_2013_worlds_final.txt |
| 2018 | 敗戦分析 | Shi's the One! – Singles Finals: YONEX All England Open 2018 | BWF（公式） | https://bwfworldtourfinals.bwfbadminton.com/news-single/2018/03/18/32539/ | 対石宇奇の決勝。第3ゲーム序盤の崩れ | lin_dan_bwf_2018_allengland_final.txt |
| 2015 | 対策 | Lin Dan, Okuhara Triumphant – Yonex Open Japan 2015 Finals | BWF（公式） | https://bwfbadminton.com/news-single/2015/09/13/lin-dan-okuhara-triumphant-yonex-open-japan-2015-finals | 対アクセルセンの決勝。クロススマッシュに守備を破られた後の逆転 | lin_dan_bwf_2015_japan_final.txt |
| 2023 | 技術解説 | Shuttle Zone: decoding men's singles | Scroll.in（Shlok Ramchandran・元インド代表） | https://scroll.in/field/1041033/shuttle-zone-decoding-mens-singles-is-counter-attacking-badminton-the-name-of-the-game | 2008年と2012年の五輪決勝の違い。筆者自身が統計の裏付けなしと断っている | lin_dan_scroll_2023_shuttlezone.txt |
| 2020 | 一次証言 | Lin Dan vs Lee Chong Wei: The badminton rivalry that enthralled fans for over a decade | AFP（Scroll.in 掲載） | https://scroll.in/field/962354/scroll_in | 2005年の李宗偉の発言1か所だけ使用。残りは戦績の振り返り | lin_dan_afp_2020_rivalry.txt |
| 2018 | 敗戦分析 | JAPAN OPEN 2018 QF – Momota beats his idol | Badzine | https://www.badzine.net/2018/09/japan-open-qf-momota-beats-his-idol/ | 対桃田 8-21, 10-21。桃田と林丹の両方の発言 | lin_dan_badzine_2018_momota.txt |
| 2018 | 対策 | 「サービスのとき手が震えた」桃田賢斗の勝ちたい度はＭＡＸだった | web Sportiva（折山淑美） | https://sportiva.shueisha.co.jp/clm/othersports/other/2018/09/20/___split_53/ | 桃田の対林丹の作戦（攻めてくるまで待つ）。1〜3ページから林丹・桃田の段落を保存 | lin_dan_sportiva_2018_momota.txt |
| 2010 | 対策 | JAPAN OPEN 2010 – Super Dan gets revenge | Badzine | https://www.badzine.net/?p=8320 | 対ゲード。ネット勝負と終盤のクロスジャンプスマッシュ | lin_dan_badzine_2010_gade.txt |
| 2015 | 技術解説 | Lin Dan and Chen Long to face off in All-England semis | AFP（SCMP 掲載） | https://www.scmp.com/sport/china/article/1731815/lin-dan-and-chen-long-face-all-england-semis | 2015年全英準々決勝の対桃田。配球の描写が具体的 | lin_dan_afp_2015_allengland_qf.txt |
| 2015 | 敗戦分析 | Badminton-Chen dismantles Lin to confirm changing of the guard | Reuters（SBS News 掲載） | https://www.sbs.com.au/news/article/badminton-chen-dismantles-lin-to-confirm-changing-of-the-guard/vufw15hvn | 対諶龍 13-21, 12-21。戦術の記述は薄い | lin_dan_reuters_2015_chenlong.txt |
| 2012 | 技術解説 | Lin Dan: No peaks to conquer | Sportskeeda | https://www.sportskeeda.com/badminton/lin-dan-no-peaks-to-conquer | パリヤマ、ヨナセン、ゲードの発言つき。スマッシュの質の説明 | lin_dan_sportskeeda_2012_nopeaks.txt |
| 2009 | 一次証言 | 李永波:林丹能打伦敦奥运 他已超越老前辈 | 中国新闻网 | https://www.chinanews.com/ty/ty-pyw/news/2009/10-19/1918242.shtml | 李永波総監督の評。「第3ゲームの勝率90%」は集計期間不明 | lin_dan_chinanews_2009_liyongbo.txt |
| 2020 | 技術解説 | 特写｜"非典型冠军"林丹，与中国体育巨星时代一起落幕 | 凤凰网 | https://i.ifeng.com/c/7xsmeK4XxpN | 引退時の特集。2008年後の技術転換の1文だけ使用 | lin_dan_ifeng_2020_feature.txt |
| 2018 | 一次証言 | "林李大战"李宗伟第28次败北，他靠什么赢得了林丹的敬意 | 澎湃新闻（李琼） | https://m.thepaper.cn/newsDetail_forward_2031693 | 2018年全英準々決勝後の李宗偉の発言 | lin_dan_thepaper_2018_lcw40.txt |
| 2006 | 対策 | Chinese stars earn repeat titles | The Japan Times | https://www.japantimes.co.jp/sports/2006/10/16/more-sports/chinese-stars-earn-repeat-titles | 2006年ジャパンOP決勝の対タウフィック。本人発言 | lin_dan_japantimes_2006_taufik.txt |

#### 見つけたが使わなかった資料

| 年 | 種別 | 題 | 媒体 | URL | 使わなかった理由 |
|---|---|---|---|---|---|
| 2013 | 論文 | （成都体育学院学报 2013年39巻4期 p.62。題は未確認） | 成都体育学院学报 | https://cdtyxb.cdsu.edu.cn/CN/Y2013/V39/I4/62 | サイトの人機認証で本文も題も取れず |
| 不明 | 論文 | ロンドン五輪決勝 林丹対李宗偉の成功・失敗ストロークの分析（インドネシア語） | core.ac.uk（大学リポジトリ） | https://core.ac.uk/download/482212278.pdf | 取得を拒否された。査読の有無も未確認 |
| 2008 | 論文 | 世界級男子單打羽球選手林丹競賽模式與技術型態之標記分析（涂凱傑） | 臺大體育學報 11, 31-50 | （上の台湾論文の参考文献欄に記載。URL未取得） | 存在だけ確認。本文未取得。林丹個人の標記分析なので次回の優先候補 |
| 2012 | 一次証言 | 《直到世界尽头：林丹自传》抜粋 | 人民文摘 | https://paper.people.com.cn/rmwz/html/2012-12/01/content_1160296.htm | 取得できたが、謝杏芳との話だけで戦い方の記述がない |
| 2012 | 一次証言 | 自伝出版時の記事 | 新浪 | https://news.sina.com.cn/o/2012-08-06/023924911540.shtml | 湯仙虎就任の経緯と心構えだけで技術の記述がない |
| 2012 | 一次証言 | 自伝の紹介記事 | 阿波罗新闻网 | https://www.aboluowang.com/2012/1208/272507.html | 少年期の逸話だけ。媒体の信頼性も低い |
| 2018 | 敗戦分析 | All England Open: Shi Yuqi stuns Lin Dan in final | AFP（Scroll.in 掲載） | https://scroll.in/field/872484/scroll_in | BWF公式の同じ試合の記事と内容が重なる |
| 2015 | 敗戦分析 | Viktor 'Axes' Lin Dan – Day 4: Yonex Denmark Open 2015 | BWF（公式） | https://bwfbadminton.com/news-single/2015/10/16/viktor-axes-lin-dan-day-4-yonex-denmark-open-2015 | 取得できたが、林丹については「ミスが多すぎた」の一言だけ |
| 2020 | 技術解説 | Genius in Action: Lin Dan | BWF（公式） | https://bwfbadminton.com/news-single/2020/06/17/genius-in-action-lin-dan/ | 戦績の総括だけで戦術の記述がない |
| 2012 | 敗戦分析 | London 2012 Day 9: Men's Singles – He's Dan It | BWF Olympics（公式） | https://olympics.bwfbadminton.com/news-single/2012/08/05/london-2012-day-9-mens-singles-hes-dan-it/ | 取得できたが、林丹の戦い方の記述があいまいで知見にならない |
| 2017 | 敗戦分析 | World Championships win over China's Lin Dan fulfils Viktor Axelsen's boyhood dream | South China Morning Post | https://www.scmp.com/sport/china/article/2108538/world-championships-win-over-chinas-lin-dan-fulfils-viktor-axelsens | 有料の壁で冒頭しか取れず。第一弾 lin-03 と同じ試合 |
| 2013 | 一次証言 | Changed man | South China Morning Post | https://www.scmp.com/article/1194591/changed-man | 有料の壁で写真説明しか取れず |
| 2018 | 一次証言 | Double Olympic badminton champion Lin Dan out to silence doubters | Olympics.com | https://olympics.com/en/news/lin-dan-badminton-down-not-out | 取得できたが、意気込みだけで戦術の記述がない |
| 2013 | 一次証言 | Lin Dan is refreshed after his hiatus | The Star | https://www.thestar.com.my/sport/badminton/2013/08/04/lin-dan-is-super-prepared | 休養明けの意気込みだけ |
| 2013 | 一次証言 | 林丹：下一场就是全新开始 | 中国新闻网（羊城晚报） | https://www.chinanews.com/ty/2013/08-05/5123912.shtml | 同上 |
| 2016 | 敗戦分析 | 输的不仅仅是林丹，这届中国羽毛球队，怎么了？ | 虎嗅 | https://www.huxiu.com/article/161033.html | 商業活動と協会の話が中心で、技術の記述がない |
| 2020 | 一次証言 | 【林丹退役】與李宗偉相知相鬥二十載 | 香港01 | https://www.hk01.com/article/493896 | 戦績の振り返りだけ |
| 2026 | 一次証言 | Lin Dan to Momota: When others attack, you defend | Newswav | https://newswav.com/article/lin-dan-to-momota-when-others-attack-you-defend-A2611_xyFDCh | 引退後の大会での冗談まじりの一言。現役時の知見ではない |
| 2015 | 対策 | Lin Dan clinches year's first Superseries title in Japan | The Star | https://www.thestar.com.my/sport/badminton/2015/09/13/lin-dan-clinches-japan-open-crown | 点数だけ（第3ゲーム3-11からの逆転）。BWF公式の記事を使用 |
| 2013 | 技術解説 | Lin Dan's genius is that he makes the game look easy | badmintonline.nl | https://badmintonline.nl/nieuws/2013/08/lin-dan-s-genius-is-that-he-makes-the-game-look-easy | ページが消えている（404） |
| — | — | 汤仙虎と林丹に関する記事2本 | 网易号（個人投稿） | https://www.163.com/dy/article/FEE7IUI005299T3B.html ほか | 個人投稿の論評で、出典のない記述。決まりにより除外 |
| — | — | 体育学刊のPDF 2本 | 华南师范大学 体育学刊 | https://tyxk.scnu.edu.cn/editer/doc/2006841739512920.pdf ほか | 検索に出たが中身は卓球の論文。無関係 |

#### 動画候補

今回の検索では、第一弾の一覧（VC23〜VC30）にない YouTube・Bilibili の林丹の解説動画・実況は見つからなかった。検索に出たのは抖音の復盤動画（対象外）と、林丹が出ない Bilibili の試合動画だけだった。

#### 見つからなかったもの

- 湯仙虎・夏煊澤が林丹の戦い方を具体的に語った記事（一次証言）。
- 自伝『直到世界尽头』の、戦い方の変化を語る章の抜粋。
- 韓国語の資料（検索2回で該当なし）。
- 林丹個人の配球を数値で示す論文の本文（摘要2本のみ。数値表は未取得）。

### 安洗瑩


第一弾（`pipelines/corpus/collection_2026-12-22.md`）にある資料は除いた。知見は `work/corpus/insights/web_an_seyoung.jsonl`（56件、検査で採用見込み51件・既存KBと引用が重なる5件）。
論文のうち「抄録のみ」と書いたものは本文を取得できておらず、抄録の文だけを根拠にしている。

#### 使ったもの（25件）

| 年 | 種別 | 題 | 媒体 | URL | 一言メモ |
|---|---|---|---|---|---|
| 2024 | 論文 | Prediction model and technical and tactical decision analysis of women's badminton singles based on machine learning | PLoS ONE（Yuanら） | https://pmc.ncbi.nlm.nih.gov/articles/PMC11563442/ | 安洗瑩個人の定量分析。2023年・対世界2〜5位の10試合。ラリー長と最後の3打の球種比率。全文取得。保存名 plos_ml |
| 2024 | 論文 | 第19届杭州亚运会羽毛球比赛陈雨菲与安洗莹技战术对比分析 | 当代体育科技 | https://search.napstic.cn/literature/periodical/010ddtykj202405006 | 抄録のみ。サービスとレシーブの比較。保存名 cn_asiad2023 |
| 2024 | 論文 | 2023年世界羽毛球锦标赛女子单打半决赛安洗莹与陈雨菲的技战术对比分析 | 体育科技文献通报 | https://search.napstic.cn/literature/periodical/010tykjwxtb202406004 | 抄録のみ。1試合。保存名 cn_wc2023sf |
| 2024 | 論文 | 2024年巴黎奥运会羽毛球赛女子单打冠亚军技战术分析 | 体育科技文献通报 | https://search.napstic.cn/literature/periodical/010tykjwxtb202411002 | 抄録のみ。五輪決勝（何冰嬌戦）1試合。保存名 cn_paris2024f |
| 2024 | 論文 | 空间效用视角下羽毛球女单运动员安洗莹后三拍主要技战术应用方式及效果研究 | 体育科技文献通报 | https://search.napstic.cn/literature/periodical/010tykjwxtb202401015 | 抄録のみ。2023年世界選手権、コート36区画。区画名の定義は本文が必要。保存名 cn_last3shots |
| 2025 | 論文 | Analysis of Technical Variables and Tactical Play for Badminton Women's Singles Player An Se Young | TAR UMT 卒業研究（Yeoh） | https://eprints.tarc.edu.my/33892/ | 抄録のみ（PDFは登録者限定）。13試合の球種頻度。ゾーン番号の定義が抄録に無く、ゾーンの値は使っていない。保存名 tarc_fyp |
| 2025 | 一次証言 | 61살 전설의 지옥 훈련…절대 강자 꿈꾸는 23살 여제 | SBS 스브스프리미엄 | https://premium.sbs.co.kr/article/hrsJHUOE6 | 朴柱奉監督の指導内容（スロースターター、握力を使う短く速い攻撃）と本人の発言。保存名 sbs_park |
| 2025 | 一次証言 | 안세영 "이제는 상대 아닌 내 플레이를 더 분석…두려운 존재 될 것" | 서울신문 트윅 | https://www.twig24.com/news/badminton/2025/06/17/20250617500320 | 同じ取材日の別記事。朴監督「中国勢は待たずに先に仕掛ける」。保存名 seoul_2025 |
| 2023 | 技術解説 | [IS 포커스] 체력·정신력·기술력 '삼위일체', 안세영의 모든 것 | 일간스포츠 | https://isplus.com/article/view/isp202310110007 | 腕の振りの変更（脇から10〜15cm離す）、ドロップ・ハイクリアの使い方、膝負傷後の決勝の戦い方。羅景民・河泰権の解説つき。保存名 isplus_2023 |
| 2026 | 技術解説 | 안세영의 진화가 무서운 이유 [유병철의 스포츠 렉시오] | 더팩트 | https://news.tf.co.kr/read/column/2357399.htm | 2026年世界選手権。試合時間を短くする方向への変化とけがの管理。保存名 tf_evolution |
| 2026 | 一次証言 | 'It's about who can wait longer': Badminton No. 1 An Se-young reveals winning strategy | The Korea Times | https://www.koreatimes.co.kr/sports/20261130/its-about-who-can-wait-longer-badminton-no-1-an-se-young-reveals-winning-strategy | 本人「相手のリズムを崩す」「待つ」。韓国日報記事のAI翻訳を同紙が編集したもの。保存名 kt_wait |
| 2026 | 一次証言 | Badminton star An Se-young says ready to play through pain in pursuit of world title | The Korea Times（Yonhap） | https://www.koreatimes.co.kr/sports/20260814/badminton-star-an-se-young-says-ready-to-play-through-pain-in-pursuit-of-world-title | 左足のけが明け。けがの後は体の使い方がぎこちなくなる、大会が進むと整う。保存名 kt_pain |
| 2025 | 一次証言 | Badminton world beater An Se-young says best is yet to come | The Korea Times（Yonhap） | https://www.koreatimes.co.kr/sports/20251222/badminton-world-beater-an-se-young-says-best-is-yet-to-come | 攻撃が形になったのは2025年12月のファイナルズと本人。保存名 kt_best |
| 2024 | 敗戦分析 | Badminton, India Open: Bruised but not battered – Semi-fit An Se Young steamrolls opponents in Delhi | Scroll.in | https://scroll.in/field/1062367/badminton-india-open-bruised-but-not-battered-semi-fit-an-se-young-steamrolls-opponents-in-delhi | 膝の腱の部分断裂後（回復60〜70%）の動きと、守備に戻る戦い方。保存名 scroll_io2024 |
| 2023 | 対策 | All England: An Se Young Nails It | BWF公式 | https://bwfworldtour.bwfbadminton.com/news-single/2023/03/20/all-england-an-se-young-nails-it | 対陳雨菲。要所でのペースアップ、陳の発言。保存名 bwf_ae2023 |
| 2024 | 敗戦分析 | French Open: Old Demons Return to Haunt Tai Tzu Ying | BWF公式 | https://bwfworldtour.bwfbadminton.com/news-single/2024/03/09/french-open-old-demons-return-to-haunt-tai-tzu-ying | 対戴資穎。膝が万全でない時に四隅へ振られて苦しむ。保存名 bwf_fo2024 |
| 2023 | 敗戦分析 | China Masters: Early Exit for An Se Young, Tunjung | BWF公式 | https://bwfworldtour.bwfbadminton.com/news-single/2023/11/23/china-masters-early-exit-for-an-se-young-tunjung | 対王祉怡の敗戦（膝のけが明け）。王「忍耐」。保存名 bwf_cm2023 |
| 2025 | 敗戦分析 | Singapore Open: 'Now I Can Compete' | BWF公式 | https://bwfworldtour.bwfbadminton.com/news-single/2025/05/30/singapore-open-now-i-can-compete/ | 対陳雨菲の敗戦。本人「ペースを上げられなかった」。保存名 bwf_sg2025 |
| 2026 | 敗戦分析 | A Wobble, but An Se Young Stays on Track ／ An's Epic Quest Ends | BWF公式（World Tour Finals） | https://bwfworldtourfinals.bwfbadminton.com/news-single/2026/12/11/ans-epic-quest-ends/ | 2本を1ファイルに保存。宮崎戦の乱れと王祉怡戦の敗戦（57連勝で止まる）。第一弾の朝鮮日報記事とは別の資料。保存名 bwf_wtf2026 |
| 2022 | 一次証言 | Badminton's An Seyoung exclusive: South Korea's star reveals how she wants to take her game to the next level | Olympics.com | https://olympics.com/en/news/badminton-an-seyoung-future-plans-interview | 本人「攻撃の戦術が足りない」。攻撃化の出発点。保存名 olympics_2022 |
| 2022 | 対策 | 山口茜 世界2連覇へ東京五輪金メダリストと激突 | 東スポWEB | https://www.tokyo-sports.co.jp/articles/-/233509 | 2022年世界選手権準決勝で勝った山口の発言（タッチを早く）。保存名 tospo_2022 |
| 2026 | 対策 | 안세영 깜짝 고백! "점수 안 보고 쳤는데 끝나서 신기했다…" | 엑스포츠뉴스 | https://www.xportsnews.com/article/2157495 | 2026年インドネシアOP準決勝。陳雨菲のハーフスマッシュに混乱したと本人。保存名 xports_ino2026 |
| 2026 | 技術解説 | 안세영, 228승 2패 '승률 99.130%' … | 엑스포츠뉴스 | https://www.xportsnews.com/article/2211128 | 第1ゲームを取った試合の勝率、ファイナルゲーム19連勝。同紙の独自集計で、公式統計ではない。保存名 xports_game1 |
| 2023 | 技術解説 | 韩国天才少女安如磐石 谁来撼动安洗莹？ | 杭州网 | https://hznews.hangzhou.com.cn/wenti/content/2023-09/11/content_8616044.htm | 3ページを1ファイルに保存。テンポの切り替え、陳雨菲との球風の違い。保存名 hznews_2023 |
| 2026 | 対策 | 亚运会｜陈雨菲：走过人生的"必修课" | 新华网 | https://www.news.cn/sports/20260928/331a1e2e03ac4785809719928bc0b114/c.html | 2026年アジア大会準決勝で敗れた陳雨菲の発言。陳は足のけがを抱えていた。保存名 xinhua_cyf2026 |

既存KBと引用が重なった5件（plos_ml、cn_wc2023sf、tf_evolution、kt_wait、bwf_wtf2026 の各1件）は、取り込み時に自動で落ちる。第一弾の一覧には無いが、これらの資料は既にKBで使われている。

#### 見つけたが使わなかったもの

| 年 | 種別 | 題 | 媒体 | URL | 一言メモ |
|---|---|---|---|---|---|
| 2024 | 論文 | "冠军环境"视域下羽毛球女子单打运动员安洗莹的制胜规律研究 | 体育科技文献通报 | https://search.napstic.cn/literature/periodical/010tykjwxtb202401016 | 抄録に結果が書かれておらず、本文未取得。対陳・戴・山口・マリンの分析で、本文が取れれば有望 |
| 2023 | 一次証言 | An Se-young exclusive: "If you think of it as pressure, it becomes pressure." | Olympics.com | https://olympics.com/en/news/badminton-an-se-young-dealing-with-pressure-top-ranking | 本文は取得したが、戦い方の話が無い |
| 2025 | 一次証言 | 安洗莹：我还不是"女林丹"，也别叫我"天才少女" | 新华网 | https://www.news.cn/sports/20251221/ae2402f6cb1a427eb9af775c9ab36935/c.html | 経歴とけがの話が中心で、配球や戦術に使える記述が無い |
| 2025 | 技術解説 | Towards immortality: Can Korean sensation An Se-young become the next Lin Dan - an analysis | The Star（Xinhua） | https://www.thestar.com.my/aseanplus/aseanplus-news/2025/12/25/towards-immortality-can-korean-sensation-an-se-young-become-the-next-lin-dan---an-analysis | 一般的な評価だけで具体性が無い |
| 2026 | 技術解説 | "안세영, 안무 세심하게 짜여진 공연 보는 듯…" | 엑스포츠뉴스 | https://www.xportsnews.com/article/2212883 | インドのSportstarの分析記事を韓国語で要約した二次記事。Sportstarの原文を見つけられず、使わなかった |
| 2026 | 敗戦分析 | "분명 15-15였는데 끝은 21-16" 상대도 인정한 안세영의 위력 | 머니투데이 | https://www.mt.co.kr/sports/2026/08/20/2026082021181038134 | Flashscoreの記事の又引き |
| 2025 | 対策 | "안세영? 별거 없어" 中지도자 무시 발언 따끔 지적 | OSEN | https://osen.co.kr/article/G1112685732 | 新浪のコラムの又引き。中国側の「四隅に振って体力を削る」方針の話は原文で確かめたい |
| 2025 | 技術解説 | 一瘸一拐仍能劈杀！韩媒热捧安洗莹 | 手机新浪网 | https://sports.sina.cn/others/2025-12-21/detail-inhcqhhm7227482.d.html | 個人投稿風の記事で出どころが不確か |
| 2023 | 一次証言 | "I Gritted My Teeth and Endured" An Se-young Had a Muscle Tear During the Final | The Asia Business Daily | https://www.asiae.co.kr/en/article/2023100920444892426 | 機械翻訳で、翻訳の正確さを保証しないと明記されている。第2ゲームをわざと落としたという発言は韓国語原文で確かめたい |
| 2025 | 一次証言 | 안세영 "몸 상태 끌어올려…기운 좋은 파리서 2연패" | 경향신문 | https://www.khan.co.kr/article/202508182018035/ | 膝の回復状況と意気込みだけ |
| 2026 | 一次証言 | Badminton star An Se-young says is nearly back to full health | The Korea Times | https://www.koreatimes.co.kr/sports/20260729/badminton-star-an-se-young-says-is-nearly-back-to-full-health | 左足の回復80〜90%という報告だけ |
| 2023 | 敗戦分析 | China's Wang downs world No. 1 An at badminton China Masters | CGTN | https://news.cgtn.com/news/2023-11-23/China-s-Wang-downs-world-No-1-An-at-badminton-China-Masters-1oXUGx7u7Be/index.html | BWF公式と同じ発言の引用 |
| 2023 | 敗戦分析 | Tzu-ying beat the odds to overcome Se-young | The Star | https://www.thestar.com.my/sport/badminton/2023/12/17/tzu-ying-beat-the-odds-to-overcome-se-young | 本文の冒頭しか取得できなかった |
| 2026 | 対策 | China's Wang says resilience key to stunning win over world No 1 in All England final | SCMP | https://www.scmp.com/sport/china/article/3345972/chinas-wang-says-resilience-key-stunning-win-over-world-no-1-all-england-final | 取得できず（403） |
| 2023 | 敗戦分析 | Korea Open: An Se Young in Year's Ninth Final | BWF公式 | https://bwfworldtour.bwfbadminton.com/news-single/2023/07/22/korea-open-an-se-young-in-years-ninth-final/ | 試合結果が中心 |
| 2025 | 敗戦分析 | All England: Epic Finale on Super Sunday | BWF公式 | https://bwfworldtour.bwfbadminton.com/news-single/2025/03/17/all-england-epic-finale-on-super-sunday/ | 対王祉怡95分の決勝。体調不良（インフルエンザ）の話で、戦術の記述が薄い |
| 2026 | 技術解説 | [나고야 2026] 안세영, 결과도 내용도 완벽한 금메달 | 일간스포츠 | https://isplus.com/article/view/isp202609290190 | 点数の話だけ |
| 2026 | 技術解説 | With over 50 straight wins, can An Se-young become Korea's next GOAT? | Korea JoongAng Daily | https://www.koreajoongangdaily.com/sports/with-over-50-straight-wins-can-an-seyoung-become-koreas-next-goat/12953024 | 他競技の選手との比較論 |
| 2026 | 技術解説 | "안세영, 돈 아닌 열정으로 플레이…" BWF 영어 해설자 | 엑스포츠뉴스 | https://www.xportsnews.com/article/2154094 | 実況の称賛の引用だけ |

マリンとの相性を直接語った資料（2023年世界選手権決勝の本人・マリンの発言など）は、今回は本文を取れるものが見つからなかった。

#### 動画候補（今回は字幕・音声を取っていない）

| 年 | 種別 | 題 | 媒体 | URL | 一言メモ |
|---|---|---|---|---|---|
| 2026 | 動画候補 | 100分钟的史诗级大战！安洗莹恐怖三局提速进攻冲破王祉怡跟随！2026年亚锦赛 | Bilibili | https://www.bilibili.com/video/av116447149890872/ | 2026年アジア選手権決勝（対王祉怡）の解説。3ゲームとも自分から速度を上げた試合とされる。ログイン済みChrome＋Whisperの経路が必要 |
| 2026 | 動画候補 | 安洗瑩 本人出演回（2026-11-29公開） | YouTube 정재형のチャンネル | URL未確認 | Korea Times記事の元になった本人の長い談話。「待つ」「リズムを崩す」、足首と膝のけがの経緯。韓国語字幕が取れれば一次証言として有望 |

### 王適嫻


第一弾（`pipelines/corpus/collection_2026-12-22.md` の wang-01〜07、VC31〜VC37）にある資料は除いた。
本文は curl で取得し、該当段落を原文のまま `wang_shixian_<名前>.txt` に保存した（BWF公式は直接取得が Cloudflare で弾かれるため Web Archive 経由）。
知見は `work/corpus/insights/web_wang_shixian.jsonl`（36件、検査で採用見込み35件・既存KBと引用重複1件）。

#### 使った資料（16件）

| 年 | 種別 | 題 | 媒体 | URL | 一言メモ | 保存名 |
|---|---|---|---|---|---|---|
| 2009 | 敗戦分析 | 羽坛小将王适娴一战成名 亚军身份赢得死忠粉丝 | 中国新闻网 | https://www.chinanews.com/ty/news/2009/10-17/1916218.shtml | 全運会決勝（対王琳）。ネット前と対応力の評価、第3ゲームの体力切れ | chinanews2009 |
| 2010 | 技術解説 | 배드민턴 가문의 ‘신데렐라’ 쑥쑥 컸다 | 주간경향 | https://weekly.khan.co.kr/article/201001281111451 | 韓国OP決勝（対ソン・ジヒョン）。「典型的な守備中心」、ハーフスマッシュに弱い | khan2010 |
| 2011 | 一次証言 | SS FINALS Day 4 – Bae can do no Wang | Badzine | https://www.badzine.net/2011/01/ss-finals-day-4-bae-can-do-no-wang/ | ペ・ヨンジュ「精密な選手」 | badzine_ssf2011 |
| 2011 | 技術解説 | ALL ENGLAND 2011 Finals – Wang Shixian to take the trophy home | Badzine | https://www.badzine.net/2011/03/all-england-2011-finals-wang-shixian-to-take-the-trophy-home/ | 全英決勝（対廣瀬）。攻撃的クリア→スマッシュ、ゲームポイントでの攻め | badzine_ae2011 |
| 2011 | 敗戦分析 | SINGAPORE OPEN SF – Last Wang standing | Badzine | https://www.badzine.net/2011/06/singapore-open-sf-last-wang-standing/ | バウン戦。強打を守れず乱れた（本人談） | badzine_sg2011 |
| 2012 | 敗戦分析 | 女羽“四选三”王适娴出局 外战胜率低是硬伤 | 信息时报／新浪体育 | http://2012.sina.com.cn/cn/bd/2012-07-11/10199769.shtml | ロンドン五輪落選の背景。外国勢に10敗、孫志安「打法に新しい変化がない」 | sina_london2012 |
| 2012 | 対策 | SS FINALS Day 2 – Wang Shixian’s struggle for redemption | Badzine | https://www.badzine.net/2012/12/ss-finals-day-2-wang-shixians-struggle-for-redemption/ | ソンがバック側を狙う。後方へのフットワークに難、ネットは支配 | badzine_ssf2012_sung |
| 2012 | 技術解説 | SS FINALS SF – Wang makes it to Sunday | Badzine | https://www.badzine.net/2012/12/ss-finals-sf-wang-makes-it-to-sunday/ | インタノン戦。バック奥へ集める戦術が有効、本人のインタノン評 | badzine_ssf2012_intanon |
| 2013 | 一次証言 | WORLDS R32 – Wang Shixian: “It’s quite normal to lose one game” | Badzine | https://www.badzine.net/2013/08/worlds-r32-wang-shixian-its-quite-normal-to-lose-one-game/ | 白驍馬戦83分。陳金の指示（深い球）と風、消極的だった第2ゲーム | badzine_wc2013 |
| 2013 | 敗戦分析 | SUPERSERIES FINALS SF – Tai-Wang match a thriller | Badzine | https://www.badzine.net/2013/12/superseries-finals-sf-tai-wang-match-a-thriller/ | 戴資穎戦。守備型で消耗を狙う／戴「王は早く終わらせたがっていた」 | badzine_ssf2013_tai |
| 2014 | 一次証言 | ALL ENGLAND 2014 Finals – Good day to be a World Champion | Badzine | https://www.badzine.net/?p=29150 | 李雪芮戦の勝因「より辛抱強く、ミスが少なかった」（本人） | badzine_ae2014 |
| 2014 | 技術解説 | India Open 2014 – Day 6: Chong Wei’s Wizardry; Shixian Shines | BWF公式（Web Archive） | https://bwfbadminton.com/news-single/2014/04/06/india-open-2014-day-6-chong-weis-wizardry-shixian-shines | 李雪芮戦。失ったと見えるラリーも続ける、両ゲーム逆転 | bwf_india2014 |
| 2014 | 一次証言 | 王适娴：希望大家理解谌龙 里约我一定会全力以赴 | 扬子晚报／新浪体育 | http://sports.sina.com.cn/o/2014-06-09/06007199975.shtml | 本人専訪。陳金の型が自分と似ている、張寧との意見の違い、2012落選の反省 | yangzi2014 |
| 2015 | 技術解説 | World No. 1 beaten in straight games in quarter-final by China’s Wang | Gulf News (IANS) | https://gulfnews.com/amp/story/sport%2Findias-australian-open-hopes-ended-by-saina-loss-1.1526500 | 豪州OPネワール戦の勝ち。ミスのなさで連続得点 | gulfnews2015 |
| 2016 | 敗戦分析 | 全英赛-红牌丢分王适娴惜败摘银 | 新浪体育 | https://sports.sina.cn/others/badmin/2016-03-14/detail-ifxqhmve9140540.d.html?vt=4 | 全英決勝（対奥原）99分。第2ゲームの修正、ファイナルの消耗 | sina_ae2016 |
| 2016 | 敗戦分析 | 8载年华一场空王适娴再度落选 奥运距她咫尺天涯 | 新浪体育 | http://2016.sina.com.cn/china/2016-07-19/doc-ifxuapvs8790762.shtml | リオ落選の背景。「伝統的な中国女子単の打法」で安定だが突出せず | sina_rio2016 |

#### 見つけたが使わなかった資料

| 年 | 種別 | 題 | 媒体 | URL | 一言メモ（使わなかった理由） |
|---|---|---|---|---|---|
| 2013 | 論文 | 我国羽毛球女单运动员王适娴的技战术分析 | 体育科技文献通报系（CNKI: TYHS201303023／維普） | http://dianda.cqvip.com/Qikan/Article/Detail?id=46195145 | 個人名の技戦術分析（前場が精巧・拉吊突撃・主動攻撃の意識不足）。本文・抄録とも取得できず（ログイン必要）。次回 CNKI 経由で取得したい最有力 |
| 2017 | 論文 | 羽毛球单打运动员山口茜VS王适娴技术特点分析（袁玉鹏ほか） | 牡丹江师范学院学报（自然科学版）2017年第1期 | https://www.scholarmate.com/S/NtSihI | 2015年ジャパンOP準決勝の発球・前中後場・得失点の統計。ページが空で本文未取得 |
| 2015 | 論文 | 羽球女單慣性技術分析-以王適嫻為例 | 臺灣博碩士論文知識加值系統（修士論文） | https://ndltd.ncl.edu.tw/cgi-bin/gs32/gsweb.cgi/login?o=dnclcdr&s=id%3D%22103UT005417016%22.&searchmode=basic | 2014年アジア大会・全英のサービス落点と返球位置の割合。CAPTCHA で未取得 |
| 2012 | 敗戦分析 | London 2012 Olympic Games Qualification: Li Xuerui’s London calling | BWF公式 | https://olympics.bwfbadminton.com/news-single/2012/07/10/london-2012-olympic-games-qualification-li-xueruis-london-calling | 本文取得済み。ランキングと結果の経過だけで、戦い方の記述がない |
| 2014 | 技術解説 | All England 2014 – Day 6: All England thrice as nice | BWF公式 | https://bwfbadminton.com/news-single/2014/03/09/all-england-2014-day-6-all-england-thrice-as-nice | 本文取得済み。決勝の記述が1文だけで、Badzine の同試合記事と重なる |
| 2014 | 敗戦分析 | Epic Battles in Ballerup | BWF公式 | https://bwfworldchampionships.bwfbadminton.com/news-single/2014/09/01/epic-battles-in-ballerup/ | 本文取得済み。王適嫻は名前が出るだけ |
| 2016 | 対策 | 女羽之谜 | 广州日报／凤凰网 | https://news.ifeng.com/c/7fctUo1a4SS | ユーバー杯マリン戦と3選2の経過。第一弾 wang-06 と同じ試合で、戦術の記述はない |
| 2016 | 対策 | China Brook No Challenge – Uber Cup Review | BWF公式 | https://bwfthomasubercups.bwfbadminton.com/news-single/2016/05/27/china-brook-no-challenge-uber-cup-review/ | 本文取得済み。マリン戦87分の結果だけ |
| 2016 | 一次証言 | 王适娴：释然连2届无缘奥运 盼谌龙男单夺冠补偿 | 羽毛球杂志／凤凰体育 | http://sports.ifeng.com/a/20160720/49455872_0.shtml | 落選後の本人専訪。心境が中心で、戦い方の話がない |
| 2016 | 敗戦分析 | 无缘奥运只因积分是硬伤 王适娴遗憾落选里约 | 搜狐体育 | https://m.sohu.com/n/460356981/ | 落選の経過（積分順）。戦い方の記述がない |
| 2016 | 敗戦分析 | Wang Shixian joins China’s retired list | Badzine | https://www.badzine.net/2016/09/wang-shixian-joins-chinas-retired-list/ | 引退の事実関係だけ |
| 2016 | 敗戦分析 | Saina Nehwal beats Wang Shixian 21-16 21-19（アジア選手権） | Sportskeeda | https://www.sportskeeda.com/badminton/badminton-asia-championships-2016-saina-nehwal-storms-into-semis-straight-sets-victory-wang-shixian | 点の経過だけ |
| 2014 | 敗戦分析 | Saina loses in the quarter-finals of the 2014 All England | Sportskeeda | https://www.sportskeeda.com/badminton/saina-nehwal-loses-in-the-quarter-finals-of-the-2014-all-england-badminton-championships | 点の経過だけ |
| 2017 | 敗戦分析 | 王适娴摘银憾别全运，国羽女单“二王一李”时代就此落幕 | 澎湃新闻 | https://m.thepaper.cn/newsDetail_forward_1788035 | 2017年全運会決勝（対陳雨菲）。代表引退後で時代の枠外、体力切れの記述は2009年・2016年の資料と重なる |
| 2011-2014 | 技術解説 | Malaysia Open QF 2011／Swiss Open Final 2013／Asian Champs SF 2014／Denmark Open SF 2014 ほか | Badzine | https://www.badzine.net/?s=Wang+Shixian | 本文確認済み。王の記述が結果だけ |
| 2010 | 技術解説 | 业余女单，路在何方 — 细评2010世界羽联总决赛之王适娴的战术、步伐、手法 | 中羽在线（掲示板） | http://bbs.badmintoncn.com/thread-168194-1-1.html | 掲示板の投稿のため対象外 |
| — | — | 国羽女单一流选手李雪芮，王适娴，王仪涵有哪些技术特点和缺陷？ | 知乎 | https://www.zhihu.com/question/27867757 | Q&Aサイトのため対象外 |
| 2025 | — | 网易号の人物記事 | 网易号 | https://www.163.com/dy/article/L3ELRIBJ05568186.html | 自媒体のまとめ記事のため対象外 |

#### 見つからなかったもの

- 引退後の本人の解説・指導での発言（北京体育大学の教員として）は、第一弾の VC37（CCTV）以外に本文のある記事が見つからなかった。
- 本人が共著の総説（王适娴・郭振向、単打の時間構造とエネルギー供給）は検索結果に出たが、本人の戦い方の話ではなく URL も特定できなかった。
- 新しい動画候補（YouTube・Bilibili の解説）は今回の検索では見つからなかった。Bilibili はサイト内検索が必要。

