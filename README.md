# score-digitizer

把拍下来的吉他谱（五线谱 + 六线谱）变成保留原貌的矢量谱，并能在电脑上播放。

仓库里只有程序，以及每页的坐标和符号名字，可以当作设置的例子。原书照片、整首的音符和成品谱面因为原谱有版权，都不在仓库里，
所以 `dear`、`bunmei1` 这些例子不能直接跑；换成自己的照片，照下面的说明新建一页就行。

## 使用

需要 macOS、[uv](https://docs.astral.sh/uv/) 和 node；试播检查还需要 Google Chrome。

```bash
./run.sh dear                                  # 从照片到成品，约 20 秒
uv run python scripts/check_page.py dear       # 用浏览器试播几秒并截图
```

成品按曲子放在 `dist/<曲名>/`，双击 `<曲名>.html` 就能播放，不用开服务器：

- `player.js`：播放器，所有页共用（源文件 `player/player.js`）。
- `dear.js`、`dear2.js`：每页一个数据文件。每个符号的形状只存一次，谱面上只记位置。
- `guitar.js`：钢弦吉他的录音采样，每个半音一个，所有曲子共用（源文件 `player/guitar.js`，由 `scripts/sounds.py` 生成，一般不用再跑）。
  采样来自 [tonejs-instruments](https://github.com/nbrosowsky/tonejs-instruments)（Nicholaus Brosowsky，CC BY 3.0），公开分享时要保留署名。
- `<曲名>.m4a`：整首的录音，用同一套采样生成。
- `<曲名>.mid`、`<曲名>（单文件）.html`：整首的 midi（音色由打开它的软件决定），以及方便发给别人的单个网页，由 `scripts/export.py` 生成。

一首曲子有几页，就在各页的 `page.json` 里写同一个 `piece`，用 `part` 排先后。
每页的 svg 和 midi 仍在 `build/<名字>/out/`。

## 流程

| 步骤 | 脚本 | 做什么 |
|---|---|---|
| 0 | `scripts/find.py` | 新页才跑：在照片上找谱线、左右边线、没排满的短行，判断书缝在哪一侧，把 `dewarp` 要的都填好（已经写了的不动），并画在 `build/<名字>/find.jpg` 上：绿圈是对准了小节线，蓝圈是谱线没入书缝的地方。哪一侧没把握会说出来，要手工填。`--test` 和已有的坐标比，`--fresh` 丢掉旧坐标重找 |
| 1 | `scripts/dewarp.py` | 去阴影，沿谱线把弯曲的书页展平 |
| 2 | `scripts/vectorize.py` | 符号描成矢量；谱线、小节线、符干、横梁重画成直线 |
| 3 | `scripts/recognize.py` | 把这一页的符号归堆，按起好的名字读出音符和节奏；有疑点就停止 |
| 4 | `scripts/restamp.py` | 模板版谱面：同一堆符号换成它们的平均样子，被线挡住的地方由同类互相补（`vote.py`：谱线、符干压着的点算“不知道”，不算空白），八分音符和装饰音的尾巴按符干末端对齐后同样处理（朝下的上下翻转后一起算），空心符头用内外两个椭圆拟合，短加线画直，连音线（`slurs.py`）拟合成两头尖、中间厚的弧线，和谱线、尾巴糊在一起的回照片里重新找，S / H / P 旁边缺了连音线的也去找；文字和只有一个的符号保持描图 |
| 5 | `scripts/build.py` | 核对音符，生成播放数据 / svg / midi。六线谱和五线谱对不上就停止 |

`midi.py` 写 midi，`scripts/page.py` 管各个文件的位置。

改音符或速度只需重跑第 5 步：`uv run python scripts/build.py dear`

## 每一页的数据：`scores/<名字>/page.json`

- `photo`：照片文件名，放在同一文件夹。照片不进 git。
- `piece`、`part`：属于哪首曲子、第几页。
- `repeat`：反复，都是这一页里的小节号。`start` 从这里开始反复，`first` 是“1.”开始的小节，`end` 弹完这小节折回；可以跨页。
  bis（重复这一段）也这样写：开始的小节写 `start`，结束的小节写 `end`（`dear3` 写 `start`，`dear4` 写 `end`）。
  跳转也写在这里：`segno` 是 𝄋 所在小节，`to_coda` 弹完这小节跳走，`ds` 弹完这小节回到 𝄋，`coda` 是尾声开始的小节。D.S. 之后不再反复。
- `meter`：拍子，`{"小节号": 几个八分音符}`，没写的都是 6（`dear5` 第 1 小节是 2/4，写 4）；`"all"` 改掉整页的默认值（4/4 拍写 `{"all": 8}`）。
- `play`：反复太绕时，直接写整首的弹奏顺序，如 `"1-16 9-15 17-43"`，小节号从整首的第 1 小节数起，写在第一页（见 `bunmei1`）。写了它就不用 `repeat`。
- `tied`：第一拍没有品号、是从别处连过来的小节号（页内第一小节不用写）。
- `bpm`、`capo`、`open_strings`：速度、变调夹、第 1 到第 6 弦的空弦音（MIDI 编号）。
- `dewarp`：照片像素坐标。`left_edge` 是每行最左边的线上的点 `[x, y]`，`spine` 是书脊边缘的点，
  `seeds` 是每组谱线的起点 `[x, 第一条线的 y, 线距, 线数]`，几行就写几组。
  书脊在左边的页用 `right_edge`（每行最右边的点）代替 `spine`，`gutter`、`gutter_right` 是要抹掉的左、右邻页边界，`margins`、`width` 是留白和宽度。
  书脊在右边但最后的小节线仍看得清时，也用 `right_edge`，再用 `bend` 写靠近书脊处的压缩：`[离右边线多远, 压缩到几倍]`；
  `bend` 写 `"auto"` 时由谱线自己算出靠书脊处的弯曲和压缩（推荐），`focal` 是镜头的等效焦距（默认 26 毫米）；
  书脊在左、行首藏进书缝看不见时，`head` 写同一首里行首完整的那一页（如 `"yunami3"`），括号、谱号、调号从那页借；
  `exact_edges` 让左右边线逐点通过，不再取平滑曲线。
  `row_ends`：没有排满的行，写它最后一条小节线在照片上的 x，排满的行写 `null`（见 `bunmei4`）。
- `vectorize`：`grace_stems` 是各行装饰音符干的横坐标，`skip_stems` 是不找符干的横向范围（拍号、升号等），
  `crop` 裁切范围，`erase` 要抹掉的方块，`above` 谱行上方留多高，
  `upright` 符干和小节线整体歪时先扶正，`lines` 直接画的直线（如 bis 的框），`copy` 拿这一页清楚的一块盖住描坏的一块，
  `split` 把粘在一起的两个符号切开的细条 `[x0, y0, x1, y1]`（`symbols.png` 的坐标），
  `letters` 和线糊在一起的字母 `[[第几行（从 0 起）, "H", x, y], ...]`，用这一页同类的样子重画，
  `edge_level` 靠书脊处发灰的字用的深浅界线（一般 150，`bunmei1`、`bunmei3` 用 178）。

核对过的音符可以另放在同一文件夹的 `bars.json`（一个数组，每小节一项；不进 git），**可以没有**；没有就用第 3 步认出来的，有就以它为准，并拿来检验识别结果。每小节 6 个八分音符位置；有十六分音符或三连音时多写一项 `t`，列出每个位置的时间（以八分音符为单位）。
- `tab`：`弦.品`，同时弹的用空格隔开；前缀 `g` 是装饰音，`l` 是连奏（H / P / SL），`n` 是泛音（7、12 等品，见 `page.py` 的 `HARM`），`r` 是按弦的人工泛音（比按的音高八度）。
- `staff`：从五线谱独立读出的音高，用来和 `tab` 核对；`-` 表示没有新音。
- `x`：每个位置的横坐标，光标用。
- `arpeggio`：第一拍是琶音；`grace_offset`：装饰音圆圈往左偏多少。

`dewarp` 由 `find.py` 填，一般不用改（留白 `margins` 除外：谱行上方有标题时可能要加大）；`vectorize` 里的仍要看图手工填。

## 给符号起名：`scores/<名字>/names.json`

新页先跑到 `vectorize`，再跑 `uv run python scripts/name.py <名字>`：它拿已经起过名的页来认，写好 `names.json`。已经验收过的页还告诉它哪些不用起名（连音线碎片、文字、TAB 字母），像这些的就不问，在 `piles.png` 上标 `-`；只列出可能是符号却认不准的，和没见过的样子（标 `?`）。`--test` 看它在起过名的页上做得怎样。
对着 `piles.png` 上的编号补名字：`uv run python scripts/name.py <名字> --set t2=2 s41=whole`（`t` 是六线谱，`s` 是五线谱；编号会随重做变化，也可以写位置：`s1696,5420=grace`）；也可以照下面的办法手写。
借的只是名字，图形仍是每页自己的。加 `--test` 可以在已有名字的页上看它认得准不准。

每页只用自己的符号，不和别的页共用。第 3 步把长得一样的符号归成一堆，画在 `build/<名字>/piles.png`；
只想看归堆结果可以单独跑 `uv run python scripts/symbols.py dear`，它会列出每堆的编号和坐标。

每行写 `[区域, 名字, x, y]`，坐标取这一堆里任意一个符号的中心，整堆就都有名字了：

- `tab` 区域：直接写数字。
- `staff` 区域：`head` 实心符头、`half` 空心符头、`grace` 装饰音符头、`dot` 附点、`sharp` 升号、
  `arpeggio` 琶音、`H`、`P`、`S` 是连奏字母（SL 只标 S）、`clef` 谱号、`triplet` 三连音的 3、`rest`、`rest2`、`rest8` 四分、二分、八分休止符、`flat` 降号、`whole` 全音符、`diamond` 泛音的菱形符头、`segno`、`natural` 还原号、`fermata` 延长号的弧（播放时多停 2 个八分音符，见 `build.py` 的 `HOLD`）、`ignore` 不用管。
- 一堆里混了几种符号时，各写一行，程序会按像哪个来分开。
- 没起名的会用 `head` 的样子再找一遍，用来分开粘在一起的符头；连音线等可以不管。

还不认识：单独带双尾巴的十六分音符。

## 目前的限制

已做过 `dear`（书脊在右，4 行）、`dear2`（书脊在左，5 行）、`dear3`（书脊在右、靠边处弯，5 行）、`dear4`（书脊在左，5 行）、`dear5`（书脊在右，2 行）五页，以及《文明開化》`bunmei1`–`bunmei4`（4/4 拍，最后一页有短行）、《夕波》`yunami1`–`yunami9`（3/4 拍，照片靠书脊处弯得厉害），共用同一套脚本。

- 每行是一组五线谱加一组六线谱，每行小节数不限。
- 默认 6/8 拍、G 大调（midi 里的标记）；别的拍子要在 `meter` 里写明；midi 的标记用 `time`（如 `"3/4"`）和 `sharps`（几个升号，降号写负数）。
- 播放是从头到尾弹一遍，会按 `repeat` 反复和跳转；反复记号、bis 本身不会自动认，要写在 `repeat` 或 `play` 里。
- 行首藏进书缝的页，要等同一首里另一页（不是第一页）的边线填好后再跑 `find.py`，它才知道从哪页借行首。
- 对不上一条弧、或两头都不挨着音符的连音线保持描图（日志里写 `left as traced`）；字母旁边找不到连音线时写 `no slur found at the letter`，要看图。
- 符干只朝下的音算低音声部，播放时音色调暗（`player.js` 的 `DARK`）；其余的音也略微柔化，越高收得越多（`SOFT`）。两个数都是越小越暗。midi 不分音色。
- 各种粗细阈值是按这本书的照片调的，换一本书可能要改。

## 改了脚本以后：旧页不能变

`uv run python scripts/regress.py` 在临时文件夹里从照片重做每个旧页，和快照（`scores/<名字>/accepted.json` 音符、`accepted.png` 画面）比，约半分钟；不碰现有成品。
`run.sh` 做新页时会自动跑，旧页有变化就停下，不导出。
新页看过没问题后，用 `regress.py --accept <名字>` 存快照。快照只留在本机，不进 git。

## 检查时看什么

第 2 步会列出没当成符干的竖线（`not a stem`）、丢失（`lost`）和多出（`added`）的笔画。
Dear 正常时，`lost` / `added` 只出现在 x≈390、y≈1240–1420 的双小节线，因为它被扶正了。
第 3 步的 `CHECK` 是五线谱、六线谱、节奏三者对不上，或最后一个音没到小节末尾的地方。
`regress.py` 只比画面上较大的变化，字母、短线这类小地方仍要放大看。
最后仍要看一遍谱面：波浪线、字母 H、叠放的数字最容易被误伤。

连音线若大半压在谱线上，程序定不出两端，可在 `page.json` 的 `vectorize` 里加 `slur_ends`：`[[左x, 左y, 右x, 右y], ...]`（`symbols.png` 的坐标）。
连音线和谱线糊成一条粗杠时，用 `slurs` 直接画：`[[左x, 左y, 右x, 右y, 拱多高], ...]`，向上拱写正数，向下弯写负数。
字母粘在一起或压在谱线上时，用 `letters` 照同页别的字母重画：`[[第几行（从 0 数）, 字母, 中心x, 中心y], ...]`（见 `bunmei1`）。

## 许可

代码用 [MIT 许可](LICENSE)。例外：

- `player/guitar.js` 里的吉他采样来自 [tonejs-instruments](https://github.com/nbrosowsky/tonejs-instruments)（Nicholaus Brosowsky，[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)，经过裁剪和调整音量），转发时保留署名。
- 描图用的依赖 potracer 是 GPLv2 或更新版本，不包含在仓库里；把它和本程序打包在一起分发时，要遵守 GPL。

请只处理自己有权使用的谱子。
