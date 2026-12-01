# Travel_Like_T-1000
EE332 Final Project

## Hasta la Hough, Baby — T-1000 bar pass-through (v1)

EE332 final project 的第一版代码，对应的 pipeline：

```
slice frames ─▶ 找关键帧段 ─▶ HSV + Hough 提取栏杆 mask ─▶ 递增 dilation（栏杆"长进"人体）
             ─▶ erosion 缩回 ─▶ 关键帧段 glue 回原视频
```

人物始终按原视频运动，只有栏杆 mask 在人物区域内变化：
`M = (B ∩ ¬P) ∪ (morph(B, r(t)) ∩ P)`，其中 B 是栏杆，P 是人物，r(t) > 0 为 dilation，r(t) < 0 为 erosion。
栏杆在人物以外的部分始终不变；长出来的那一圈（ring = M ∖ B）用液态金属、栏杆纹理或纯色填充。

## 真实素材：两段视频衔接（`t1000.py`，当前主流程）

素材（`videos/`）：手机基本不动，`personX_walk_beforeN.mp4` = 人从栏杆后方走到栏杆背后站定，
`personX_walk_afterN.mp4` = 人站在栏杆前（镜头这一侧）然后走开。同一个 N 是一组。中间"穿过栏杆"那一段没法拍，由程序生成：

```
Mask R-CNN 人物先验 ─▶ SIFT+RANSAC 单应性：两段所有帧都配准到 before 最后一帧（栏杆像素级锁定，切点无跳变）
  ─▶ clean plate：每段做带 mask 的逐像素中值（人被先验排除），一段从没见过的像素用另一段补（含整体色彩增益）
  ─▶ 栏杆：V 通道 black-hat 形态学 + 形态学重建（长竖线做 marker，保留"大部分是 marker"的连通域 = 整片栅栏）
  ─▶ 切点两端的人：对 plate 做背景减除，限制在先验内，形态学 + CCL + 填洞；栏杆后的人桥接栏杆缝隙并 inpaint
  ─▶ 生成过渡段（--mode morph，默认 1.4 s = 42 帧）：
       · 切点：before 最后一帧（A，人在栏杆后）定格，after 第一帧（B，人在栏杆前）定格，中间生成
       · A 图层：被栏杆挡住的竖条只用可见人体像素（最近邻）填充；按剪影高度/顶部/水平中心求【相似变换】对齐到 B
       · 形状：A、B 剪影的【有符号距离场】（距离变换，内正外负）线性插值，零等值线 = 中间剪影（始终是实心）
       · 颜色：A→B 的 DIS 稠密【光流】（高斯平滑 + 幅值截断）对齐后交叉溶解；图层从 A 的位置/大小移动到 B 的
       · split warp：身体被竖杆"挤开"（每个栏杆间隙内的内容压缩到两侧），宽度跟栏杆半径联动
       · 液态金属：身体部分金属化（亮度拉伸 + 距离变换高度图 → Sobel 法线 → 反射/高光），中段最强
       · 栏杆的有符号形态学（effects.py，'pass' 时间表）：前半段用水平线结构元【膨胀】，栏杆"长进"身体，
         长出的环做液态金属填充；后半段用椭圆结构元【腐蚀】，直到栏杆在身体内消失（人到了栏杆前）
     （--mode walk：v2 步态循环 + 液态金属；--mode slice：v4 逐格穿栏；都保留作对比。
       v4 slice 的成片和 slides 备份在 work/_slice_v4/）
  ─▶ 输出：before 帧 + 生成帧 + after 帧
```

```bash
conda activate cv          # opencv, numpy, scipy, matplotlib, torch(cu128), torchvision, imageio-ffmpeg
python t1000.py --before videos/person1_walk_before1.mp4 --after videos/person1_walk_after1.mp4 --out work/person1_1
bash run_all.sh            # 所有组 -> work/<person>_<n>/；额外参数会传给 t1000.py
```

每组输出：`result.mp4`（成片）、`result_annotated.mp4`（每帧标 before/generated/after）、`join_slowmo.mp4`（衔接处 1/3 速）、
`debug/`（`1_plates` plate 与计数图、`2_fence` 栅栏各步 + 中心线、`3_person` 切点两端的 mask/inpaint/光流、
`3_walk` 速度曲线与切点、步态周期代价曲线、走路循环、整条时间轴上的轨迹图（before/生成/after 是否连续），
`3_slice` 栅栏格子划分图与 frontness 图（slice 模式），`4_transition` 每 3 帧的 9 宫格中间结果（walk 模式另有 `schedules.png`；morph/slice 的时间曲线见 `slides/S10_schedules.png`）、`transition_contact_sheet.png`、`run.json` 全部参数和指标）。
`cache/` 里缓存了 Mask R-CNN 结果和单应性，第二次运行约 45 s。

**`slides/`（做 PPT 用的中间产物，每组都有，`slides/README.md` 有每张图的中文说明）：**

| 文件 | 内容 |
|---|---|
| `S00_pipeline_overview.png` | 总览：每一步的代表结果，箭头串起来 |
| `S01_inputs.png` | 两段输入和切点 |
| `S02_registration.png` | SIFT 匹配（MAGSAC 内点）+ 配准前/后与参考帧的差 |
| `S03_clean_plate.png` | 挖掉人的帧 → 有效样本计数 → 中值背景板 |
| `S04_hsv.png` | BGR → H / S / V 三通道 |
| `S05_blackhat.png` | V → 闭运算（横/竖线结构元）→ black-hat = 闭运算 − V → 阈值 |
| `S06_fence_morphology.png` | 开/闭运算 → CCL → 1x121 开运算得到 marker → 形态学重建 → 栅栏掩膜 |
| `S07_fence_hough.png` | Canny → Hough 直线 → Hough 累加器 → 栏杆中心线 |
| `S08_person_mask.png` | 人体：先验 → Lab 背景差 → 阈值 + HSV 阴影 → 开运算 → 减遮挡 → 闭运算桥接 → 最大连通域 + 填洞 |
| `S09_morph_layers.png` | Morph 输入：A 被挡住的竖条 → 填充 → 相似变换对齐到 B；DIS 光流（HSV 可视化）→ A/B 有符号距离场 → 插值 |
| `S10_schedules.png` | 栏杆半径 r（>0 膨胀 / <0 腐蚀）、相似变换、SDF/颜色混合 β、split 宽度、金属化程度随时间的曲线 |
| `S11_transition_ops_over_time.png` | 各步骤随时间演化的矩阵（行 = SDF 剪影 / 栏杆有符号形态学 / split warp / 液态金属 / 结果，列 = 时刻） |
| `S12_step_XXX.png` | 8 个关键帧的 9 宫格（定格 A / 定格 B / SDF 剪影 / 光流颜色 morph / split warp / 金属化 / 栏杆膨胀·腐蚀 / 环的金属填充 / 结果） |
| `S13_output_filmstrip.png` | 输出胶片条（红框 = 生成帧） |
| `process_grid.mp4` | 生成段每帧的 9 宫格过程视频（10 fps） |

| 参数 | 含义 |
|---|---|
| `--mode morph / walk / slice` | v1 定格 morph（默认）/ v2 步态循环 + 液态金属 / v4 电影式逐格穿栏 |
| `--pass-end`, `--fill-end`, `--cell-delay` | slice：栅栏平面扫过整个身体的时间点、测地膨胀填满各格的时间点（决定每帧膨胀步长）、每格随机延迟 |
| `--edge-w` | slice：液态前沿（R 的内形态学梯度）宽度 px |
| `--gamma0` | slice：一格刚穿出来时的深度（0 = before 姿态，1 = after 姿态），越大错位越明显 |
| `--seam-shade`, `--seam-metal` | slice：接缝卷边阴影强度、液态金属（HSV）强度（默认 0.8） |
| `--lateral-absorb`, `--absorb-sec` | slice：两段之间的横向偏移挪到走开动作里的比例和时长（0 = 关） |
| `--before-end` / `--after-start` | 手动指定切点帧（morph 默认 before 最后一帧 / after 第一帧；slice、walk 自动找切点） |
| `--trans-sec` | 生成段时长；0 = 默认（morph 1.4 s；slice 3.5 s；walk 按距离和步速自动 0.9–2.0 s） |
| `--effect-sec`, `--reform-sec` | 栏杆 dilate/erode 特效时长（以穿越帧为中心）；液态金属重组成 after 人物的时长 |
| `--gait-min/--gait-max` | 步态周期搜索范围（帧） |
| `--r-max` | 栏杆膨胀进身体的最大半径（px，默认 6）；slice 里也是压痕带宽度；split warp 的挤开宽度 = 栏杆半宽 + r |
| `--kernel` | 生长阶段结构元素（默认 `hline`，只横向长）；腐蚀阶段固定用椭圆 |
| `--body-chrome` | 全身金属化峰值（0–1，默认 0.4） |
| `--no-split` / `--no-flow` | 消融：关掉身体挤开 / 只用相似变换不做光流 |
| `--diff-thresh`, `--bh-thresh`, `--bh-vmax` | 背景减除阈值；栅栏 black-hat 阈值 |

## 文件

| 文件 | 作用 | 对应 lecture |
|---|---|---|
| `slicer.py` | 视频 → `frame_00000.png …` + `meta.json`（fps 等） | — |
| `bar_mask.py` | HSV 阈值（或 `--bar-color blackhat`：V 通道 black-hat）→ 形态学 → Canny → Hough → 每条线回贴 mask 求中心/宽度/长度 → 参数化栏杆 mask；`--mask-mode lattice`：形态学重建取整片栅栏（像素级）。可单独运行 | Color seg, Morphology, Edge, Hough |
| `person_mask.py` | 背景减除（Lab 距离）+ HSV 去阴影 + 开闭运算 + 连通域 + 填洞 | Binary analysis / CCL |
| `effects.py` | r(t) 调度、dilation/erosion、ring 填充（chrome / extrude / flat）、图层合成 | Morphology, Edge（Sobel 求法向） |
| `process.py` | 单段视频 / 合成 demo 的主程序：串起以上模块，自动找关键帧段，输出处理后的帧和全部 debug 图 | — |
| `glue.py` | 帧 → 视频：处理过的帧覆盖原帧；可左右对比、可拷回原音轨 | — |
| `hsv_picker.py` | 调栏杆的 HSV 范围（滑条窗口，或给一个 ROI 自动建议） | Color models |
| `compare.py` | 多组输出拼成对比图（消融实验用） | — |
| `synth_test.py` | 生成合成测试场景（栏杆 + 走向镜头的人 + 影子 + 噪声），没拍素材也能调通 | — |
| `run_demo.sh` | 在合成场景上把整条流程跑一遍 | — |
| `t1000.py` | **真实素材主程序**：before/after 两段衔接 + 生成穿越段（见上） | 全部 |
| `align.py` | SIFT + RANSAC 单应性配准（稳像 + 两段对齐） | Features, RANSAC, Homography |
| `walk.py` | 人的几何（脚 / 中心 / 身高）、速度、切点检测、步态周期、Hermite 轨迹、相似变换 | — |
| `slides.py` | slides 素材：每一步的带标题图（S00–S13）、9 宫格过程视频、`slides/README.md` 说明 | — |
| `utils.py` | 公共小工具（I/O、中值背景、overlay / panel / 曲线图） | — |
| `person_dl.py` | torchvision Mask R-CNN 人物先验（只当粗 mask / ROI 用） | — |
| `video_io.py` | 读整段视频、H.264 输出（系统 ffmpeg 或 imageio-ffmpeg） | — |
| `run_all.sh` | 对 `videos/` 里每一组跑 `t1000.py` | — |

## 安装和 demo

```bash
pip install -r requirements.txt        # 另外建议装 ffmpeg（输出 H.264、拷音轨）
bash run_demo.sh                       # 约 1 分钟，结果在 work_demo/
```

## 用自己的素材

### 拍摄（两种模式）

**plate 模式（推荐）**：三脚架不动，锁定曝光、白平衡和对焦。
1. `plate.mp4`：有栏杆、没人，2 秒。栏杆可以用门框里竖着的 PVC 管或晾衣杆，颜色和墙要有区别。
2. `walk.mp4`：把栏杆拿走，先空镜 1–2 秒（用来建背景），然后人从栏杆后方走向镜头，经过栏杆原来的位置。

**single 模式**：栏杆本来就在视频里（例如人站在真栅栏后面）。可以用，但 erosion 阶段被栏杆挡住的身体部分从来没被拍到，只能 inpaint，效果比较粗糙。

另外，墙面颜色尽量别接近肤色，否则背景减除会漏掉脸。

### 运行

```bash
# 0) 切帧（宽度缩到 960 能快很多）
python slicer.py walk.mp4 --out work/frames --resize-width 960

# 1) 先单独调栏杆检测，直到 debug/bars/06_bars_fitted.png 里每根栏杆正好一条线
python hsv_picker.py plate.png                       # 拖滑条，按 q 会打印 --hsv-lo/--hsv-hi
python hsv_picker.py plate.png --roi X Y W H         # 或者：框一块栏杆，自动给建议范围
python bar_mask.py plate.png --out work/debug/bars --hsv-lo ... --hsv-hi ...

# 2) 主程序（--plate 接图片或视频都行，视频会取中值）
python process.py --frames work/frames --plate plate.mp4 --out work/processed --debug work/debug \
                  --hsv-lo ... --hsv-hi ... --r-max 25 --schedule pass --fill chrome

# 3) 拼回视频
python glue.py --orig work/frames --proc work/processed --out result.mp4 --audio walk.mp4
python glue.py --orig work/frames --proc work/processed --out compare.mp4 --side-by-side
python glue.py --orig work/debug/4_panels --out debug_panels.mp4 --fps 4
```

关键帧段默认自动检测：人物 mask 最低点（脚）的 y 坐标越过栏杆底端的那一帧记为 t_c，关键帧段为 t_c ± 0.4 s。
自动检测不准时可以手动指定：`--key-start 40 --key-end 65`。

## 每一步的中间结果（调试时看这些）

| 文件夹 / 文件 | 正常应该看到 | 不对时先查 |
|---|---|---|
| `debug/1_bars/01_hsv_raw.png` | 栏杆是白条，可能还有同色的其他东西 | 栏杆不全 → 放宽 HSV；背景一大片白 → 收紧 S/V |
| `02_hsv_clean.png` | 噪点没了，栏杆连续 | `--open-k`、`--close-k` |
| `04_hough_lines.png` | 每根栏杆左右各一条线，同色物体（海报、门框）也可能有线 | 线太少 → 降 `--hough-frac` |
| `05_hough_space.png` | θ≈0° 处一排成对的亮点（竖栏杆），±90° 处是横栏杆 | 报告里可以直接用这张图 |
| `06_bars_fitted.png` | 每根栏杆一条中心线并标注宽度；海报这类不细长的物体已被剔除 | 宽度偏大 → mask 有光晕，收紧 HSV；漏检 → `--max-width`、`--min-aspect` |
| `09_bar_matte.png`（plate 模式） | 栏杆的软 alpha，边缘有抗锯齿 | — |
| `debug/2_person/`（t_c 那一帧） | 02 原始前景 → 03 紫色为去掉的影子 → 04 形态学 → 05 连通域着色 → 06 最终 mask | 缺脸 → 降 `--diff-thresh`；影子没去掉 → 检查 03 |
| `debug/3_key_segment/foot_curve.png` | 脚的 y 坐标单调上升，与 bar bottom 相交处即 t_c | 曲线乱跳 → 人物 mask 有问题 |
| `radius_schedule.png` | bulge：0→r_max→0；pass：0→r_max→负值（栏杆在人体内被腐蚀掉） | — |
| `debug/4_panels/` | 原帧、人物 mask、区域图（红 = 栏杆，黄 = 长出的 ring，蓝 = 被腐蚀掉的栏杆）、结果，chrome 模式下还有法向图和填充图 | 拼成视频逐帧看 |
| `debug/run.json` | 本次运行的全部参数和关键帧段 | 做实验时用来对应结果 |

## 主要参数

| 参数 | 含义 |
|---|---|
| `--r-max` | dilation 最大半径（px），建议取栏杆宽度的 1–2 倍，人离镜头越近可以越大 |
| `--schedule bulge` | 先长再缩回原 mask。人穿越后仍在栏杆后面（就是你原来的设计） |
| `--schedule pass` | 先长，再一直腐蚀到栏杆在人体内消失；关键帧段之后人画在栏杆前面，前后过渡不会跳变 |
| `--kernel ellipse / hline` | 结构元素形状；`hline` 只横向生长，竖栏杆会像被"挤开" |
| `--fill chrome / extrude / flat` | 液态金属（距离变换 → 高度 → Sobel 法向 → 环境反射）/ 取最近栏杆像素的颜色（栏杆变粗）/ 纯色 |
| `--feather` | ring 边缘羽化 |
| `--chrome-round`、`--chrome-reflect` | 金属边的圆角宽度、反射强度 |

## 对比实验怎么跑

每组实验只改一个参数，输出到不同文件夹，再用 `compare.py` 拼图：

| 实验 | 改什么 | 看什么 |
|---|---|---|
| 栏杆检测 | `--mask-mode hsv / parametric / both`，扫 `--hough-frac` | 06/07 图；和手标栏杆中心线的位置误差 |
| 人物分割 | `--no-shadow` vs 默认；`--diff-thresh` | 2_person 各步；和手标 mask 的 IoU |
| 生长方式 | `--kernel ellipse / hline`；`--r-max` | 结果对比图 |
| 调度 | `--schedule bulge / pass` | 关键帧段结束处是否跳变（看相邻帧差） |
| 填充外观 | `--fill chrome / extrude / flat` | 对比图 + 同学盲评 |
| 关键帧段 | 自动 t_c vs 手动 `--key-start/--key-end` | foot_curve 图，差几帧 |

## 已知限制和下一步

- t_c 只用"脚越过栏杆底"来判断，假设人基本正对镜头走、地面平整。
- single 模式下 erosion 露出的身体靠 inpaint 补，比较糊，最终成片建议用 plate 模式。
- ring 目前只是覆盖人物像素。想要更接近电影里"身体被分开"的效果，可以在 `effects.py` 的 `Compositor.render` 里，在 ring 填充之前加一步沿栏杆法向的后向映射（split warp）。想引入 pattern / feature extraction 的话，也是在这个函数里加一种新的 `--fill`。
