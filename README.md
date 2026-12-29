# KN-Web

Kerr–Newman 黑洞 WebGPU 渲染与在线科普演示

物理实现遵照 baopinshui `BlackHole_common.glsl`。后处理已接通：星空 → 半分辨率 KN 预计算 → 全分辨率合成 / 边缘重追踪 → HDR / TAA / Bloom / 显示映射。支持星空 / 方向网格切换及 Schwarzschild、Kerr、KN 预设。吸积盘、喷流与致密星表面已按原模型接入；最大延拓、负 r 片、白洞与六组原多宇宙背景已接入，默认关闭。

## 启动

Node.js 22.18+，npm：

```sh
npm ci
npm run dev
```

打开 http://127.0.0.1:5173/ 。可使用支持 WebGPU 的 Safari、Firefox、Chrome 或 Edge；远程访问需要 HTTPS。项目按实际 API 能力检测，不按浏览器名称拦截。

- Safari：Safari 26+，并使用 macOS 26+ / iOS 26+ / iPadOS 26+；只升级 Safari、仍运行较早的 macOS，不代表 WebGPU 可用。
- Firefox：Windows 从 141 起支持；Apple Silicon Mac 建议 147+，支持较早的受支持 macOS。其他系统与设备以浏览器实际开放的 WebGPU 能力为准。
- Chrome / Edge：使用已启用 WebGPU 的版本与受支持的系统、GPU；必要时检查硬件加速设置。

沿用标准 WebGPU 初始化与着色器编译检查，画布使用浏览器推荐格式及默认 sRGB，预计算不依赖可选的 float32 纹理过滤功能。不提供 WebGL 降级。

支持条件及实测边界见 [浏览器兼容说明](docs/browser-compatibility.md)。

```sh
npm test                              # 快速 CPU 回归
npm run build                         # TypeScript 检查 + Vite 构建
npm run test:module -- emission        # 盘 / 喷流函数 + 完整光线原 GLSL 对照
npm run test:module -- observer grid   # 按需选择多个模块，共享依赖只执行一次
npm run test:render                    # 139 场景全 / 半渲染、背景、采样和参数回读
npm run test:module -- specialization  # 已启用优化的参考路径对照
npm run test:all                       # 完整验证；不含已删除的一次性性能实验
npm run test:module -- all --plan      # 只显示去重后的命令
npm run test:clean                     # 预览 generated 清理范围
npm run test:clean -- --apply          # 保留图片 / 论文数据，删除可重建中间文件
npm run preview                       # http://127.0.0.1:4173/
```

原生 GPU 对照是可选开发验证工具，需要 macOS Metal、Rust/Cargo、Python 3、glslangValidator；不属于前端运行依赖。图像与后处理验证另需 Python Pillow；TAA 宿主对照另需 clang++ 和 GLM（当前路径 `/opt/homebrew/include`）。原函数快照位于 `reference/`；六组星空资产位于 `public/cubemaps/`，校验清单位于 `reference/extension-cubemaps.json`。

## 黑洞场景与电荷

默认进入原有单黑洞场景。在面板的「黑洞场景」中切换，点击「居中观察 · 32 Rs」可将镜头对准系统中心。切换场景保留相机，重置相机会重新初始化四维轨迹。

- **单黑洞**沿用有符号电荷 Q*，新增磁荷 P* 和「虚电荷与虚磁荷」。实数模式下度规的无量纲电荷项为 Q*² + P*²，开启虚电荷后取负。单独将 Q* 改为负数仍表示负实电荷。四维观者使用电场和对偶磁场，虚数模式下观者 q/m 也乘 i，洛伦兹力反号。可试 a* = 0.8、Q* = 0.6，再切换虚电荷。强场下可按 `91305ca` 的建议把质量系数调到 7，帧率会降低。
- **双黑洞 · 旋近与合并**采用本机 `npgs` 等质量示例，初距 8 Rs，两个 a* 均为 0.3、无电荷。时间单位 M 为系统初始总质量对应的几何时间。默认每秒播放 8 M，再乘「时间倍率」。支持暂停、负速、回到初始时刻和输入时刻定位，手动定位会暂停。播放范围为 −512 到 384 M。合并结束约在 179.85 M，因光行时延，远处相机看到的合并更晚。可在 32 Rs 视角分别查看 165 M 和 300 M。
- **多黑洞 · 自定义静态**支持 2–4 个固定位置的黑洞。选择成员后编辑质量比、自旋、实电荷和 XYZ，数量减少后保留隐藏成员的参数。距离按面板参考质量的 Rs 计，自旋沿 Y 轴。各成员共同影响同一条光线，适合观察复合透镜。过近或重叠配置可能超出近似模型的适用范围。

两种多洞模式均使用静态观者，支持轨道和自由视角、方向网格背景、频移、半分辨率预计算及边缘重追踪、全尺寸追踪和后处理。时间变化时只用当前帧，防止 TAA 拖影。单洞的盘、喷流、表面、空间网格、最大延拓及四维观者只在单洞模式生效。首次切换才编译对应管线，只有动态双洞需要下载约 67 KiB 的轨道数据。默认单洞仍用原有的 4 个 uniform 缓冲区和预编译管线组合。

### 多洞模型范围

参考 NPGS `df895a0` 的 `WorldScene_binary.glsl`、`BlackHole/BinaryMotion.h` 和 `BlackHole/HamiltonStepStream.glsl`。在同一惯性坐标图内叠加各洞的逆度规项，按推迟时间求运动状态，采用瞬时共动系的力近似、RK4 与零测地约束修正。静态多洞是此模型的 Web 扩展。联合场是近似模型，不能代替数值相对论求解。

浏览器读取预计算的等质量轨道，在间隔 1 M 的样点间按位置和速度做 Hermite 插值。早于 −4096 M 的查询使用首个样点。Web 版采用每步冻结的径向淡出及包围整个系统的出口球，未移植原生世界目录、多域调度和任意初值的在线轨道求解。重建示例数据可在仓库根目录运行 `python3 scripts/export-binary.py /Users/ivy/NPGS`，需要 C++20 编译器和对应 NPGS 工作树。日常构建直接使用随附的轨道文件。

## 操作

- 手机触屏：单指拖动对应左键；双指同向拖动对应右键；双指捏合对应滚轮。轨道模式下张开拉近、合拢拉远，可以同时捏合与转动视角。自由模式沿用鼠标规则：单指转向，捏合调整移动速度，双指平移不转向。

- 点击画布聚焦，**T 键切换「轨道绕转 + 独立摆头」与「自由视角」**；面板显示当前模式。编辑参数时不会误触切换，长按 T 不重复切换。
- 轨道模式（默认）：左键 / WASD 绕黑洞公转，右键只调整摄像机视角，中键平滑回正；绕转保留右键偏移。
- 自由模式：左键原地转向，WASD 前后左右，RF 沿相机上方向升降，QE 滚转；右键摆头和中键回正仅在轨道模式生效。
- 两种模式的绕转、摆头、自由转向与滚转均惯性滑停：松手后继续衰减剩余转角。采用实际生效的旋转系数 `1`、滚转系数 `1/3`。
- T 有 0.5 秒冷却，保留待消费输入；自由切回轨道时，中心和轴按原状态机平滑归位。轨道模式滚轮平滑拉近 / 拉远黑洞；自由模式滚轮调整移动速度，均沿用每档 `1.2` 的倍率。**FOV 只通过面板调整**，滚轮不再缩放整个视野。
- 「物理观者」支持静态、自由落体、速度、反向速度与四维轨迹。落体只改变当地标架；速度默认来自相机移动，也可手动指定 XYZ / c。四维模式从当前位置和速度出发自动推进；时间倍率 0 暂停、负数反向，重置相机重新出发。
- **四维控制**：G 进入 / 退出，左键转头、QE 滚转，WASD / RF 施加固有加速度，斜向归一化；滚轮 / 捏合调推力（默认 1.5，每档 ×1.2），T 暂停使用。面板可调观者荷质参数，以及沿视线 / 速度方向施加正负快度 boost；暂停时也可 boost。退出回到原普通相机位置并保持自由模式。
- 默认物理参数为质量 1490 万 M☉、自旋 0.998、电荷 0、水平 FOV 80°。鼠标灵敏度 0.2°/单位；自由速度初始 2.5 光年/秒，可用滚轮调整。
- 参数框调整质量 M / M☉、无量纲 a* / Q*、quality 与输出尺寸模式。
- 默认开启「跟随窗口尺寸」，输出及相机宽高比随窗口变化；关闭后可用「固定宽度 / 高度」指定像素数。预计算每轴取输出的一半并向下取整（至少 1 px）。关闭「半分辨率预计算」可对照全分辨率逐像素追踪。原诊断也遵循同一预计算 / 合成流程；UV、相机网格、参数颜色等 Web 辅助视图直接全尺寸绘制。
- 默认开启「诊断渲染加速」：最大延拓关闭且使用预计算时，加速诊断 3；盘、喷流、致密星也关闭时，加速诊断 6 的预计算。其余情况保留参考路径；可关闭开关进行对照。见 [诊断加速验证](docs/diagnostic-mode-performance.md)。
- 默认开启「喷流单开加速」：仅喷流开启且盘、致密星、诊断、最大延拓关闭时，按需编译并移除关闭模块的着色分支；编译完成前保留参考管线，可关闭进行对照。其他组合沿用参考路径。见 [组合性能验证](docs/radiation-specialization.md)。
- 「KN 引力透镜」显示追踪后的星空；「背景」可切换方向网格；「原背景」显示无引力对照；「原诊断模式」可选终止原因、初始动量、步数、频移和半屏放大率；诊断 5 显示启用表面的棋盘格。
- quality 可直接输入 10 或更高，FOV 支持 0° 与 180° 之间的值；自旋 / 电荷支持超极限。频移上限范围 1–10000，观者 q/m 为 −2–2；数值及 Web 边界见 [诊断与参数范围](docs/diagnostics-alignment.md)。
- 「空间网格」：默认关闭；模式 1 使用局部频移计算黑体颜色，模式 2 使用青 / 绿 / 红固定颜色。网格位于真实空间曲面，沿光线累计遮挡，与「背景 → 方向网格」独立。时间倍率控制网格旋转；四维模式使用轨迹 KS 坐标时。
- 「吸积盘与喷流」：默认保留原无盘 / 无喷流启动画面；点击「盘 + 喷流示例」可观察，两个开关可独立使用。可调盘内外半径、厚度 / 漏斗、吸积率、物质 μ、亮度 / 不透明度、颜色、频移及光子环参数；喷流沿用原外围壳与 0.8c 运动，随时间倍率演化。绕转相机比较倾角，关闭半分辨率预计算可对照全尺寸追踪。详见 [迁移与验证记录](docs/emission-alignment.md)。
- 「致密星表面」：勾选启用后将半径设为 2 Rs 可观察；0 无表面，有视界时须大于外视界。可调亮度和温度 / 频移指数，原诊断 5 显示棋盘格。表面与盘 / 喷流沿光线共同合成并遮挡后方；负半径表面可在最大延拓的裸奇点配置中绘制。详见 [表面迁移记录](docs/dense-star-alignment.md)。
- 「最大延拓与多宇宙」：勾选后启用原 Whitehole 路径；可选片号 ±1 与宇宙编号 0–2，普通相机 / 四维轨迹穿盘和向内跨内视界后自动更新。质量可输入负值，Rs 仍取绝对质量；关闭开关恢复原正 r 模式。详见 [迁移记录](docs/maximal-extension-alignment.md)。 首次进入只下载 universe0 的 6 张图片；首次开启最大延拓时再下载其余 30 张，加载期间保留当前画面，完成后缓存供后续切换使用。加载失败会关闭最大延拓，可重新开启重试。
- 「黑洞预设」：Schwarzschild (0,0)、Kerr (0.95,0)、KN (0.8,0.4)，设置 a* / Q*，清零磁荷并退出虚电荷模式，保留相机。
- 「颜色频移」默认开启：GLSL 光谱映射、Shift⁴、背景亮度倍率，频移来自光线初始守恒能量；默认上限 1.5、亮度倍率 2。关闭可对照原色；「原背景」使用 shift=1。
- 「后处理」可独立开关 TAA / Bloom，调整曝光 EV、Gamma、泛光强度。沿用 NPGS 无抖动、时间相关的历史权重，运动超过原阈值时只使用当前帧。可调时间倍率，面板显示当前帧权重；关闭后处理查看原色。
- FPS 沿用 NPGS 标题的每秒整数帧计数，显示在标签页标题并同步到面板。等待上一帧 GPU 完成后继续渲染，不受 RAF 刷新节拍限制，数字可以超过屏幕刷新率；隐藏页面暂停，恢复时重新计数。见 [FPS 对齐记录](docs/fps-alignment.md)。
- 「重置相机」恢复原默认轨道角度（Theta=0°、Phi=45°），从 1 光年平滑靠近 0.0003 光年（默认质量下约 64.5 Rs）；「校验 GPU 参数」再次验证 CPU/WGSL uniform 快照。
- 保留 Phase 0 的 UV、Phase 1 的相机网格和参数颜色视图用于回归检查。

关闭最大延拓时，进入视界、预算耗尽或回转过多均按原 Absorbed/Lost 状态停止背景采样，保留已累计的盘、喷流、表面和网格辐射；关闭辐射与网格时显示黑色，星空自身也有暗像素。紫色表示数值异常。现已支持五种观者、视界内及裸奇点的正 r 场景；静态能层 / 非类时速度按原版输出黑色，奇异数值仍为紫色。最大延拓开启后使用原 signed 路径；奇点邻域的精度限制见 [扩展记录](docs/maximal-extension-alignment.md)。

坐标按 Rs 归一化，几何 `M=0.5`；相机保持原光年世界位置，改变质量会同步换算 Rs 坐标，因而影响视角下的透镜尺度。quality 沿用原步长和预算公式，保留原严格 `Count > budget` 条件，已移除额外的 1024 步上限。默认输出跟随画布窗口尺寸（CSS 像素），不额外乘 Retina DPR，对齐 macOS 禁用 Retina framebuffer 缩放的行为。1280×960 是初始窗口尺寸，并非固定比例；Web 保留此值作为固定尺寸模式的初值。已移除 640 / 2048 px 输出限制；超过设备纹理限制时等比例缩小。已完成 Chrome 短时帧率观察；受控长时基准与自适应优化仍待专项。

## 主要入口

```text
src/shaders/geometry.wgsl       KN 几何、初始动量、Hamilton 与 RK4
src/shaders/coordinates.wgsl    KS chart 变换、原水平 FOV 光线生成
src/shaders/geodesic.wgsl       正 r 盘 / 喷流 / 表面、多种观者主追踪循环
src/shaders/emission.wgsl       原吸积盘、喷流、噪声、温度与频移累计
src/shaders/dense-star.wgsl     原致密星表面、Hermite 相交、辐射与诊断
src/shaders/grid.wgsl           原空间网格相交、颜色及遮挡累计
src/shaders/diagnostics.wgsl    原初始动量、步数、频移及放大率诊断
src/shaders/single-screen.wgsl  单洞光线入口与诊断
src/shaders/multiple.wgsl       双洞运动、联合场、光线传播
src/renderer/optional-scenes.ts 按需编译与轨道资源
src/physics/multiple.ts         静态成员与系统参数
src/shaders/prepass.wgsl       双输出预计算、手动插值、原边缘重追踪判据
src/renderer/scene-passes.ts   半分辨率 / 全分辨率 pass 与纹理生命周期
src/renderer/render-size.ts    窗口 / 固定输出与预计算尺寸
src/shaders/fullscreen.wgsl     输出、cubemap 采样和诊断
src/renderer/renderer.ts        WebGPU 生命周期、尺寸和逐帧调度
src/renderer/post-processing.ts HDR、TAA、Bloom 与显示 pass
src/renderer/temporal.ts        NPGS 时间权重、运动判据与生命周期
src/renderer/background.ts     原星空 / 网格 cubemap 与 mip
src/renderer/cubemap-loader.ts 六面并行解码、校验、取消与清理
src/renderer/buffers.ts         uniform / bind group / GPU 回读
src/physics/observer-trajectory.ts 原 C++ 四维轨迹积分与标架输运
src/physics/parameters.ts       默认值与参数范围
src/camera/                     键鼠相机
reference/                     原始依据
```

[Uniform 布局](docs/uniform-layout.md)

本轮不部署。盘 / 喷流与致密星已完成实现与原生 GPU 验证，2026-10-23 已通过本机 Chrome 的致密星交互、延拓资源 / 片号、尺寸变化与故障重试验收；真实后台暂停和跨视界精度仍待专项，见 [Chrome 验收报告](docs/browser-acceptance-2026-10-23.md)；背景颜色频移及亮度倍率已迁移，HDR 接收真实频移；详见 [颜色频移记录](docs/spectrum-port.md)。已接入运动观者的 Doppler / 光行差，吸积盘与喷流的局域发射频移已随原模型接入。TAA 采用时间相关混合和原运动阈值，不含运动重投影。

最大延拓关闭时使用独立编译变体，避免每条光线动态选择两套追踪循环。1512×945 离屏测量与验证范围见 [性能排查记录](docs/extension-performance.md)。
