**Ruri.ShaderDecompiler** 是一个通用的 Shader 反编译库，用于将编译后的 Shader 二进制还原为**高可读性的 HLSL 代码**。

项目核心目标是解决 Shader 反编译中 **变量名丢失** 的问题，通过**跨引擎通用方案**，重建 **符号信息（Symbols）** 与 **字节码逻辑（Bytecode）** 之间的关联。

> ✅️ **项目状态**：基本中间层和符号注入已完成 只需在引擎端构建metadata传入即可带符号反编译

---

## 🚀 使用方法（Usage）

*   **对于 Unity：**
    操作体验与 AssetRipper 一致，只需在工具中开启 `ShaderDecompiler` 特性即可完成导出和反编译。

*   **对于 Unreal Engine：**
    操作体验与 FModel 一致，需在工具中开启 `UE_ShaderDecompiler` 。
    1. 首先需要 Dump 游戏的 Mapings 类型树，并在 FModel 设置中加载。
    2. 找到并选择 `[GameName]/Contents` 文件夹下的 `ShaderArchive-*`名字的Shader二进制。
    3. 右键点击并选择 Export Raw Data (.ushaderbytecode)。
    4. 工具会自动抓取所有材质球和 Shader 符号的 JSON 数据，随后自动执行反编译。 (如果没有加载Mapings将会丢失所有材质球提供的符号)

---

## ShaderLab 关键字作用域

宿主可按 `ParsedForm.KeywordNames` 的索引顺序传入 `KeywordFlags` 原始字节。按 Unity 2022.3.22f1 的格式，只有静态 local（`0x01`）使用 `multi_compile_local`。带 Dynamic 位（`0x02`）、未知高位或属于引擎控制的关键字沿用全局声明。名称表缺失、标志表缺失或长度不符、名称无效或重复、变体索引越界或行内重复时，整个 Shader 沿用原有作用域。

所有布局和平台分支使用同一作用域判定。D3D11 的互斥组按作用域分开，阶段后缀放在 `_local` 之后。为保留跨包 `UsePass` 和材质运行时切换需要的变体，写出器不自动生成 `shader_feature`。可设置 `ShaderLabPassDirectives.ReportKeywordScope` 查看每个声明的名称、原始标志和判定原因。无法可靠映射标志时回调中的字节为 `null`。

## D3D11 变体编译成本

使用 `ShaderLabKeywordLayout.CacheStageGroups` 时，VS → FS 和 VS → GS → FS 可按阶段缩小共享关键字的作用范围。只有通过路由、覆盖与程序等价检查的组才参与分配。默认以各阶段 HLSL 正文平均长度与 Vertex 的比值估算相对成本，Fragment 限于 4 到 8，Geometry 限于 1 到 8。调用方可以在 `ShaderLabPassOptions` 回调中按 Pass 提供实测数据。

```csharp
var directives = new ShaderLabPassDirectives(annotations, ShaderLabKeywordLayout.CacheStageGroups)
{
    VariantCostProfile = new ShaderLabVariantCostProfile(
        VertexUnitCost: 1, FragmentUnitCost: 7, VertexRetention: 0.25, FragmentRetention: 1)
        { GeometryUnitCost = 5, GeometryRetention = 1 },
    ReportStageStatistics = stats => Console.WriteLine(
        $"{stats.Stage}  {stats.ProjectedVariants} rows  {stats.EstimatedCompileCost} cost")
};
```

各阶段使用相同的单条编译耗时单位。保留比例取过滤后变体数除以对应的过滤前行数，默认均为 1。缓存命中也算保留。配置无效或三阶段缺少 Geometry 成本时整个 Pass 回退到默认估算。双阶段忽略 Geometry 配置。优化器按可达的状态数乘积做动态规划，最小化各阶段的「投影行数 × 保留比例 × 单条成本」之和。同成本时优先减少 Fragment 行数，再减少 Geometry 行数。

双阶段预算沿用旧版权重 4 的分配结果，三阶段以 VS、GS、FS 固定权重 1、4、4 的最优分配为基准。相对基准，每个 Pass 的 Vertex 投影行数最多翻倍，且最多增加 128 行。`OriginalVariants` 和 `ProjectedVariants` 始终按 Unity 过滤前的 catalog 行数统计。`OriginalPragmaVariants` 和 `ProjectedPragmaVariants` 记录 D3D11 声明的理论组合数。`EstimatedCompileCost` 使用配置的单位，缺少有效配置时以一次 Vertex 编译为单位。

三阶段只处理全阶段共享组和单阶段局部组。必须证明三个阶段的默认分支和共享投影一致，每个非默认投影覆盖全部局部组合，并在最终源码上验证两条接口。仅支持链接器识别的三角形单流输出。含返回即结束的 GS、接口冲突、仅两阶段共享的关键字或未证明的路由时保留原声明。Stereo 等受保护的共享组不缩小范围。需要两个阶段的组保留一条全阶段声明，三阶段均等价的组仍绑定到一个阶段。分支、目录及独立源文件保持不变。

例如，毛发 `FORWARD_FUR` 的两个等价开关可在三阶段等成本时将 96 / 12 / 12 行投影为 24 / 6 / 6。若 VS、GS、FS 成本为 1、8、8，同成本下优先减少 Fragment 行数，结果为 48 / 6 / 3。两者均为目录投影，实际编译量还取决于 Unity 的过滤和缓存。

## 批量反编译与回归

`DecompileEach` 和批量 `Decompile` 在同一次调用内回看最近 32 条输入。二进制、格式、Shader Model、细分顶点标志、顶点输入和有序符号数据须一致。符号表中仅忽略诊断标签 `DebugName`。每条请求都有独立结果，保留自己的符号表和 Unity 元数据。请在对应回调前保持输入不变。

单条二进制与选项快照合计最多 256 KiB，源码最多 512 KiB（UTF-16）。超限、带 binder、保留中间产物或指定调试转储目录的请求独立执行。失败会逐条反编译以保留诊断。

在本目录运行 `python -B -m unittest discover -s Tests -v` 可执行合成回归，需要 Python 3 和 .NET 10 SDK 或更新版本。多入口测试会检查三份快照的接口和槽位。若 `PATH` 中有 `spirv-val`、`fxc` 或 `dxc`，测试还会分别调用可用的工具验证完整模块或按输出阶段重编译 HLSL。

已有五份本地采集时，可运行以下对照测试。

```powershell
dotnet run -c Release --project Tests -- --compare ../../output/unity-implementation
```

A 关闭复用，B 开启复用。每个目录独立成批，按原始顺序逐索引核对结果。预热后原始集跑 `ABBAABBA`，全唯一集跑 `ABBA`。耗时与托管分配均覆盖批处理和回调，排除读取文件、反序列化与结果校验。

### 标量布局归一化基准

保持测试代码一致，分别用原版和优化版的 `ScalarBlockVectorizer.cs` 运行以下命令。第二次将快照名改为 `after.bin`，再用 `fc.exe /b before.bin after.bin` 逐字节核对两份快照。

```powershell
dotnet run -c Release --project Tests -- --scalar-bench ../../output/unity-implementation before.bin
```

五组采集共 771 条，关闭批量复用，保留中间产物。预热一轮后测三轮，分别报告完整反编译、单独归一化和无 `ArrayStride 4` 子集的耗时与托管分配，以及进程峰值工作集。快照按输入顺序写入阶段、源码、结构化日志、归一化结果和后续 SPIR-V，写盘不计入耗时。

## ✅ 待办事项（Roadmap）

* [ ] 将 SPIRV-Cross 反编译的狗屎hlsl代码重新编译到DXBC 让编译器优化指令数量 然后重新反编译回更可读的hlsl
* [ ] 由于UE符号剔除很严重 并且运行时不需要符号的直接就是二进制丢失了一切结构信息 比如引擎内置的Global的cb 据AI所说没有提供编译后可逆的符号 我能想到的解决方法是提供一个分版本的引擎shader结构定义 ~~但这个要分版本手动填写 我没那么多精力 还是靠后人的智慧看看有没有我分析漏的直接dump符号吧~~ 最近Token翻倍让AI实现了一个dumper 彻底解决了所有符号的问题 (~~后人竟是我自己~~)

---

## 🎯 核心原理（Core Philosophy）

### 1. Shader 二进制并未“销毁”语义信息

GPU 侧的 Shader Binary（DXBC DXIL/ SPIR-V）通常会移除符号信息，仅保留寄存器与槽位绑定。这是**性能优化行为**，而非数据不可逆丢失。

## 原理上来说 DXBC也支持符号注入 但是没有一个稳定偏官方性质的反编译器所以放弃

### 2. 引擎运行时必然保留符号映射

无论 Unity 还是 Unreal Engine，为了支持 CPU 侧参数设置（如按变量名设置材质参数），引擎运行时必须保留：

```
变量名 <-> 绑定槽位
```

的映射关系。

---

### 3. Ruri.ShaderDecompiler 的工作本质

本库不依赖猜测或模式匹配，其核心行为是：

* 解析引擎侧元数据（Unity Bindings / UE SRT）
* 将符号信息重新注入 Shader 的中间表示（SPIR-V）
* 重建可读、可维护的高级 Shader 代码

本质上是一次**符号与逻辑的重组过程**。

---

## ✨ 当前特性（Features）

### 1. 统一中间层（SPIR-V）

无论输入为 **DXBC / SPIR-V / DXIL**，都会统一转换为 **SPIR-V** 进行处理，从而保证反编译逻辑的统一性与可扩展性。 

Unity 是由AssetRipper解析并填充metadata符号到此工具即可完美还原符号反编译 已在私有仓库完成

UE 是由CUE4Parse解析并填充metadata符号到此工具即可完美还原符号反编译 ~~UE剔除过于严重并且屎山代码过于恶心已被气炸优先级已降低~~ 已完成
