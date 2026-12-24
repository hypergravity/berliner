# berliner 研发完成度与路线图

更新日期：2026-12-24

## 1. 评分口径

- 百分比表示**面向用户可用的工程完成度**，综合考虑 API、实现、测试、文档和端到端集成，不等同于物理精度。
- 当前仓库规模：非 legacy 源码约 6,779 行，legacy 归档约 7,433 行，107 个测试通过，文档 41 页（中英文双语，44 个 `.po` 文件）。
- 原 `berliner-v1` 目录已清理；其运行代码归档在新仓库 `src/berliner/legacy`。
- 状态标记：
  - `可用`：已经有清晰入口、测试和基本文档
  - `建设中`：核心已有，但边界情况、数据完整性或测试不足
  - `占位`：仅有目录/文档/路线图预留，尚未形成可用功能

## 2. 总体完成度

**综合完成度：约 56%**

- 基础数值层、模型数据层和在线取数层完成度较高：插值、IMF、EEP 规范、legacy 兼容、文档基础和 download 模块都在 `70%–90%`
- 面向用户的端到端场景仍偏弱：`observables` 只有占位，单星正向建模和星族仿真无法直接输出真实测光结果
- 主要瓶颈已经不是“缺少单个等龄线/轨道下载能力”，而是**测光层（BC）、端到端 API、数据完整性、诊断/CI**
- 当前最值得优先投入的两条线：**observables/BC → 单星正向建模**，以及可独立推进的 **CI/CD 与发布闭环**

## 3. 按研发方向的模块完成度

### 3.1 核心数值与模型层

| 模块 | 完成度 | 状态 | 已完成 | 主要缺口 | 优先级 |
| --- | ---: | --- | --- | --- | --- |
| `berliner.interpolation` | 92% | 可用 | 线性/最近邻/PCHIP/Cubic Hermite/Cubic Spline/Akima；Numba float64/float32；统一 shape；多 observables；`nan_policy`；flat 输入；测试与 benchmark | 缺少自动化 benchmark 回归；HPC/并行/内存布局优化未展开；API 细节仍可能调整 | 中 |
| `berliner.coordinates`（EEP） | 78% | 可用 | 版本化 `EEPSpec`（MIST 1.2/2.5、PARSEC 1.2s/2.0）；primary/HB event；metric；resample；MIST header anchors 校验 | `RGBTip -> ZACHeB` 仍为线性桥接；HB 年龄是拼接约定；post-AGB/WD EEP 未覆盖；单星 `age -> EEP` 公共入口未提供；真实数据回归测试少 | 高 |
| `berliner.isochrones` | 68% | 可用 | `Track`/`TrackSet`；MIST/PARSEC loader；Dotter (2016) 风格 `eep_contour`；修复 IAMS–TAMS 直线问题；四模型对比图 | 缺少多金属丰度/多龄等龄线网格插值；缺少 IMF 加权等龄线接口；缺少性能基准与大规模测试；旧 `method="track"` 仍保留 | 高 |

### 3.2 单星正向建模方向

目标：`(age, mass, metallicity) -> observation`。BC/测光层是该方向的核心入口。

| 模块 | 完成度 | 状态 | 已完成 | 主要缺口 | 优先级 |
| --- | ---: | --- | --- | --- | --- |
| `berliner.observables`（测光总层） | 5% | 占位 | 文档预留 `(age, mass, metallicity) -> observation` 与测光接口约定 | 波段集、消光、距离模数、绝对/视星等、测光系统元数据、`forward_star` facade 未实现 | 极高 |
| `berliner.observables.bc`（预留） | 0% | 占位 | 在路线图和模块规划中预留 BC 子模块位置 | BC 网格加载与插值、`Teff/logg` 到热改正映射、波段/测光系统对应关系、单位与出处元数据 | 极高 |
| 单星正向建模场景 | 22% | 建设中（偏早期） | 场景文档；EEP/插值/track 数据层和在线取数入口已就绪 | `age -> EEP` 反演、`forward_star` 公共 API、批量广播、测光/光谱输出缺失 | 极高 |

### 3.3 星族仿真方向

目标：给定 IMF、星族参数和样本数，生成可分析的单星族或复合星族。

| 模块 | 完成度 | 状态 | 已完成 | 主要缺口 | 优先级 |
| --- | ---: | --- | --- | --- | --- |
| `berliner.physics`（IMF） | 82% | 可用 | Salpeter、Kroupa、Chabrier、broken power law、lognormal；pdf/cdf/integrate/sample；测试完整 | 质量-光度关系、双星/致密天体、金属丰度依赖 IMF、特殊恒星类型未覆盖 | 低 |
| 星族仿真场景 | 25% | 建设中（偏早期） | IMF 采样、等龄线合成、场景文档 | resolved population 生成器、SFH/化学演化、选择函数/完备度、双星、积分光谱缺失；真实测光输出依赖 observables/BC | 极高 |

### 3.4 数据修复、获取、适配与兼容方向

目标：独立完成 track/isochrone 修复、在线取数、离线数据预处理和旧代码兼容；与核心计算/正向建模解耦。

| 模块 | 完成度 | 状态 | 已完成 | 主要缺口 | 优先级 |
| --- | ---: | --- | --- | --- | --- |
| `berliner.repair`（预留） | 0% | 占位 | 已预留独立模块位置与边界约定 | 通用 track/isochrone 修复规则、MIST/PARSEC 专用修复、结构化 repair report 与 provenance 元数据 | 极高 |
| `berliner.adapters.mist` | 75% | 可用 | MIST `.track.eep` 读取；tar/目录/单文件加载；header anchors 解析与校验 | 与真实全网格联合测试有限；缺少批量处理与 provenance/缓存层 | 中 |
| `berliner.adapters.parsec` | 72% | 可用 | v2.0 rotation 网格处理；非旋转 ZAHB HB 按 `M_TRGB` 插值拼接；高质轨道直接 resample；VLMS 分离；v1.2s 支持；compact FITS | 只处理了 Z=0.014；`ROT=0.80` 2.05 Msun 的 `M_TRGB` 有 clamp 告警；VLMS 无简化 EEP；真实数据验证与自动化测试不足 | 高 |
| `berliner.download` | 86% | 可用 | PARSEC CMD 单等龄线、MIST 单等龄线/单 track 下载；统一返回 `astropy.table.Table`；表单/ZIP 解析；header 元数据；单元测试与实测 | 只支持单对象下载；无批量下载/缓存/重试队列；CMD TLS 证书需显式关闭校验；真实在线测试未纳入 CI | 中 |
| `berliner.legacy` | 88% | 可用（归档） | 旧代码归档；import 改写；移除 `regli`；依赖 `berliner.interpolation`；CMD 等龄线下载入口保留；兼容测试 | 不保证旧模块全量可用；不迁移 `regli` 旧功能；有少量旧测试/示例依赖旧导入方式 | 低 |

### 3.5 推断与诊断方向

| 模块 | 完成度 | 状态 | 已完成 | 主要缺口 | 优先级 |
| --- | ---: | --- | --- | --- | --- |
| `berliner.sampling` | 72% | 可用 | 统一 `Sampler`/`SampleResult`；InverseCDF、Rejection、Importance、MH、emcee、dynesty；Gaussian/Uniform proposal；Gaussian + eggbox benchmark | 缺 MCMC 收敛诊断（Rhat/自相关/分链）；缺 likelihood/prior 抽象；适配器能力和多峰通用性有限；测试覆盖仍可加强 | 中 |
| `berliner.diagnostics` | 5% | 占位 | 仅目录占位 | EEP audit、track 质量检查、残差/覆盖率诊断、benchmark 回归报告均未实现 | 高 |

### 3.6 文档与工程方向

| 模块 | 完成度 | 状态 | 已完成 | 主要缺口 | 优先级 |
| --- | ---: | --- | --- | --- | --- |
| 文档与 i18n | 88% | 可用 | Sphinx/MyST/furo；39 页；场景独立分组；中英文 `.po` 翻译；英文/中文 0 warning 构建；RTD `latest` 构建成功 | RTD `stable` 仍指向旧 tag；中文翻译项目尚未关联为 translation；observables/diagnostics 文档仍是规划内容 | 高 |
| 工程化 / CI/CD | 55% | 建设中 | `src` 布局；依赖 `==` 锁定；pytest 107 passed；Ruff 环境；`.readthedocs.yaml`；rules/skills | 无 GitHub Actions；无 coverage/类型检查 CI；无 PyPI/release 自动化；无 benchmark 回归；无 pre-commit | 高 |

### 完成度较高的部分

- **插值层（92%）**：接口、算法、测试和 benchmark 最完整，是当前最扎实的基础层
- **legacy 兼容（88%）**：归档完整、依赖已清理、不干扰新 API
- **文档与 i18n（88%）**：中英文文档流程和 RTD 基本打通
- **download 模块（86%）**：PARSEC/MIST 单对象在线取数流程已打通，接口统一为 `Table`
- **IMF（82%）**：常用 IMF 齐全，接口简洁，测试充分
- **EEP 规范（78%）**：版本化和 MIST/PARSEC 适配框架已经成立

## 4. 当前最薄弱的环节

1. **测光层和 BC 完全缺失（`observables` 5%、`observables.bc` 0%）**
   - 这是单星正向建模和星族仿真的硬瓶颈；没有 BC/滤光片层就无法输出真实星等和颜色。
2. **端到端公共 API 未成型**
   - 目前是模块化零件齐全，但缺少 `forward_star(...)`、`simulate_population(...)` 这样的用户入口。
3. **PARSEC 数据与 EEP 约定仍是临时方案**
   - `RGBTip -> ZACHeB` 线性桥接、HB 年龄拼接、VLMS、`M_TRGB` clamp、仅 Z=0.014 都需要在文档中定性并最好由用户确认科学口径。
4. **测试与验证不平衡**
   - 107 个测试主要覆盖插值、IMF、采样和 download mock，adapters/PARSEC 真实数据和端到端等龄线覆盖较薄；没有 coverage 门槛。
5. **CI/CD 与发布体系未闭环**
   - 没有 GitHub Actions 自动测试、文档构建检查、benchmark 回归、PyPI 发布；RTD `stable` 仍构建失败（旧 tag）。
6. **isochrone 高级能力不足**
   - 等龄线网格插值、多金属丰度、IMF 加权、SFH、性能评估都尚未规划到代码层。
7. **代码规范尚未完全落地**
   - 已建立类型注解/NumPy docstring/PEP8 规范，但已有少量函数尚未补注解，Ruff/类型检查还没有纳入自动门禁。
8. **模型覆盖面与原生维度不足**
   - 目前只正式支持 MIST 和 PARSEC，且 MIST v2.5 的 `[alpha/Fe]`/`v/vcrit` 与 PARSEC v2.0 的 rotation 尚未作为原生轴暴露；LACHESIS 其余模型和其他主流模型未接入，详细评估见第 7 节。

## 5. 未来蓝图

### Phase 0：工程地基与仓库收口（P0）

目标：让仓库进入可稳定协作、持续集成和可发布的状态。

- 添加 GitHub Actions：pytest、Ruff、文档英文+中文构建（0 warning）
- 增加 coverage 报告和基本阈值（优先覆盖 adapters / isochrones / sampling / download）
- 添加 GitHub Actions 发布流程：tag -> build sdist/wheel -> PyPI
- 在 `main` 打新 tag，修复 RTD `stable`；在 RTD 关联 `berliner-zh-cn` 为中文翻译项目
- 补充 `ROADMAP`/已知限制到文档，并同步中文 `.po`
- 验收：push/PR 自动跑通测试与双语文档；`stable` 和 `latest` 都成功；新 tag 可发布

### Phase 1：测光层、BC 与单星正向建模（P0，最关键）

目标：打通 `(age, mass, metallicity) -> observation`。

- 实现 `observables` 和预留的 `observables.bc`：
  - BC 网格加载与插值（复用 `RegularGridInterpolator`）
  - `Teff/logg` 与波段/测光系统的映射
  - 波段集和测光系统元数据
  - 绝对星等/视星等、消光、距离模数
- 实现 `age -> EEP` 公共换算，以及 `forward_star` facade
- 增加批量广播和性能测试，保持与 EEP/track 层一致
- 增加文档页面、示例和中文翻译
- 验收：给定 MIST/PARSEC 网格和 BC 数据，单个恒星可返回有限、可复现的 EEP、表面性质和星等；包含批量计算测试

### Phase 2：星族仿真（P1）

目标：让用户可从 IMF 和星族参数生成可分析的星族。

- resolved population 生成器：IMF 采样 + `forward_star` 批量映射
- isochrone 路线：IMF 权重沿等龄线积分
- 支持 SFH、多金属丰度混合、选择函数/完备度、消光
- 输出 CMD、光度函数、星表结构
- 验收：固定随机种子下样本可复现；与解析/简单模型校验；小规模 population 与 isochrone 权重一致

### Phase 3：PARSEC/MIST 数据完整性（P1）

目标：把数据处理从“单金属丰度可用”提升为“可重复生产”。

- 实现 `berliner.repair`：通用 track/isochrone 修复、MIST/PARSEC 专用规则、结构化 repair report 与 provenance
- 明确并文档化：`RGBTip -> ZACHeB` 桥接、HB 年龄口径、`M_TRGB` clamp、VLMS EEP 策略；逐步将模型特定修复从 adapter 迁入 `repair`
- 决定是否处理全部金属丰度；为数据管线增加进度、checkpoint、provenance 和错误统计
- 增加真实数据回归测试（轻量 fixture 或抽样验证）
- 明确 post-AGB/WD EEP 1409–1721 的支持范围
- 验收：处理脚本可重复运行；输出通过完整性检查；文档与约定一致

### Phase 4：诊断与推断闭环（P2）

目标：让模型结果可审计、可拟合。

- 实现 `diagnostics`：EEP 覆盖/单调性检查、track 异常报告、isochrone 对比指标、benchmark 回归
- 为 sampling 增加收敛诊断（Rhat、ESS、autocorr、分链）
- 建立 likelihood/prior 接口，提供单星/星族拟合示例
- 验收：诊断模块输出结构化报告；采样器输出可比较的诊断表；至少一个端到端拟合示例

### Phase 5：性能与规模化（P2）

目标：在大规模星族和数据网格下保持可预测的性能。

- 批量插值内存与缓存优化；必要时提供 Numba 并行/分块路径
- PARSEC/MIST 数据处理并行化与 FITS 写出优化
- 固化 benchmark 基线，检测性能回归
- 验收：4D/5D/10 observables benchmark 有稳定基线和 CI 报告；大规模 population 生成吞吐量达标

## 6. 建议的近期行动顺序

1. 先做 **Phase 0 中最便宜的闭环**：GitHub Actions CI + RTD `stable`/翻译关联修复
2. 随后集中做 **Phase 1 的 observables + BC 预留实现 + `age -> EEP` + `forward_star`**
3. 用真实 BC 数据跑通一个小示例，再进入 **Phase 2 population** 和 **Phase 3 数据完整性**
4. 最后补齐 **Phase 4 诊断/拟合** 与 **Phase 5 性能基线**

## 7. 生态定位与模型支持规划

完整调研见 `docs/development/ecosystem.md`，原生维度网格设计见 `docs/development/native-dimensions.md`（均含英文源文档与中文翻译）。

### 7.1 与现有工具的关系

现有工具分三类：

- 网格读取与插值：`StellarTracks.jl`、`isochrones`、`MADYS`、`jjmodel`、`ysoisochrone`
- 参数推断：`isochrones`、`brutus`、`LACHESIS`、`BASTA`、`MADYS`
- 星族合成：`SPISEA`、`ProGeny`、`jjmodel`

重叠面：track/等龄线读取与插值、等龄线合成、IMF，以及未来若做拟合则与 `isochrones`、`brutus`、`LACHESIS`、`MADYS` 重叠。

需要特别注意：`LACHESIS` 背后的 `lachesis-grids` 已在统一 `([Fe/H], log age, EEP)` HDF5 布局下提供 8 个模型（MIST v2.5、PARSEC v1.25、DSEP、BaSTI、YaPSI、Geneva、STAREVOL、BHAC15），并包含为 PARSEC、DSEP、BaSTI、YaPSI 重建类 EEP 坐标的脚本。因此“多模型统一等龄线立方体”本身不构成差异化。

还需要注意：LACHESIS 用 `RegularGridInterpolator` 在 `(feh, age, eep)` 上连续插值 `log_age`，所以“任意年龄”不是独有优势。它的 MIST cube 是 `mist_v2.5_vvcrit0.4.h5`，数组只有 `(n_feh, n_age, n_eep, n_cols)` 四个轴，`afe`/`vvcrit` 只是 header 属性而不是插值轴；PARSEC 是 v1.25（没有 v2.0 rotation），Geneva 非旋转，只有 STAREVOL 有 rotation 轴且被排除在 BMA 之外。

berliner 的差异化路线：

1. **保持原生模型维度**：不把模型压平成 `([Fe/H], log age, EEP)`；MIST v2.5 保留 `[Fe/H]` × `[alpha/Fe]` × `v/vcrit`（168 个 track 包已下载），PARSEC v2.0 保留 `Z` × rotation（7 个 rotation FITS 已生成），其他模型保留 helium/alpha 轴；
2. **track 级合成与正向建模**：`(age, mass, metallicity, alpha, rotation) -> observation` 与星族仿真，而不是只对预计算等龄线 cube 插值；
3. **可审计修复与溯源**：版本化 `EEPSpec`、`berliner.repair` 报告、SHA256、manifest；
4. **版本化模型契约**：MIST v1.2/v2.5、PARSEC v1.2s/v2.0 各有 anchors/metric/列约定并做物理校验；
5. **批量高性能数值引擎**：Numba、PCHIP/Hermite、`nan_policy`、多 observable；
6. **track 级多模型支持**：扩展模型只有在框架内保留原生维度才有价值，而不是再复制一份等龄线立方体。

定位：模型数据与正向建模底座；不把嵌套采样或 BMA 拟合作为核心竞争点。

### 7.2 模型支持优先级

| 层级 | 模型 | 现状 | 说明 |
| --- | --- | --- | --- |
| 已完成 | MIST v1.2/v2.5 | 支持 | 需暴露 α/Fe、v/vcrit 原生轴；全金属丰度处理与官方等龄线回归 |
| 已完成（部分） | PARSEC v1.2s/v2.0 | 支持 Z=0.014 | 需暴露 rotation 原生轴；补全 Z 扫描；HB 拼接迁移到 `repair` |
| 阶段 B（LACHESIS） | Dartmouth (DSEP) | 未支持（raw 已下载） | 官方 `.iso` 有 EEP 列但低主序不同源；需要 track 或同源重采样 |
| 阶段 B（LACHESIS） | YaPSI | 未支持（raw 不可得） | FITS track 包（Chebyshev + 中心氢）可像 MIST/PARSEC 一样从 track 定 EEP；2026-12-24 官网 404，仅有 LACHESIS 参考 cube |
| 阶段 B（LACHESIS） | BaSTI v2 | 未支持（raw 已下载） | 官方等龄线约 2100 点、固定关键点行；无 EEP；BaSTI-IAC 站点提供 track 与 α 网格 |
| 阶段 C | Geneva/SYCLIST | 未支持 | 旋转大质量恒星；MIST/PARSEC 在约 15 Msun 以上较弱 |
| 阶段 C | Yonsei-Yale (Y2)、STAREVOL、GARSTEC | 未支持 | 使用广泛；STAREVOL 支持旋转参数 |
| 独立分支 | BPASS | 未支持 | 双星族合成，不是单星 EEP |
| 独立分支 | Lyon/Baraffe (BHAC15)、AMES-Cond/Dusty、BT-Settl、ATMO | 未支持 | 亚恒星/年轻，仅等龄线，需要不同坐标契约 |

### 7.3 增加模型前的基础设施

1. 原生维度网格容器：具名轴（`feh`、`afe`、`vvcrit`、rotation、helium）及取值、单位、溯源，每个单元保存 track set 或等龄线网格；
2. 等龄线网格规范层（面向只发布等龄线、没有 track 的模型，如 BaSTI、DSEP 等龄线路径、亚恒星模型）；
3. 每个模型/版本的 `EEPSpec` 或坐标条目；
4. `berliner.repair` 结构化报告，迁移 PARSEC HB 拼接与同源重采样；
5. 下载脚本 + manifest + checksum + README（`berliner-data/raw/<model>/<version>/`）；
6. 合成等龄线 vs 官方等龄线验证框架；
7. 统一滤光片/BC 注册表（多模型支持的最大隐性成本）。

### 7.4 推荐分阶段路线

- **阶段 A**：实现原生维度网格层，暴露 MIST v2.5 的 `[alpha/Fe]`、`v/vcrit` 轴和 PARSEC v2.0 的 rotation 轴；完成 PARSEC 全金属丰度扫描，把 HB 拼接迁入 `repair`，用官方等龄线验证，实现 repair report 与 provenance。
- **阶段 B**：其余 LACHESIS 模型（Dartmouth、YaPSI、BaSTI）作为覆盖扩展，仅在需要对比研究时加入，带版本化坐标、验证框架、数据 manifest，并扩展多模型对比图。
- **阶段 C**：Geneva/SYCLIST 增加 rotation 与大质量恒星，然后 Y2、STAREVOL；BPASS 与亚恒星模型保持独立分支。
