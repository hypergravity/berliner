# berliner 研发完成度与路线图

更新日期：2026-12-23

## 1. 评分口径

- 百分比表示**面向用户可用的工程完成度**，综合考虑 API、实现、测试、文档和端到端集成，不等同于物理精度。
- 当前仓库规模：非 legacy 源码约 6,760 行，legacy 归档约 7,430 行，107 个测试通过，文档 39 页（中英文双语，39 个 `.po` 文件）。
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
