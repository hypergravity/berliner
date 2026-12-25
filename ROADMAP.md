# berliner 研发完成度与路线图

更新日期：2026-12-25

> 状态备注：MIST v1.2/v2.5 官方 EEP 轨迹已全量打包到 jam（30 + 168 文件 + manifest）并通过 track→isochrone 回归；MIST v2.5 non-rotating 生产重跑已在 altair 上启动（结果尚未回传）；当前工作树含未提交的 Track 重构、PCHIP 默认插值、统一参数命名、published 数据 EEP/等龄线 benchmark、stellar-inference 教程与文档改动（WIP）。

## 1. 评分口径

- 百分比表示**面向用户可用的工程完成度**，综合考虑 API、实现、测试、文档和端到端集成，不等同于物理精度。
- 当前仓库规模：非 legacy 源码约 10,900 行，legacy 归档约 7,433 行，159 个测试通过（30 个测试文件），文档 42 页（中英文双语，42 个 `.po` 文件）。
- 原 `berliner-v1` 目录已清理；其运行代码归档在新仓库 `src/berliner/legacy`。
- 状态标记：
  - `可用`：已经有清晰入口、测试和基本文档
  - `建设中`：核心已有，但边界情况、数据完整性或测试不足
  - `占位`：仅有目录/文档/路线图预留，尚未形成可用功能

## 2. 总体完成度

**综合完成度：约 68%**

- 基础数值层、模型数据层和在线取数层完成度较高：插值（含 `PatchGridInterpolator` 与 `PchipCurve`）、IMF、EEP 规范、legacy 兼容、download 模块在 `70%–95%`；CI/CD 与发布闭环已打通
- 单星端到端链路已打通：`observables.bc`（YBC/MIST BC）、`PhotometricSystem`/`photometry`、`age_to_eep` 与 `forward_star` 已提供，真实 MIST/PARSEC 轨迹 + BC jam 数据可返回 EEP、表面性质和星等；默认插值已切换为可导的 PCHIP（保留 `interpolation="linear"`），公开参数命名已统一
- 基于 published 数据的 EEP 约定审计与四模型官方等龄线对比已由 `benchmark/benchmark_eep_isochrones.py` 落地（solar `log_age=9`，joblib 按空闲 CPU 并行），`stellar-inference` 教程覆盖测光+视差的四维后验与等龄线误差椭圆
- 主要瓶颈转向**多成分（金属丰度/α/旋转）网格插值、星族生成器 facade、数据修复与完整性、诊断/拟合**
- 当前最值得优先投入的两条线：**Phase 2 星族生成器与多成分网格**，以及论文 P0 的 **MIST 重跑 EEP 流程/对比与跨模型 EEP 分析**（non-rotating 重跑已在 altair 启动，流程准备可并行；详见 `berliner-data/manuscript/status.md`）

## 3. 按研发方向的模块完成度

### 3.1 核心数值与模型层

| 模块 | 完成度 | 状态 | 已完成 | 主要缺口 | 优先级 |
| --- | ---: | --- | --- | --- | --- |
| `berliner.interpolation` | 95% | 可用 | 线性/最近邻/PCHIP/Cubic Hermite/Cubic Spline/Akima；Numba float64/float32；`Patch`/`PatchGridInterpolator`/`WeightPolicy` 多 patch 拼接；统一 shape；多 observables；`nan_policy`；flat 输入；一维可导 `PchipCurve`（解析导数、单调反演、多根反演），作为 `age_to_eep` / 等龄线合成 / `forward_star` 默认插值；测试与 benchmark | 缺少自动化 benchmark 回归；HPC/并行/内存布局优化未展开；API 细节仍可能调整 | 中 |
| `berliner.coordinates`（EEP） | 84% | 可用 | 版本化 `EEPSpec`（MIST 1.2/2.5、PARSEC 1.2s/2.0）；primary/HB event；metric；resample；MIST header anchors 校验；单星 `age_to_eep` 反演（支持批处理，默认 PCHIP，可选 `interpolation="linear"`，参数统一为 `age_coordinate`/`interpolation`） | `RGBTip -> ZACHeB` 仍为线性桥接；HB 年龄是拼接约定；post-AGB anchor 1409 之后/WDCS 未覆盖（重跑 validation 已确定止于 post-AGB）；真实数据回归测试少 | 高 |
| `berliner.isochrones` | 76% | 可用 | `Track`（astropy `Table` 子类，`meta` 承载成分与 provenance）；MIST/PARSEC loader；MIST v1.2/v2.5 官方 EEP 全量 jam track（30 + 168 文件 + manifest）与 track→isochrone 回归；Dotter (2016) 风格 `eep_contour` 默认 PCHIP（可选 linear）；`age_coordinate`；published 数据 EEP 约定审计与四模型官方等龄线对比 benchmark（joblib 并行）；修复 IAMS–TAMS 直线问题；四模型对比图 | 缺少多金属丰度/多龄等龄线网格插值；缺少 IMF 加权等龄线接口；缺少性能基准与大规模测试；旧 `method="track"` 仍保留 | 高 |

### 3.2 单星正向建模方向

目标：`(age, mass, metallicity) -> observation`。BC/测光层是该方向的核心入口。

| 模块 | 完成度 | 状态 | 已完成 | 主要缺口 | 优先级 |
| --- | ---: | --- | --- | --- | --- |
| `berliner.observables`（测光总层） | 72% | 可用 | BC 子层（YBC + MIST BC）；`PhotometricSystem`/`load_photometric_system`/`list_bands`；`photometry` 输出绝对/视星等、消光（内嵌 BC）与距离模数；`forward_star` facade（默认 PCHIP，可选 linear）；公开参数命名统一（`log_teff`/`log_g`/`alpha_feh`/`z_sun`/`initial_mass`）；单一成分内批量广播；`stellar-inference` 教程（测光+视差 → corner + 等龄线穿过误差椭圆）；`observables` 与 `download`/BC API 兼容旧 jam 文件的 `afe` 键 | 原生多成分（金属丰度/α/旋转）网格插值；光谱/滤光片积分；星族 batch facade；MIST/PARSEC 跨后端系统默认选择仍待用户决策 | 高 |
| `berliner.observables.bc` | 78% | 可用 | YBC 常规表（`PatchGridInterpolator` + `YBCWeightPolicy`）与 MIST BC v1.2/v2.5（`MISTBCInterpolator`，参数/字段统一为 `log_teff`/`log_g`/`alpha_feh`）；jam `.npz` 读写；真实 raw 数据构建与回归 | 统一滤光片/测光系统注册表（已由 `PhotometricSystem` 收敛但未覆盖跨模型别名）；rYBC/iYBC 暂不纳入 | 高 |
| 单星正向建模场景 | 80% | 可用 | `age_to_eep` 公共入口；`forward_star` 公共 API、表面性质、星等、批量广播、边界警告与真实 MIST/PARSEC + BC jam 示例；默认 PCHIP 可导插值；`PchipGridInterpolator` 代理 MCMC 推断教程与等龄线误差椭圆展示 | 多金属丰度/成分连续插值；光谱输出；批量性能回归；与 T15 原生维度网格接轨 | 高 |

### 3.3 星族仿真方向

目标：给定 IMF、星族参数和样本数，生成可分析的单星族或复合星族。

| 模块 | 完成度 | 状态 | 已完成 | 主要缺口 | 优先级 |
| --- | ---: | --- | --- | --- | --- |
| `berliner.physics`（IMF） | 82% | 可用 | Salpeter、Kroupa、Chabrier、broken power law、lognormal；pdf/cdf/integrate/sample；测试完整 | 质量-光度关系、双星/致密天体、金属丰度依赖 IMF、特殊恒星类型未覆盖 | 低 |
| 星族仿真场景 | 32% | 建设中（偏早期） | IMF 采样、等龄线合成、场景文档；BC 网格、photometry 与 `forward_star` 已就绪 | resolved population 生成器 facade、SFH/化学演化、选择函数/完备度、双星、积分光谱缺失 | 极高 |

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
| 文档与 i18n | 95% | 可用 | Sphinx/MyST/sphinx-rtd-theme；42 页；顶层 toctree 直接列出各 section 页面（无二级 landing page）；Data 章拆为 `data/{repository,tracks,bc,provenance}` 并配静态图；新增 `development/naming` 命名约定页与 published 数据 benchmark 说明；observables/BC 与 `forward_star` 场景/教程/API 文档；新增 `stellar-inference` 教程（五波段测光+视差的 4D corner 图、等龄线穿过误差椭圆、PCHIP vs linear）并给现有教程补解释图；中英文 `.po` 翻译；英文/中文 0 warning 构建；RTD `latest`/`stable` 与中文翻译项目均构建成功；README 与安装文档更新 | 部分教程/场景仍以规划内容为主；新页与图件需持续维护翻译；缺 changelog/发布说明 | 高 |
| 工程化 / CI/CD | 89% | 可用 | `src` 布局；依赖 `==` 锁定；159 tests；Ruff 门禁（排除 legacy）；GitHub Actions（pytest 3.13/3.14、Ruff、双语文档 0 warning）；tag → build → PyPI trusted publishing；CalVer 版本（`2026.12.0`、`2026.12.1` 已发布） | 无 coverage 阈值；无类型检查 CI；无 pre-commit；无 benchmark 回归；无自动 changelog/release notes | 中 |

### 完成度较高的部分

- **插值层（95%）**：接口、算法、测试和 benchmark 最完整，新增一维可导 `PchipCurve` 并作为演化关系默认插值，是当前最扎实的基础层
- **文档与 i18n（95%）**：42 页中英文文档、RTD `stable`/`latest` 与中文项目全部打通
- **legacy 兼容（88%）**：归档完整、依赖已清理、不干扰新 API
- **工程化/CI-CD（89%）**：159 个测试、Ruff、双语文档与 tag→PyPI 发布闭环已建立
- **download 模块（86%）**：PARSEC/MIST 单对象在线取数流程已打通，接口统一为 `Table`
- **IMF（82%）**：常用 IMF 齐全，接口简洁，测试充分
- **EEP 规范（82%）**：版本化和 MIST/PARSEC 适配框架已经成立，published 数据 EEP 约定审计与官方等龄线对比已落地
- **BC 数据层（70%）**：YBC 与 MIST BC 网格、jam 产物和真实数据回归已落地，是测光层的底座

## 4. 当前最薄弱的环节

1. **端到端单星测光已打通，多成分与星族层仍缺**
   - `observables.bc`、`PhotometricSystem`/`photometry`、`age_to_eep` 与 `forward_star` 已实现并有真实 MIST/PARSEC + BC jam 验证；但 `Track` 序列仍是单一成分，多金属丰度/α/旋转网格插值和 `simulate_population(...)` 尚未实现。
2. **端到端公共 API 仍缺星族入口**
   - 单星入口 `forward_star(...)` 已具备；`simulate_population(...)` 尚未实现。
3. **PARSEC 数据与 EEP 约定仍是临时方案**
   - `RGBTip -> ZACHeB` 线性桥接、HB 年龄拼接、VLMS、`M_TRGB` clamp、仅 Z=0.014 都需要在文档中定性并最好由用户确认科学口径。
4. **测试与验证不平衡**
   - 159 个测试主要覆盖插值、IMF、采样、BC 合成数据与 download mock；adapters/PARSEC 真实数据、端到端等龄线和真实 BC 回归仍薄；没有 coverage 阈值；published 数据 benchmark 已补 EEP 约定与官方等龄线对比，但尚未纳入 CI 回归。
5. **数据仓库的 manifest 与按需下载未完成**
   - `berliner.data`、`raw/` + `jam/` 布局、raw 下载 manifests/checksums 与真实 BC jam 构建已落地（`jam/bc` 330 文件约 2.7 GB）；MIST v1.2/v2.5 官方 EEP 轨迹已打包为 `jam/tracks/mist`（30 + 168 文件 + `manifest.json`，schema `berliner.tracks.mist.v1`）并用 `scripts/verify_track_jam.py` 验证全量 track→isochrone；仍缺 jam 产物 manifest/schema 规范统一、缺失时自动下载，以及自定义重跑版（`.npz` + 仿制 `.track.eep`）产品规范。
6. **isochrone 高级能力不足**
   - 等龄线网格插值、多金属丰度、IMF 加权、SFH、性能评估都尚未规划到代码层。
7. **工程门禁仍可加强**
   - Ruff 已纳入 CI 门禁；仍缺类型检查、pre-commit、coverage 阈值与 benchmark 回归。
8. **模型覆盖面与原生维度不足**
   - 目前只正式支持 MIST 和 PARSEC，且 MIST v2.5 的 `[alpha/Fe]`/`v/vcrit` 与 PARSEC v2.0 的 rotation 尚未作为原生轴暴露；LACHESIS 其余模型和其他主流模型未接入，详细评估见第 7 节。

## 5. 未来蓝图

### Phase 0：工程地基与仓库收口（P0，基本完成）

目标：让仓库进入可稳定协作、持续集成和可发布的状态。

- ✅ GitHub Actions：pytest（3.13/3.14）、Ruff、双语文档构建（`-W` 0 warning）
- ✅ `tag -> build sdist/wheel -> PyPI` 发布流程（Trusted Publishing）；CalVer `2026.12.0`、`2026.12.1` 已发布
- ✅ 在 `main` 打新 tag 修复 RTD `stable`；`berliner-zh-cn` 作为中文翻译项目构建成功
- ✅ README 与安装文档收敛（Python >= 3.13、PyPI 安装、链接到 RTD）
- ⬜ 增加 coverage 报告和基本阈值（优先覆盖 adapters / isochrones / sampling / download / observables）
- ⬜ 类型检查、pre-commit、benchmark 回归、自动 changelog
- 验收：push/PR 自动跑通测试与双语文档；`stable` 和 `latest` 都成功；新 tag 可发布（已达成）

### Phase 1：测光层、BC 与单星正向建模（P0，最关键）

目标：打通 `(age, mass, metallicity) -> observation`。

- ✅ 实现 `observables.bc`：YBC（`PatchGridInterpolator` + `YBCWeightPolicy`）与 MIST BC（`MISTBCInterpolator`）网格加载、插值、jam `.npz` 读写；真实 raw 数据构建与回归已跑通
- ✅ 补齐 `observables` 顶层：
  - `PhotometricSystem` / `load_photometric_system` / `list_bands`：统一 YBC 与 MIST BC 后端及波段元数据
  - `photometry`：`Teff/logg` 与波段映射，绝对/视星等、消光（BC 网格内嵌）与距离模数
- ✅ 实现 `age -> EEP` 公共换算（`age_to_eep`），以及 `forward_star` facade
- ✅ 新增一维可导 `PchipCurve`，`age_to_eep`、`synthesize_isochrone` 与 `forward_star` 默认 PCHIP（保留 `interpolation="linear"`）
- ✅ 统一公开参数命名（`log_teff`/`log_g`/`alpha_feh`/`z_sun`/`initial_mass`/`age_coordinate`），移除短别名并补命名约定文档
- ✅ 增加批量广播测试与真实 MIST/PARSEC + BC jam 验证（2000 星批量约 0.08 s）
- ✅ published 数据 EEP 约定审计与四模型官方等龄线对比 benchmark（`benchmark/benchmark_eep_isochrones.py`，joblib 空闲 CPU 并行）
- ✅ 新增 `stellar-inference` 教程（五波段测光+视差 → 4D corner、等龄线穿过误差椭圆、PCHIP vs linear），并更新场景、概念、API、教程与中文翻译
- 剩余：跨金属丰度/α/旋转的连续插值需等待 T15 原生维度网格层；光谱/滤光片积分与星族 facade 属 Phase 2
- 验收：给定 MIST/PARSEC 网格和 BC 数据，单个恒星可返回有限、可复现的 EEP、表面性质和星等；包含批量计算测试（已达成）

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
- 明确 post-AGB/WD EEP 1409–1721 支持范围：口径已定（自制重跑 validation 止于 post-AGB 的 anchor 1409，不纳入 WDCS 1420–1721；下游 MATCH/Galaxia/亮星星团场景不依赖 WDCS）；产品标记与文档待落库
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

1. **T02 + T03（论文 P0，立即开工）**：在 altair non-rotating 重跑运行期间，把多质量 raw history → event detection → EEP resampling 与 published track 对比批处理化；validation 统一截止 post-AGB / anchor 1409，处理 TACHeB/post-AGB anchor 稳健性，并支持读取 altair 产出
2. ~~**Phase 1 收尾（包主线，可与 1 并行）**~~（已完成）：`age_to_eep`、`PhotometricSystem`/`photometry`、`forward_star` 与真实 MIST/PARSEC + BC jam 示例已落地；PCHIP 默认插值、参数命名统一、published 数据 benchmark 与 `stellar-inference` 教程也已补齐；下一步进入 Phase 2 星族 facade 与 T15 多成分网格
3. **T05/T06（P0，可并行）**：用现有 MIST/PARSEC published 数据推进全质量/全阶段 revised EEP（至 anchor 1409）；T06 跨模型 age–EEP Jacobian 已有四模型图/表，下一步补全质量/阶段覆盖并整合进正文
4. **T12/T17（自定义 MIST v2.5 产品）**：定义 `jam/tracks/mist/v2.5-rerun` 的 `.npz` + 仿制 `.track.eep` 双导出 schema/manifest（`has_wdcs=false`、`phase_coverage`、provenance），先以 1 Msun pilot 做数值一致性回归
5. **T07/T08（PARSEC 官方等龄线对比与约定敏感性，可并行）**：published 数据 solar 等龄线对比已由 `benchmark/benchmark_eep_isochrones.py` 落地（含 MIST v1.2/v2.5 与 PARSEC v1.2s/v2.0），下一步扩展到全 Z 并量化 `RGBTip→ZACHeB` 桥接、HB 年龄等约定敏感性
6. **T04（rerun tracks 合成 isochrones vs 官方）**：依赖 T02/T03 与 altair 产物；比较时 mask 官方 WDCS（1420–1721）
7. **T11–T13（核心结果齐备后）**：图件标准化、数据产品/DOI、全文整合与投稿元数据
8. **Phase 2 population、Phase 3 `berliner.repair` 与 Phase 4/5、工程门禁**：resolved population / IMF 加权等龄线、PARSEC HB 拼接迁移、诊断/拟合、性能基线与工程收尾（coverage、类型检查、pre-commit、benchmark 回归）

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

1. 原生维度网格容器：具名轴（`feh`、`alpha_feh`、`vvcrit`、rotation、helium）及取值、单位、溯源，每个单元保存 track set 或等龄线网格；
2. 等龄线网格规范层（面向只发布等龄线、没有 track 的模型，如 BaSTI、DSEP 等龄线路径、亚恒星模型）；
3. 每个模型/版本的 `EEPSpec` 或坐标条目；
4. `berliner.repair` 结构化报告，迁移 PARSEC HB 拼接与同源重采样；
5. 下载脚本 + manifest + checksum + README（`berliner-data/raw/<model>/<version>/`）；
6. 合成等龄线 vs 官方等龄线验证框架；
7. 统一滤光片/BC 注册表（YBC/MIST BC loader 已落地，跨模型注册表仍待做）。

### 7.4 推荐分阶段路线

- **阶段 A**：实现原生维度网格层，暴露 MIST v2.5 的 `[alpha/Fe]`、`v/vcrit` 轴和 PARSEC v2.0 的 rotation 轴；完成 PARSEC 全金属丰度扫描，把 HB 拼接迁入 `repair`，用官方等龄线验证，实现 repair report 与 provenance。
- **阶段 B**：其余 LACHESIS 模型（Dartmouth、YaPSI、BaSTI）作为覆盖扩展，仅在需要对比研究时加入，带版本化坐标、验证框架、数据 manifest，并扩展多模型对比图。
- **阶段 C**：Geneva/SYCLIST 增加 rotation 与大质量恒星，然后 Y2、STAREVOL；BPASS 与亚恒星模型保持独立分支。
