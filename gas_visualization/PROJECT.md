# Gas Visualization — 项目文档

> 声明：本文档完全由Codex生成，面向专业开发者与AI Agent介绍项目逻辑，普通使用者无需关注内容。

面向燃气锅炉排放软监测实验数据的桌面可视化平台。基于 Electron + Vue 3 + TypeScript + ECharts 构建，只读浏览 `gas_forecasting` 实验产物，不执行模型训练和 Python 脚本。

---

## 设计原则

### 1. 只读消费

平台严格读取 Python 训练流水线产出的 CSV / JSON / YAML 文件并做交互式渲染，不参与训练过程。前端与训练基础设施完全解耦，可指向任意一组已完成的实验输出目录。

### 2. 桌面应用而非 Web 服务

选择 Electron 而非浏览器 + 服务器的原因：
- 无需部署和维护服务端进程
- 通过 Node.js `fs` 模块直接访问本地文件系统，扫描输出目录、读取 CSV / YAML
- 图表导出使用 `dialog.showSaveDialog` 原生保存对话框
- 主要用户为在本地运行实验的数据分析人员

### 3. 配置驱动

几乎所有行为均由磁盘上的 YAML / JSON 配置文件控制：

- `config.yml` — 应用行为（数据路径、断点阈值、默认值、实时模式参数、UI 偏好）
- `boilers.yml` — 需扫描的锅炉列表及其输出目录
- `user-settings.json` — 持久化的 UI 选择状态（选择器值、可见范围、图层开关）

更换数据源或调整界面无需重新编译。所有配置文件在读取时经过 `shared/contracts.ts` 中的 `validate*()` 函数校验——使用 `deepMerge` 应用默认值后在运行时断言类型。

---

## 架构总览

```
┌─ Electron 主进程 ───────────────────────────────────────────┐
│                                                              │
│  main.ts                                                     │
│    └─ createMainWindow() → BrowserWindow                     │
│       (1600×1000, min 1280×820, contextIsolation: true)      │
│                                                              │
│  ipc.ts                                                      │
│    └─ registerIpcHandlers({workspaceDir, mainLogger,         │
│         rendererLogger})                                     │
│       └─ 12 个 ipcMain.handle：                              │
│          initializeApp, getConfig, saveConfig,                │
│          getBoilers, saveBoilers, getUserSettings,            │
│          saveUserSettings, scanRuns, loadRunBundle,           │
│          agentQuery, writeRendererLog, exportChartImage       │
│                                                              │
│  services/ (懒加载，首次 IPC 调用时由 getServices() 初始化)      │
│  ├─ runtime.ts      工作区初始化、配置文件读写与校验、路径解析  │
│  ├─ dataService.ts  scanRuns / loadRunBundle：扫描输出目录、   │
│  │                  解析 CSV/YAML/JSON、构建 run bundle       │
│  ├─ agentService.ts  DeepSeek 智能体：工具注册表、多步 agent   │
│  │                   循环（最多 6 步）、结果缓存               │
│  ├─ logger.ts       异步追加式文件日志（main.log /             │
│  │                  renderer.log，写入 logs/ 目录）            │
│  └─ keyService.ts   从仓库根目录 keys.cfg 读取键值对           │
│                                                              │
├─ Preload 桥接层 ─────────────────────────────────────────────┤
│  preload.ts                                                  │
│    └─ contextBridge.exposeInMainWorld("gasViz", {            │
│         initializeApp, getConfig, saveConfig,                 │
│         getBoilers, saveBoilers, getUserSettings,             │
│         saveUserSettings, scanRuns, loadRunBundle,            │
│         agentQuery, exportChartImage, writeRendererLog        │
│       })                                                     │
│    每个方法 = 一次 ipcRenderer.invoke 调用，无事件总线          │
│                                                              │
├─ 渲染进程 (Vue 3 + Vite) ────────────────────────────────────┤
│                                                              │
│  src/main.ts → createApp → Pinia → Router → mount             │
│     → store.initialize() → window.gasViz.initializeApp()      │
│  src/App.vue → 加载中 / 错误提示 / <router-view>              │
│  src/router/index.ts → 3 条 hash 路由：                       │
│    / → DashboardPage, /detail → DetailPage,                   │
│    /realtime → RealtimePage                                  │
│  src/stores/appStore.ts → 单一 Pinia store，包含全部渲染进程    │
│    状态：选择器、bundle 数据、图表配置、实时模式状态、          │
│    agent 会话、错误信息。22 个 getter + 30 个 action。          │
│  src/pages/                                                  │
│  ├─ DashboardPage.vue    三张 SummaryCard + RunSelectionPanel │
│  ├─ DetailPage.vue       三栏布局（StatusPanel + Chart +      │
│  │                        MetricsPanel / ModelInfoPanel）     │
│  └─ RealtimePage.vue     同 DetailPage 布局，但系列数据切片    │
│                          至当前回放索引，真实值强制隐藏         │
│  src/components/                                             │
│  ├─ TimeSeriesChart.vue     ECharts 封装：图层开关、降采样、    │
│  │                          双图表联动、断点插入、dataZoom      │
│  ├─ RunSelectionPanel.vue   锅炉 / 实验 / fold / split / 变量  │
│  │                          选择器 + 刷新按钮                  │
│  ├─ MetricsPanel.vue        detail 模式显示 8 项指标；          │
│  │                          realtime 模式显示 8 项滑动统计     │
│  ├─ StatusPanel.vue         当前时间戳下各输出变量的预测值 /     │
│  │                          真实值快照表格                     │
│  ├─ ModelInfoPanel.vue      锅炉名称、实验名、模型名、数据集    │
│  ├─ AgentChatPanel.vue      对话界面：消息列表、范围下拉框、     │
│  │                          清空会话按钮、内置示例问题          │
│  ├─ SettingsDrawer.vue      右侧抽屉：11 个表单字段 +           │
│  │                          6 个 checkbox，保存时触发重载       │
│  └─ SummaryCard.vue         键值对卡片布局（仪表板用）          │
│                                                              │
├─ 共享模块（主进程与渲染进程均可 import）────────────────────────│
│  shared/contracts.ts      类型守卫 + deepMerge + 默认值 +       │
│                           validateAppConfig / BoilersConfig /  │
│                           UserSettings / RunSummary /          │
│                           RunBundle                           │
│  shared/outputProtocol.ts 正则列发现（_true / _pred / _std /    │
│                           _q*）、时间序列构造、分位数区间解析、  │
│                           metrics_summary 逐变量拆分            │
│  shared/timeSeries.ts     buildBrokenLineData（断点 null 插入）、│
│                           resolveInitialVisibleRange、          │
│                           resolveRealtimeVisibleRange、         │
│                           findNearestTimeIndex（二分查找）      │
│  shared/metrics.ts        calculateRegressionMetrics（RMSE /    │
│                           MAE / MAPE / count）、分布统计、       │
│                           calculateUncertaintyMetrics、         │
│                           computeVisibleMetrics、               │
│                           computeRealtimeMetrics               │
│  shared/variableCatalog.ts 5 个输出变量的元数据注册表            │
│                           （中文名、单位、颜色、阈值）            │
│  shared/ipcTypes.ts       IPC 请求 / 响应 TypeScript 类型定义    │
│                                                              │
└──────────────────────────────────────────────────────────────┘
```

---

## 模块职责

### 主进程

| 模块                                | 核心职责                                                                                                                                                                                                                                                                 |
| ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `electron/main.ts`                  | 应用生命周期管理、BrowserWindow 创建（开发模式加载 Vite dev server，生产模式加载 `dist/index.html`）、macOS `activate` 事件处理                                                                                                                                          |
| `electron/ipc.ts`                   | 注册全部 12 个 IPC handler。服务模块采用懒加载（`getServices()` 返回 Promise.all 的缓存结果），首次 IPC 调用时初始化                                                                                                                                                     |
| `electron/preload.ts`               | 通过 `contextBridge.exposeInMainWorld` 将 12 个 API 方法挂载到 `window.gasViz`，每个方法仅调用 `ipcRenderer.invoke`                                                                                                                                                      |
| `electron/services/runtime.ts`      | `ensureWorkspaceReady` 创建缺失的配置文件与 logs 目录；`readConfig` / `saveConfig` 等六个读写函数均经过 contracts 校验                                                                                                                                                   |
| `electron/services/dataService.ts`  | `scanRuns` 遍历 boilers.yml 中配置的所有 output_dirs，检查每个子目录是否含 config.yml + metrics_summary.csv + 至少一个 `fold_*` 目录；`loadRunBundle` 并行读取配置、指标、fold 摘要和全部 segment CSV，通过 `discoverSeriesColumns` + `buildRunSeries` 构造类型化 bundle |
| `electron/services/agentService.ts` | 管理 DeepSeek API 交互与工具调用循环。包含 5 个本地 JS 工具函数、结构化 JSON 协议解析、基于 `boilerId\|runPath\|fold\|split` 键的 bundle 缓存                                                                                                                            |
| `electron/services/logger.ts`       | 基于 `fs.appendFile` 的异步日志器，自动添加 ISO 时间戳前缀，通过 `createLogger(logsDir, name)` 工厂创建                                                                                                                                                                  |
| `electron/services/keyService.ts`   | 读取仓库根目录 `keys.cfg`（格式 `NAME: "value"`），按名称返回 API 密钥                                                                                                                                                                                                   |

### 渲染进程

| 模块                                   | 核心职责                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `src/main.ts`                          | Vue 应用启动：`createApp(App)` → `use(createPinia())` → `use(router)` → `mount("#app")`，挂载后调用 `store.initialize()`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `src/App.vue`                          | 根壳：`v-if="!store.initialized"` 显示加载状态 → `v-else-if="store.errorMessage"` 显示错误 → `v-else` 渲染 `<router-view>`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `src/stores/appStore.ts`               | 全部渲染进程状态集中在单一 Pinia store。关键状态字段见 `createDefaultState()`：选择器（boilerId / runPath / fold / split / variable）、当前 bundle、可见范围、图表图层开关、实时模式（active / isPlaying / currentIndex / statsWindowSeconds / autoFollow）、agent 会话（messages / isLoading / errorMessage / scopePreference / contextKey）。用户设置通过 250 ms 防抖 `scheduleSettingsPersist()` 写入磁盘。关键 action 包括 `initialize()`、`loadSelectedRun()`（含变量校验、可见范围恢复、agent 上下文重置）、`applyRunSelection()`、`activateRealtimeMode()` / `deactivateRealtimeMode()`、`askAgent()` |
| `src/pages/DashboardPage.vue`          | 三张 `SummaryCard` + `RunSelectionPanel`（含刷新按钮和变量选择器）。`runItems` 从 `currentBundle.metadata` 取 boilerName / modelName / fold / rowCount / segmentCount；`metricItems` 从 `summaryMetrics.aggregate` 取 Mean RMSE / MAE / MAPE / Coverage                                                                                                                                                                                                                                                                                                                                                      |
| `src/pages/DetailPage.vue`             | 三栏布局。左侧 `StatusPanel`（`snapshot = store.selectedSnapshot`，由 `selectedIndex` getter 根据 `selectedTimeMs` 二分查找最近行生成）；中间 `TimeSeriesChart`（接收 `timeRows`、`series`、`visibleRange`、`chart` 等 props，emit `update-visible-range` / `select-time` / `toggle` / `export-chart`）；右侧 `MetricsPanel`（variant="detail"）+ `ModelInfoPanel`。图表底部 `AgentChatPanel`                                                                                                                                                                                                                |
| `src/pages/RealtimePage.vue`           | 同 DetailPage 布局但使用实时数据：`series = store.realtimeChartSeries`（`sliceSeriesUntilIndex` 切片 + actual 强制为空数组），`capabilities = store.realtimeChartCapabilities`（`hasActual: false`），`visibleRange = store.realtimeVisibleRange`。`onMounted` 调用 `store.activateRealtimeMode()`，`onBeforeUnmount` 调用 `store.deactivateRealtimeMode()`                                                                                                                                                                                                                                                  |
| `src/components/TimeSeriesChart.vue`   | 核心可视化组件。Props 接收 `timeRows`、`variableMeta`、`series`、`chart`、`capabilities`、`visibleRange`、`gapBreakSeconds`、`mode`（detail / realtime）、`isAutoFollow`。内部维护两个 ECharts 实例（主图 + 可选标准差子图），通过 `watch` 响应数据与范围变化更新图表。支持 `exportImage()` 导出 dataURL                                                                                                                                                                                                                                                                                                     |
| `src/components/RunSelectionPanel.vue` | 顶部选择栏，含 5 个下拉/输入：锅炉（boiler_id → boiler_name）、实验运行（runPath → runName）、Fold（数字）、Split（train / test）、变量（fieldCn）。`compact` prop 控制是否显示标题行；`show-refresh-button` 控制刷新按钮                                                                                                                                                                                                                                                                                                                                                                                    |
| `src/components/MetricsPanel.vue`      | 指标面板。detail 模式显示 8 项：RMSE / MAE / MAPE / 样本数 / 均值 / 标准差 / 覆盖率 / 平均区间宽度。realtime 模式显示 8 项：当前值 / 样本数 / 均值 / 标准差 / 最小值 / 最大值 / 平均区间宽度 / 平均标准差。realtime 模式下的统计窗口长度可通过数字输入框修改                                                                                                                                                                                                                                                                                                                                                 |
| `src/components/StatusPanel.vue`       | 左侧快照面板，按变量分组展示当前时间戳下的预测值（和真实值，若 `showActual=true`）。每个变量以 `<article>` 渲染一张小表格                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `src/components/ModelInfoPanel.vue`    | 显示已加载 bundle 的元信息：锅炉名称、实验名、模型名、数据集（split）                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `src/components/AgentChatPanel.vue`    | AI 对话界面：消息列表（区分 user / assistant / error 角色）、底部输入框 + 发送按钮、范围下拉选择器、清空会话按钮、空状态内置示例问题。assistant 消息可展开分析步骤和工具调用追踪                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `src/components/SettingsDrawer.vue`    | 通过 `<teleport to="body">` 渲染的右侧抽屉面板。表单字段与 `config.yml` 字段一一对应（11 个 input/select + 6 个 checkbox）。打开时从 `store.config` 深拷贝初始化 `draft`，保存时调用 `store.saveConfigDraft()` 写入磁盘并触发 `refreshRuns()`                                                                                                                                                                                                                                                                                                                                                                |
| `src/components/SummaryCard.vue`       | 仪表板通用卡片：标题 + 副标题 + 键值对列表（支持 inline 模式，label 和 unit 并排显示）                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |

### 共享模块

| 模块                        | 核心职责                                                                                                                                                                                                                                                                                                                                        |
| --------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `shared/contracts.ts`       | `DEFAULT_APP_CONFIG` / `DEFAULT_BOILERS_CONFIG` / `DEFAULT_USER_SETTINGS` 常量；`deepMerge()` 递归合并默认值与用户输入；6 个 `assert*()` 辅助函数；`validateAppConfig()` / `validateBoilersConfig()` / `validateUserSettings()` / `validateRunSummary()` / `validateRunBundle()` 导出校验函数。注意 `validateAppConfig` 显式拒绝 `voice` 字段   |
| `shared/outputProtocol.ts`  | `discoverSeriesColumns(headers)` 通过正则发现数据列；`buildRunSeries(rows, columnSpecs)` 将 CSV 行转换为按字段组织的数值数组；`resolvePrimaryInterval()` 按优先级自动选择置信区间对；`splitMetricRowByVariable()` 将 metrics_summary 的宽表拆分为逐变量结构；`detectPredictionMode()` 从 config 和 foldSummary 推断不确定性方法                 |
| `shared/timeSeries.ts`      | `buildBrokenLineData()` 在超阈值的相邻点间插入 `[previousTime+1, null]`；`resolveInitialVisibleRange()` 默认显示最后 `daysPerChunk` 天的数据；`resolveRealtimeVisibleRange()` 保持最新点约在视口 88% 位置；`findNearestTimeIndex()` 二分查找最近时间戳                                                                                          |
| `shared/metrics.ts`         | `calculateRegressionMetrics()` 返回 rmse / mae / mape / count（MAPE 分母绝对值 < 1e-8 时跳过该样本）；`calculateDistributionStats()` 返回 count / min / max / mean / std；`calculateUncertaintyMetrics()` 返回 coverage / intervalWidth / meanStd；`computeVisibleMetrics()` 和 `computeRealtimeMetrics()` 分别组合上述函数服务于详情页和实时页 |
| `shared/variableCatalog.ts` | `VARIABLE_MAP` 注册了 5 个输出变量：CO（ppm, #157f3b）、CO₂（%, #47b36e）、NOx（mg/m3, 阈值 30, #0b5d2f）、O₂（%, #5dbb63）、Flue gas temperature（°C, #4a8f52）。未知变量回退为 fieldEn 本身、空单位、无阈值、默认绿色                                                                                                                         |
| `shared/ipcTypes.ts`        | 定义 `SplitName`、`LoadRunBundleRequest`、`AgentQueryRequest`、`RendererLogPayload`、`ExportChartImagePayload` 和 `GasVizApi` 接口，约束 IPC 通信                                                                                                                                                                                               |

---

## 关键设计决策

### 单一 Pinia Store

渲染进程所有状态集中在单个 Pinia store 中，不拆分为多个模块。选择器状态、bundle 数据、图表配置、实时播放状态和 agent 消息高度耦合——例如 `loadSelectedRun()` 在加载新 bundle 后需要同时更新选择器、可见范围、选中时间、agent 上下文和实时播放状态。单一 store 避免了跨 store 的循环依赖，且 `clonePlain()` 可序列化完整状态快照用于调试。

### ECharts 降采样渲染

`TimeSeriesChart` 在将数据传递给 ECharts 之前先对可见窗口内的数据点做降采样（上限约 6000 点），防止数十万采样点的训练集导致渲染进程卡死。悬停 tooltip 仍通过 `findNearestTimeIndex` 查询全分辨率数据中的最近索引，保证 tooltip 数值精确。

### 时间断点插入

传感器数据常有不规则采样或长时间停机。`buildBrokenLineData()` 在相邻点时间差超过 `config.data.gap_break_seconds` 阈值时，在两个点之间插入 `[previousTimeMs + 1, null]`。ECharts 将 `null` 值渲染为线断点，防止隔夜停机或传感器掉线导致的虚假视觉连续性。

### 置信区间渲染

区间带通过 ECharts 的 `stack` 模式实现：一个透明基准系列（下界）上堆叠一个半透明面积系列（上界与下界的差值）。此方案无需 `graphic` 自定义元素，渲染效率高，且支持 ECharts 原生的 tooltip 和缩放。分位数实验同时渲染 50% / 90% / 99% 分位数区间带；只有 `<variable>_pred` 与 `<variable>_std` 的贝叶斯不确定性实验渲染 1σ / 2σ / 3σ 区间带。

### 实时模拟而非真实连接

实时页面通过 `setInterval` 逐采样点回放已加载的数据集。`sliceSeriesUntilIndex()` 将数据截取至 `currentIndex`，且 `actual` 始终为空数组（模拟现场仅知预测值）。指标面板调用 `computeRealtimeMetrics()` 计算以当前时刻为截止点的尾部滑动窗口统计。此设计使数据分析人员无需部署即可预览模型的在线表现。

### Agent 结构化工具调用

AI 智能体使用固定 JSON 协议而非自由函数调用：

1. 大模型输出 `{"type":"tool_call","tool":"工具名","arguments":{...},"reason":"..."}`
2. 主进程在 `cachedBundleContext` 中的内存数据上执行对应 JS 工具函数
3. 工具结果以 `TOOL_RESULT <toolName>` 格式注入对话历史
4. 大模型重复以上或输出 `{"type":"final","answer":"...","analysis_steps":[...],"scope_used":"..."}`

最多 6 步循环。每次工具调用及结果均在 UI 中通过可展开的追踪记录展示。对话历史保留最近 8 轮。

### IPC 作为薄 RPC 层

Preload 桥接层暴露 12 个扁平方法，每个方法仅做 `ipcRenderer.invoke(channel, ...args)`。不存在 EventEmitter、不存在流式传输、不存在跨进程共享响应式状态。渲染进程发起请求，主进程返回 JSON 可序列化的结果。此模型避免了跨进程同步导致的隐蔽 bug。

### 校验式配置管线

`shared/contracts.ts` 中的 `validateAppConfig()` 等函数采用 `deepMerge(defaults, input)` → 类型断言 的两步策略。默认值填充缺失字段，类型断言在加载时即暴露配置错误（如 `data.root_dir` 不是字符串、`realtime.stats_window_seconds_max < stats_window_seconds_min` 等），而非在后续使用中产生隐秘行为。

---

## 数据流

### 应用启动

```
main.ts → ensureWorkspaceReady(workspaceDir)
   ├─ mkdir logs/
   └─ ensureFile config.yml / boilers.yml / user-settings.json / PROGRESS.md / PROJECT.md
   ↓
createMainWindow()
   ├─ dev: 加载 http://127.0.0.1:5173 + 打开 DevTools
   └─ prod: 加载 dist/index.html
   ↓
渲染进程 mount → store.initialize()
   ↓
window.gasViz.initializeApp()  (IPC → 主进程)
   ├─ services.ensureWorkspaceReady()
   ├─ Promise.all([readConfig, readBoilers, readUserSettings, scanRuns])
   └─ 返回 {config, boilers, userSettings, runs}
   ↓
store: 校验 userSettings → 恢复 selection / chart / visibleRange →
      normalizeSelection() → loadSelectedRun() → initialized = true
```

### 加载 Run Bundle

```
用户修改选择器 → store.applyRunSelection(patch)
   ↓  Object.assign(selection, patch)
   ↓  normalizeSelection()
   │   ├─ 校验 boilerId 存在于 runSummaries 中
   │   ├─ 校验 runPath 存在于当前 boiler 的运行列表中
   │   ├─ 校验 fold 在 availableFolds 内
   │   └─ 校验 split 在 availableSplits 内
   ↓  scheduleSettingsPersist() (250ms 防抖)
   ↓  loadSelectedRun()
   ↓
window.gasViz.loadRunBundle({boilerId, runPath, fold, split})  (IPC → 主进程)
   ↓
dataService.loadRunBundle():
   1. readYamlFile(config.yml) + readCsvFile(metrics_summary.csv)
      + readJsonFile(fold_N/fold_summary.json) + readPredictionRows(fold_N, split)
      → 四个 Promise.all 并行
   2. readPredictionRows: 遍历 {split}_predictions/segment_*.csv，
      每个 CSV 用 PapaParse 解析，为每行附加 segmentId = path.basename(fileName, ".csv")
   3. discoverSeriesColumns(headers) → 正则匹配 _true / _pred / _std / _q*
   4. resolveTargetVariables(config, columnSpecs)
      → 优先取 config.training.regression.target_var_names；分类实验取 config.training.classification.target_var_name；否则按 CSV 列发现顺序
   5. buildRunSeries(predictionRows, orderedColumnSpecs)
      → 遍历每行，对每个变量提取 actual / predicted / lower / upper / std / quantiles 数组
   6. buildVariableDescriptors → getVariableMetadata 注入中文名/单位/阈值/颜色
   7. buildSummaryMetrics → buildFoldMetricRow + buildAggregateMetrics
   8. validateRunBundle → 运行时类型断言
   ↓
store.currentBundle = bundle
   ├─ 校验并可能回退 selection.variable
   ├─ resolveInitialVisibleRange (若 user-settings 中无持久化范围)
   ├─ selectedTimeMs = 最后一行的时间戳
   ├─ 若 agent 上下文键变化 → resetAgentConversation
   └─ scheduleSettingsPersist()
```

---

## CSV 列解析协议

`shared/outputProtocol.ts` 中的 `discoverSeriesColumns()` 通过两个正则发现所有变量列：

```
SERIES_SUFFIX_PATTERN = /^(.*)_(true|pred|std)$/
QUANTILE_PATTERN     = /^(.*)_q(.+)$/
```

- `time`、`sample_index`、`segmentId` 列被显式跳过
- `NOx_q0_25` → 变量 `NOx`，分位数标签 `0_25`，数值 `0.25`
- 分位数按数值升序排列
- `resolvePrimaryInterval()` 按固定优先级自动选择置信区间对

`splitMetricRowByVariable()` 解析 `metrics_summary.csv`：fold 列值 `{split}_{variable}_{metric}` 格式（如 `test_NOx_rmse`），提取各 fold 的指标值及 `mean` 列。

---

## Agent 系统

### 架构

```
用户提问 → AgentChatPanel (src/components/AgentChatPanel.vue)
   → store.askAgent(question)
     → window.gasViz.agentQuery({question, messages, scopePreference, ...})
       → agentService.runAnalysisAgent(workspaceDir, request, logger)
         → getAnalysisContext() → 按 contextKey 缓存 bundle
         → buildSystemPrompt(context)
            → 包含当前上下文摘要（scopeOverview JSON）+ 可用工具列表
         → Agent 循环 (MAX_AGENT_STEPS = 6):
             1. callDeepSeek(system + history (最近 MAX_HISTORY_MESSAGES=8 轮)
                + question)
                → fetch POST https://api.deepseek.com/chat/completions
                → model: deepseek-chat, temperature: 0.1, timeout: 60s
             2. parseStructuredResponse(rawContent)
                → 尝试提取 ```json ... ``` 围栏或直接 JSON.parse
             3. 若 type === "final" → 返回 {answer, analysisSteps, scopeUsed, toolTrace}
             4. 若 type === "tool_call" → executeTool(toolName, args)
                → 工具在 cachedBundleContext 的内存数据上执行
                → 结果以 TOOL_RESULT 格式注入 messages
                → 继续循环
```

### 工具清单

| 工具                      | 实现函数                  | 返回内容                                                                                  |
| ------------------------- | ------------------------- | ----------------------------------------------------------------------------------------- |
| `get_scope_overview`      | `getScopeOverview()`      | 锅炉名、实验名、fold、split、范围类型、样本数、当前变量、时间范围、可见范围、可用变量列表 |
| `get_variable_statistics` | `getVariableStatistics()` | 指定变量 + 系列 + 范围的 min / max / mean / std / latest / sampleCount                    |
| `get_threshold_summary`   | `getThresholdSummary()`   | 按比较符（gt / gte / lt / lte）统计命中阈值条件的样本数与比例                             |
| `get_prediction_quality`  | `getPredictionQuality()`  | 配对实际/预测值的 RMSE / MAE / MAPE / Bias / 有效样本数                                   |
| `get_run_overview`        | `getRunOverview()`        | 跨全部输出变量的统计、预测质量、阈值摘要（每一变量均调用上述工具）                        |

### 范围系统

工具均接受 `scope` 参数，由 `collectScopeIndices()` 根据范围类型筛选参与计算的样本索引：
- `"split_all"` — 全部行（`rows.map((_, i) => i)`）
- `"visible_range"` — 仅 `timeMs` 落在 `visibleRange.start` 至 `visibleRange.end` 之间的行

UI 中的范围下拉选择器设置 `agentScopePreference`（`split_all` / `visible_range`），作为 system prompt 提示传递给模型。模型根据用户问题的实际措辞决定最终使用的范围。当 UI 选择 `visible_range` 时，system prompt 中会额外注入一条明确提示。

### 变量名解析

`resolveVariableField()` 支持中英文模糊匹配：先将输入和注册变量名都经 `normalizeToken()`（去空格、去括号、去"浓度"后缀、`temperature` → `temp`）处理后做精确匹配，再降级为子串包含匹配。

### 缓存

`cachedBundleContext` 以 `boilerId|runPath|fold|split` 为键缓存已加载的 run bundle。同一对话会话中后续问题复用缓存，无需重复解析 CSV。切换选择器时键变化 → 缓存失效并重新加载。

---

## 实时模拟

`/realtime` 页面的完整时序：

1. `onMounted` → `store.activateRealtimeMode()`
2. 设置 `realtime.active = true`，调用 `resetRealtimePlaybackState()`
3. `resetRealtimePlaybackState()` 停止已有定时器 → `currentIndex = 0` → `autoFollow = true` → `statsWindowSeconds = clampInteger(config.realtime.stats_window_seconds_default, min, max)` → `syncRealtimeVisibleRange()` → `selectedTimeMs = rows[0].timeMs`
4. `startRealtimePlayback()` — 清除已有定时器，若 `currentIndex >= rows.length - 1` 则直接返回；否则启动 `setInterval(advanceRealtimePlayback, playback_interval_ms)`
5. 每个 tick：`currentIndex += 1` → `selectedTimeMs = rows[currentIndex].timeMs` → 若 `autoFollow` 则 `syncRealtimeVisibleRange()` → 若到达末尾则自动停止
6. `syncRealtimeVisibleRange()` — 若 `autoFollow`，调用 `resolveRealtimeVisibleRange()` 保持最新点约在视口右侧 88% 处，窗口长 `chart_window_seconds_default` 秒
7. 图表使用 `realtimeChartSeries`（`sliceSeriesUntilIndex` 切至 `currentIndex`，`actual: []`）
8. `onBeforeUnmount` → `deactivateRealtimeMode()` → 停止定时器 → `selectedTimeMs = rows.at(-1).timeMs`

---

## 测试

使用 Vitest，测试文件位于 `tests/`：

```bash
npm run test
```

| 测试文件                       | 测试内容                                                       |
| ------------------------------ | -------------------------------------------------------------- |
| `tests/contracts.test.ts`      | config / boilers / userSettings 校验、deepMerge 行为、类型守卫 |
| `tests/metrics.test.ts`        | RMSE / MAE / MAPE / 覆盖率计算、边界情况（空数组、全 null）    |
| `tests/outputProtocol.test.ts` | 列发现正则、序列构造、分位数排序                               |
| `tests/runtime.test.ts`        | 工作区路径计算、配置文件读写与校验                             |
| `tests/timeSeries.test.ts`     | 断点 null 插入、可见范围解析、最近时间戳二分查找               |

测试直接 import 共享模块——不需要 Electron 或浏览器环境。测试不覆盖 Vue 组件或 IPC 通信。

---

## 非目标

- 模型训练与 Python 执行
- 来自传感器或数据库的实时数据采集
- 音频输入、语音识别或语音 API
- 实时 WebSocket 或服务端推送
- 身份认证、多用户、远程访问
- 原始 Excel 或专有二进制文件格式
