import { readFile } from "node:fs/promises";
import path from "node:path";

import YAML from "yaml";

import { loadRunBundle } from "./dataService.js";
import { readProjectKey } from "./keyService.js";

const DEEPSEEK_API_URL = "https://api.deepseek.com/chat/completions";
const DEEPSEEK_MODEL = "deepseek-chat";
const MAX_AGENT_STEPS = 6;
const MAX_HISTORY_MESSAGES = 8;

let cachedContextKey = "";
let cachedBundleContext: any = null;

/** Resolve the NOx threshold from the experiment config, falling back to catalog metadata. */
function getNoxThreshold(runConfig: any, bundle: any) {
  const configuredThreshold = (
    runConfig?.training?.classification?.threshold
    ?? runConfig?.evaluation?.nox_threshold
    ?? runConfig?.evaluation?.nox_threshold_mg_m3
    ?? runConfig?.evaluation?.nox_threshold_ppm
    ?? bundle.variables.ordered.find((item) => item.fieldEn === "NOx")?.threshold
    ?? 30
  );
  const threshold = Number(configuredThreshold);
  return Number.isFinite(threshold) ? threshold : 30;
}

/** Treat only finite numeric values as valid analysis inputs. */
function isFiniteNumber(value: unknown) {
  return value !== null && value !== undefined && Number.isFinite(Number(value));
}

/** Compute the arithmetic mean of a numeric array. */
function mean(values: number[]) {
  if (values.length === 0) {
    return null;
  }
  return values.reduce((total, current) => total + current, 0) / values.length;
}

/** Compute the population standard deviation of a numeric array. */
function standardDeviation(values: number[]) {
  if (values.length === 0) {
    return null;
  }
  const average = mean(values);
  return Math.sqrt(mean(values.map((value) => (value - average) ** 2)));
}

/** Normalize free-form text so variable matching can tolerate units and spaces. */
function normalizeToken(value: unknown) {
  return String(value || "")
    .toLowerCase()
    .replace(/\s+/g, "")
    .replace(/[()_%]/g, "")
    .replace(/浓度/g, "")
    .replace(/temperature/g, "temp");
}

/** Build a stable cache key for the currently selected run artifact. */
function buildContextKey(request: any) {
  return [
    request.boilerId,
    request.runPath,
    request.fold,
    request.split,
  ].join("|");
}

/** Return the visible-range indices that match the requested analysis scope. */
function collectScopeIndices(rows: any[], visibleRange: any, scope: string) {
  if (scope !== "visible_range") {
    return rows.map((_, index) => index);
  }
  const start = visibleRange?.start ?? null;
  const end = visibleRange?.end ?? null;
  return rows
    .map((row, index) => ({ row, index }))
    .filter(({ row }) => {
      if (start !== null && row.timeMs < start) {
        return false;
      }
      if (end !== null && row.timeMs > end) {
        return false;
      }
      return true;
    })
    .map(({ index }) => index);
}

/** Resolve one user-facing variable token to a concrete field in the loaded run bundle. */
function resolveVariableField(variables: any[], requestedName: unknown, currentVariable: string) {
  const candidates = variables.map((item) => ({
    fieldEn: item.fieldEn,
    fieldCn: item.fieldCn,
    fieldEnKey: normalizeToken(item.fieldEn),
    fieldCnKey: normalizeToken(item.fieldCn),
  }));

  const rawName = String(requestedName || "").trim();
  if (!rawName || rawName === "当前变量" || rawName === "当前选中变量") {
    return currentVariable;
  }

  const requestedKey = normalizeToken(rawName);
  const exactMatch = candidates.find((item) => (
    item.fieldEn === rawName ||
    item.fieldCn === rawName ||
    item.fieldEnKey === requestedKey ||
    item.fieldCnKey === requestedKey
  ));
  if (exactMatch) {
    return exactMatch.fieldEn;
  }

  const fuzzyMatch = candidates.find((item) => (
    item.fieldEnKey.includes(requestedKey) ||
    item.fieldCnKey.includes(requestedKey) ||
    requestedKey.includes(item.fieldEnKey) ||
    requestedKey.includes(item.fieldCnKey)
  ));
  if (fuzzyMatch) {
    return fuzzyMatch.fieldEn;
  }

  throw new Error(`无法识别变量 '${rawName}'。`);
}

/** Resolve the series name used by the analysis tool interface. */
function resolveSeriesKey(seriesName: unknown) {
  const normalized = String(seriesName || "actual").trim().toLowerCase();
  if (["actual", "actual_value", "real", "真实值", "实际值"].includes(normalized)) {
    return "actual";
  }
  if (["predicted", "prediction", "预测值", "预测"].includes(normalized)) {
    return "predicted";
  }
  if (["lower", "区间下界", "置信区间下界"].includes(normalized)) {
    return "lower";
  }
  if (["upper", "区间上界", "置信区间上界"].includes(normalized)) {
    return "upper";
  }
  if (["std", "standard_deviation", "标准差"].includes(normalized)) {
    return "std";
  }
  throw new Error(`不支持的数据序列类型 '${seriesName}'。`);
}

/** Collect one numeric series for the selected variable and scope. */
function collectSeriesValues(context: any, variableField: string, scope: string, seriesName: unknown) {
  const indices = collectScopeIndices(context.bundle.rows, context.visibleRange, scope);
  const series = context.bundle.variables.seriesByField[variableField];
  const key = resolveSeriesKey(seriesName);
  const values = indices
    .map((index) => series[key]?.[index] ?? null)
    .filter(isFiniteNumber)
    .map(Number);
  return { values, indices, series };
}

/** Compute max/min/mean/std/latest for one variable series. */
function getVariableStatistics(context: any, args: any = {}) {
  const scope = args.scope === "visible_range" ? "visible_range" : "split_all";
  const variableField = resolveVariableField(
    context.bundle.variables.ordered,
    args.variable,
    context.currentVariable,
  );
  const descriptor = context.bundle.variables.ordered.find((item) => item.fieldEn === variableField);
  const seriesName = args.series || "actual";
  const { values, indices, series } = collectSeriesValues(context, variableField, scope, seriesName);
  const latestIndex = indices.at(-1);
  const latestValue = latestIndex === undefined ? null : series[resolveSeriesKey(seriesName)]?.[latestIndex] ?? null;

  return {
    variable: descriptor?.fieldCn || variableField,
    variableField,
    unit: descriptor?.unit || "",
    series: resolveSeriesKey(seriesName),
    scope,
    sampleCount: values.length,
    min: values.length > 0 ? Math.min(...values) : null,
    max: values.length > 0 ? Math.max(...values) : null,
    mean: mean(values),
    std: standardDeviation(values),
    latest: isFiniteNumber(latestValue) ? Number(latestValue) : null,
    threshold: variableField === "NOx" ? context.noxThreshold : descriptor?.threshold ?? null,
  };
}

/** Count how many samples satisfy one threshold condition on a selected series. */
function getThresholdSummary(context: any, args: any = {}) {
  const scope = args.scope === "visible_range" ? "visible_range" : "split_all";
  const variableField = resolveVariableField(
    context.bundle.variables.ordered,
    args.variable,
    context.currentVariable,
  );
  const descriptor = context.bundle.variables.ordered.find((item) => item.fieldEn === variableField);
  const seriesName = args.series || "actual";
  const rawThreshold = args.threshold ?? (variableField === "NOx" ? context.noxThreshold : descriptor?.threshold);
  const threshold = Number(rawThreshold);
  if (rawThreshold === null || rawThreshold === undefined || !Number.isFinite(threshold)) {
    throw new Error(`变量 '${descriptor?.fieldCn || variableField}' 没有可用的阈值。`);
  }

  const operator = String(args.operator || "gt").trim().toLowerCase();
  const { values } = collectSeriesValues(context, variableField, scope, seriesName);
  const matchedCount = values.filter((value) => {
    if (operator === "gt") {
      return value > threshold;
    }
    if (operator === "gte") {
      return value >= threshold;
    }
    if (operator === "lt") {
      return value < threshold;
    }
    if (operator === "lte") {
      return value <= threshold;
    }
    throw new Error(`不支持的阈值比较符 '${operator}'。`);
  }).length;

  return {
    variable: descriptor?.fieldCn || variableField,
    variableField,
    unit: descriptor?.unit || "",
    series: resolveSeriesKey(seriesName),
    scope,
    operator,
    threshold,
    sampleCount: values.length,
    matchedCount,
    matchedRatio: values.length > 0 ? matchedCount / values.length : null,
    countingRule: "按采样点计数",
  };
}

/** Compute prediction quality metrics from aligned actual and predicted series. */
function getPredictionQuality(context: any, args: any = {}) {
  const scope = args.scope === "visible_range" ? "visible_range" : "split_all";
  const variableField = resolveVariableField(
    context.bundle.variables.ordered,
    args.variable,
    context.currentVariable,
  );
  const descriptor = context.bundle.variables.ordered.find((item) => item.fieldEn === variableField);
  const indices = collectScopeIndices(context.bundle.rows, context.visibleRange, scope);
  const series = context.bundle.variables.seriesByField[variableField];
  const pairs = indices
    .map((index) => ({
      actual: series.actual?.[index] ?? null,
      predicted: series.predicted?.[index] ?? null,
    }))
    .filter(({ actual, predicted }) => isFiniteNumber(actual) && isFiniteNumber(predicted))
    .map(({ actual, predicted }) => ({
      actual: Number(actual),
      predicted: Number(predicted),
    }));

  if (pairs.length === 0) {
    return {
      variable: descriptor?.fieldCn || variableField,
      variableField,
      unit: descriptor?.unit || "",
      scope,
      sampleCount: 0,
      rmse: null,
      mae: null,
      mape: null,
      bias: null,
    };
  }

  const errors = pairs.map((item) => item.predicted - item.actual);
  const absoluteErrors = errors.map((value) => Math.abs(value));
  const percentageErrors = pairs
    .filter((item) => Math.abs(item.actual) > 1e-8)
    .map((item) => Math.abs((item.predicted - item.actual) / item.actual) * 100);

  return {
    variable: descriptor?.fieldCn || variableField,
    variableField,
    unit: descriptor?.unit || "",
    scope,
    sampleCount: pairs.length,
    rmse: Math.sqrt(mean(errors.map((value) => value ** 2))),
    mae: mean(absoluteErrors),
    mape: percentageErrors.length > 0 ? mean(percentageErrors) : null,
    bias: mean(errors),
  };
}

/** Summarize the current scope across all tracked output variables. */
function getRunOverview(context: any, args: any = {}) {
  const scope = args.scope === "visible_range" ? "visible_range" : "split_all";
  return {
    scope,
    rowCount: collectScopeIndices(context.bundle.rows, context.visibleRange, scope).length,
    timeRange: getScopeOverview(context, { scope }).timeRange,
    variables: context.bundle.variables.ordered.map((descriptor) => {
      const variableField = descriptor.fieldEn;
      const stats = getVariableStatistics(context, {
        variable: variableField,
        scope,
        series: "actual",
      });
      const quality = getPredictionQuality(context, {
        variable: variableField,
        scope,
      });
      const thresholdSummary = descriptor.fieldEn === "NOx" || descriptor.threshold !== null
        ? getThresholdSummary(context, {
            variable: variableField,
            scope,
            series: "actual",
            threshold: descriptor.fieldEn === "NOx" ? context.noxThreshold : descriptor.threshold,
            operator: "gt",
          })
        : null;
      return {
        variable: descriptor.fieldCn,
        variableField,
        unit: descriptor.unit,
        stats,
        predictionQuality: quality,
        thresholdSummary,
      };
    }),
  };
}

/** Describe the active run context, available variables, and scope boundaries. */
function getScopeOverview(context: any, args: any = {}) {
  const scope = args.scope === "visible_range" ? "visible_range" : "split_all";
  const indices = collectScopeIndices(context.bundle.rows, context.visibleRange, scope);
  const firstIndex = indices[0];
  const lastIndex = indices.at(-1);
  return {
    boilerName: context.bundle.metadata.boilerName,
    runName: context.bundle.metadata.runName,
    fold: context.bundle.metadata.fold,
    split: context.bundle.metadata.split,
    scope,
    rowCount: indices.length,
    currentVariable: context.currentVariableDescriptor?.fieldCn || context.currentVariable,
    noxThreshold: context.noxThreshold,
    timeRange: {
      start: firstIndex === undefined ? null : context.bundle.rows[firstIndex]?.timestamp ?? null,
      end: lastIndex === undefined ? null : context.bundle.rows[lastIndex]?.timestamp ?? null,
    },
    visibleRange: {
      start: context.visibleRange?.start ?? null,
      end: context.visibleRange?.end ?? null,
    },
    availableVariables: context.bundle.variables.ordered.map((item) => ({
      fieldEn: item.fieldEn,
      fieldCn: item.fieldCn,
      unit: item.unit,
      threshold: item.fieldEn === "NOx" ? context.noxThreshold : item.threshold,
    })),
  };
}

const TOOL_REGISTRY = {
  get_scope_overview: {
    description: "Return boiler/run metadata and the active analysis scope boundary.",
    execute: getScopeOverview,
  },
  get_variable_statistics: {
    description: "Return min/max/mean/std/latest for one variable series.",
    execute: getVariableStatistics,
  },
  get_threshold_summary: {
    description: "Count how many samples satisfy one threshold condition.",
    execute: getThresholdSummary,
  },
  get_prediction_quality: {
    description: "Return RMSE/MAE/MAPE/bias between actual and predicted values.",
    execute: getPredictionQuality,
  },
  get_run_overview: {
    description: "Return a compact overview across all output variables.",
    execute: getRunOverview,
  },
};

/** Convert one tool result into a short human-readable trace line. */
function summarizeToolResult(toolName, result) {
  if (toolName === "get_variable_statistics") {
    return `样本数=${result.sampleCount}，最大值=${result.max}，最小值=${result.min}，均值=${result.mean}`;
  }
  if (toolName === "get_threshold_summary") {
    return `命中样本数=${result.matchedCount}，命中比例=${result.matchedRatio}`;
  }
  if (toolName === "get_prediction_quality") {
    return `RMSE=${result.rmse}，MAE=${result.mae}，MAPE=${result.mape}`;
  }
  if (toolName === "get_scope_overview") {
    return `范围=${result.scope}，样本数=${result.rowCount}，起止=${result.timeRange.start} ~ ${result.timeRange.end}`;
  }
  if (toolName === "get_run_overview") {
    return `变量数=${result.variables.length}，范围内样本数=${result.rowCount}`;
  }
  return JSON.stringify(result);
}

/** Remove markdown fences and try to parse the model response as one JSON object. */
function parseStructuredResponse(content) {
  const raw = String(content || "").trim();
  const fencedMatch = /```json\s*([\s\S]+?)```/i.exec(raw);
  const candidate = fencedMatch ? fencedMatch[1].trim() : raw;
  try {
    return JSON.parse(candidate);
  } catch {
    const firstBrace = candidate.indexOf("{");
    const lastBrace = candidate.lastIndexOf("}");
    if (firstBrace >= 0 && lastBrace > firstBrace) {
      return JSON.parse(candidate.slice(firstBrace, lastBrace + 1));
    }
    throw new Error("LLM did not return a valid JSON object.");
  }
}

/** Read the run's saved forecasting config so the agent can use the same NOx threshold. */
async function readRunConfig(runPath) {
  const content = await readFile(path.join(runPath, "config.yml"), "utf-8");
  return YAML.parse(content) || {};
}

/** Reuse the most recent loaded run bundle to avoid repeated CSV parsing in a chat session. */
async function getAnalysisContext(workspaceDir, request, logger) {
  const contextKey = buildContextKey(request);
  if (cachedContextKey !== contextKey || !cachedBundleContext) {
    const bundle = await loadRunBundle(workspaceDir, request, logger) as any;
    const runConfig = await readRunConfig(request.runPath);
    const noxThreshold = getNoxThreshold(runConfig, bundle);

    cachedContextKey = contextKey;
    cachedBundleContext = {
      bundle,
      runConfig,
      noxThreshold,
    };
  }

  const currentVariable = request.currentVariable || cachedBundleContext.bundle.variables.ordered[0]?.fieldEn || "";
  const currentVariableDescriptor = cachedBundleContext.bundle.variables.ordered.find((item) => item.fieldEn === currentVariable)
    || cachedBundleContext.bundle.variables.ordered[0]
    || null;

  return {
    bundle: cachedBundleContext.bundle,
    runConfig: cachedBundleContext.runConfig,
    currentVariable: currentVariableDescriptor?.fieldEn || currentVariable,
    currentVariableDescriptor,
    visibleRange: request.visibleRange || { start: null, end: null },
    scopePreference: request.scopePreference === "visible_range" ? "visible_range" : "split_all",
    noxThreshold: cachedBundleContext.noxThreshold,
  };
}

/** Trim conversation history to plain text turns that can be sent back to the LLM. */
function sanitizeConversation(history) {
  const normalized = Array.isArray(history) ? history : [];
  return normalized
    .filter((item) => item && (item.role === "user" || item.role === "assistant"))
    .slice(-MAX_HISTORY_MESSAGES)
    .map((item) => ({
      role: item.role,
      content: String(item.content || ""),
    }));
}

/** Build the system prompt that constrains the agent to the local TypeScript tool set. */
function buildSystemPrompt(context) {
  const availableTools = Object.entries(TOOL_REGISTRY).map(([name, item]) => ({
    name,
    description: item.description,
  }));
  const currentScope = getScopeOverview(context, { scope: context.scopePreference });
  return [
    "你是一个用于锅炉烟气数据分析的中文 AI agent。",
    "你只能基于提供的上下文和工具结果回答，不能编造数值。",
    "默认统计范围是当前 split 的全部数据（scope=split_all）。",
    "只有当用户明确提到“当前可见时间段、当前图表范围、当前窗口、当前缩放范围”等含义，或者 UI 明确要求 visible_range 时，才使用 scope=visible_range。",
    "统计时长一律按采样点数量计数，而不是按连续时间差计时。",
    "如果用户没有明确指定变量，请优先使用当前选中变量。",
    "环保监测阈值优先使用当前实验 config.yml 中的 training.classification.threshold，单位与预测数据一致。",
    "你必须先通过工具获取数值，再给出结论。",
    "最终回答语言固定为中文，并且要给出可解释的分析步骤。",
    "你的输出必须是 JSON，且只能是以下两种形态之一：",
    '{"type":"tool_call","tool":"工具名","arguments":{"scope":"split_all 或 visible_range"},"reason":"为什么调用这个工具"}',
    '{"type":"final","answer":"最终中文回答","analysis_steps":["步骤1","步骤2"],"scope_used":"split_all 或 visible_range"}',
    `当前上下文摘要：${JSON.stringify(currentScope, null, 2)}`,
    `可用工具：${JSON.stringify(availableTools, null, 2)}`,
  ].join("\n");
}

/** Call DeepSeek through its OpenAI-compatible chat completion endpoint. */
async function callDeepSeek(messages, workspaceDir) {
  const apiKey = await readProjectKey(workspaceDir, "DEEPSEEK_API_KEY");
  const response = await fetch(DEEPSEEK_API_URL, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${apiKey}`,
    },
    body: JSON.stringify({
      model: DEEPSEEK_MODEL,
      temperature: 0.1,
      messages,
    }),
    signal: AbortSignal.timeout(60000),
  });

  if (!response.ok) {
    const detail = await response.text();
    throw new Error(`DeepSeek 接口请求失败（${response.status}）：${detail}`);
  }

  const payload = await response.json();
  return payload?.choices?.[0]?.message?.content || "";
}

/** Execute one named tool and return both the raw result and a short trace summary. */
function executeTool(context, toolName, args) {
  const tool = TOOL_REGISTRY[toolName];
  if (!tool) {
    throw new Error(`不支持的工具 '${toolName}'。`);
  }
  const result = tool.execute(context, args || {});
  return {
    result,
    summary: summarizeToolResult(toolName, result),
  };
}

/**
 * Run the agent loop for one user question.
 * The loop alternates between LLM planning and local JS tool execution until
 * the model emits a final answer or the step limit is reached.
 */
export async function runAnalysisAgent(workspaceDir, request, logger) {
  const context = await getAnalysisContext(workspaceDir, request, logger);
  const history = sanitizeConversation(request.messages);
  const messages = [
    { role: "system", content: buildSystemPrompt(context) },
    ...history,
    { role: "user", content: String(request.question || "") },
  ];
  const toolTrace = [];

  // Respect the explicit UI scope preference by nudging the model through one
  // extra system reminder before the iterative planning loop begins.
  if (context.scopePreference === "visible_range") {
    messages.push({
      role: "system",
      content: "本次分析由 UI 明确指定为当前可见时间段，请优先使用 scope=visible_range。",
    });
  }

  for (let stepIndex = 0; stepIndex < MAX_AGENT_STEPS; stepIndex += 1) {
    const rawContent = await callDeepSeek(messages, workspaceDir);
    const payload = parseStructuredResponse(rawContent);

    if (payload.type === "final") {
      return {
        answer: String(payload.answer || ""),
        analysisSteps: Array.isArray(payload.analysis_steps) ? payload.analysis_steps.map(String) : [],
        scopeUsed: payload.scope_used === "visible_range" ? "visible_range" : "split_all",
        toolTrace,
      };
    }

    if (payload.type !== "tool_call") {
      throw new Error("LLM 返回了无法识别的响应类型。");
    }

    const toolName = String(payload.tool || "");
    const { result, summary } = executeTool(context, toolName, payload.arguments || {});
    toolTrace.push({
      step: toolTrace.length + 1,
      tool: toolName,
      reason: String(payload.reason || ""),
      arguments: payload.arguments || {},
      summary,
    });

    await logger.info("Agent executed tool.", {
      tool: toolName,
      arguments: payload.arguments || {},
      summary,
    });

    messages.push({ role: "assistant", content: JSON.stringify(payload, null, 2) });
    messages.push({
      role: "user",
      content: [
        `TOOL_RESULT ${toolName}`,
        JSON.stringify(result, null, 2),
        "继续分析。如果信息已经足够，请返回 final。",
      ].join("\n"),
    });
  }

  throw new Error("Agent 在允许的工具调用步数内未能完成分析。");
}
