/**
 * Shared data contracts and runtime validators.
 */

export const DEFAULT_APP_CONFIG = {
  app: {
    name: "烟气数据可视化平台",
    default_page: "dashboard",
  },
  data: {
    root_dir: "../outputs",
    gap_break_seconds: 30,
    days_per_chunk: 5,
    default_split: "test",
  },
  ui: {
    layout_ratio: [280, 1, 360],
    default_show_actual: true,
    default_show_predicted: true,
    default_show_threshold: true,
    default_show_interval: true,
    default_show_quantiles: false,
    default_show_std: false,
    theme: "green-light",
  },
  realtime: {
    playback_interval_ms: 1000,
    stats_window_seconds_default: 60,
    stats_window_seconds_min: 5,
    stats_window_seconds_max: 600,
    chart_window_seconds_default: 300,
  },
  defaults: {
    boiler_id: "boiler_01",
    run_name: "",
    fold: 1,
    variable: "NOx",
  },
  paths: {
    logs_dir: "./logs",
    progress_file: "./PROGRESS.md",
    project_file: "./PROJECT.md",
  },
};

export const DEFAULT_BOILERS_CONFIG = {
  boilers: [
    {
      boiler_id: "boiler_01",
      boiler_name: "1号锅炉",
      output_dirs: ["../outputs"],
    },
  ],
};

export const DEFAULT_USER_SETTINGS = {
  selection: {
    boilerId: "boiler_01",
    runPath: "",
    fold: 1,
    split: "test",
    variable: "NOx",
  },
  visibleRange: {
    start: null,
    end: null,
  },
  chart: {
    showActual: true,
    showPredicted: true,
    showThreshold: true,
    showInterval: true,
    showQuantiles: false,
    showStd: false,
  },
};

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function deepMerge(base: unknown, value: unknown): unknown {
  if (Array.isArray(base)) {
    return value === undefined ? base : value;
  }
  if (!isPlainObject(base)) {
    return value === undefined ? base : value;
  }

  const merged: Record<string, unknown> = { ...base };
  for (const [key, baseValue] of Object.entries(base)) {
    merged[key] = deepMerge(baseValue, isPlainObject(value) ? value[key] : undefined);
  }
  if (isPlainObject(value)) {
    for (const [key, inputValue] of Object.entries(value)) {
      if (!(key in merged)) {
        merged[key] = inputValue;
      }
    }
  }
  return merged;
}

function assertPlainObject(value: unknown, name: string): asserts value is Record<string, unknown> {
  if (!isPlainObject(value)) {
    throw new Error("{} must be an object.".replace("{}", name));
  }
}

function assertNumber(value: unknown, name: string): asserts value is number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new Error("{} must be a finite number.".replace("{}", name));
  }
}

function assertPositiveNumber(value: unknown, name: string): asserts value is number {
  assertNumber(value, name);
  if (value <= 0) {
    throw new Error("{} must be positive.".replace("{}", name));
  }
}

function assertString(value: unknown, name: string): asserts value is string {
  if (typeof value !== "string") {
    throw new Error("{} must be a string.".replace("{}", name));
  }
}

function assertBoolean(value: unknown, name: string): asserts value is boolean {
  if (typeof value !== "boolean") {
    throw new Error("{} must be a boolean.".replace("{}", name));
  }
}

function assertStringArray(value: unknown, name: string): asserts value is string[] {
  if (!Array.isArray(value) || value.some((item) => typeof item !== "string")) {
    throw new Error("{} must be an array of strings.".replace("{}", name));
  }
}

function validateChartConfig(chart: Record<string, unknown>) {
  for (const key of ["showActual", "showPredicted", "showThreshold", "showInterval", "showQuantiles", "showStd"]) {
    assertBoolean(chart[key], "chart.{}".replace("{}", key));
  }
}

export function validateAppConfig(value: unknown) {
  const merged = deepMerge(DEFAULT_APP_CONFIG, value) as typeof DEFAULT_APP_CONFIG;
  assertPlainObject(merged.app, "app");
  assertString(merged.app.name, "app.name");
  assertString(merged.app.default_page, "app.default_page");

  assertPlainObject(merged.data, "data");
  assertString(merged.data.root_dir, "data.root_dir");
  assertPositiveNumber(merged.data.gap_break_seconds, "data.gap_break_seconds");
  assertPositiveNumber(merged.data.days_per_chunk, "data.days_per_chunk");
  if (merged.data.default_split !== "train" && merged.data.default_split !== "test") {
    throw new Error("data.default_split must be 'train' or 'test'.");
  }

  assertPlainObject(merged.ui, "ui");
  assertBoolean(merged.ui.default_show_actual, "ui.default_show_actual");
  assertBoolean(merged.ui.default_show_predicted, "ui.default_show_predicted");
  assertBoolean(merged.ui.default_show_threshold, "ui.default_show_threshold");
  assertBoolean(merged.ui.default_show_interval, "ui.default_show_interval");
  assertBoolean(merged.ui.default_show_quantiles, "ui.default_show_quantiles");
  assertBoolean(merged.ui.default_show_std, "ui.default_show_std");
  assertString(merged.ui.theme, "ui.theme");

  assertPlainObject(merged.realtime, "realtime");
  assertPositiveNumber(merged.realtime.playback_interval_ms, "realtime.playback_interval_ms");
  assertPositiveNumber(merged.realtime.stats_window_seconds_default, "realtime.stats_window_seconds_default");
  assertPositiveNumber(merged.realtime.stats_window_seconds_min, "realtime.stats_window_seconds_min");
  assertPositiveNumber(merged.realtime.stats_window_seconds_max, "realtime.stats_window_seconds_max");
  assertPositiveNumber(merged.realtime.chart_window_seconds_default, "realtime.chart_window_seconds_default");
  if (merged.realtime.stats_window_seconds_max < merged.realtime.stats_window_seconds_min) {
    throw new Error("realtime.stats_window_seconds_max must be greater than or equal to realtime.stats_window_seconds_min.");
  }

  assertPlainObject(merged.defaults, "defaults");
  assertString(merged.defaults.boiler_id, "defaults.boiler_id");
  assertString(merged.defaults.run_name, "defaults.run_name");
  assertPositiveNumber(merged.defaults.fold, "defaults.fold");
  assertString(merged.defaults.variable, "defaults.variable");

  if (isPlainObject(value) && "voice" in value) {
    throw new Error("voice config is not supported.");
  }
  if ("voice" in merged) {
    throw new Error("voice config is not supported.");
  }

  return merged;
}

export function validateBoilersConfig(value: unknown) {
  const merged = deepMerge(DEFAULT_BOILERS_CONFIG, value) as typeof DEFAULT_BOILERS_CONFIG;
  if (!Array.isArray(merged.boilers) || merged.boilers.length === 0) {
    throw new Error("boilers must contain at least one boiler.");
  }

  for (const [index, boiler] of merged.boilers.entries()) {
    assertPlainObject(boiler, "boilers[{}]".replace("{}", String(index)));
    assertString(boiler.boiler_id, "boilers[{}].boiler_id".replace("{}", String(index)));
    assertString(boiler.boiler_name, "boilers[{}].boiler_name".replace("{}", String(index)));
    assertStringArray(boiler.output_dirs, "boilers[{}].output_dirs".replace("{}", String(index)));
    if (boiler.output_dirs.length === 0) {
      throw new Error("boilers[{}].output_dirs must not be empty.".replace("{}", String(index)));
    }
  }
  return merged;
}

export function validateUserSettings(value: unknown) {
  const merged = deepMerge(DEFAULT_USER_SETTINGS, value) as typeof DEFAULT_USER_SETTINGS;
  assertPlainObject(merged.selection, "selection");
  assertString(merged.selection.boilerId, "selection.boilerId");
  assertString(merged.selection.runPath, "selection.runPath");
  assertPositiveNumber(merged.selection.fold, "selection.fold");
  if (merged.selection.split !== "train" && merged.selection.split !== "test") {
    throw new Error("selection.split must be 'train' or 'test'.");
  }
  assertString(merged.selection.variable, "selection.variable");

  assertPlainObject(merged.visibleRange, "visibleRange");
  if (merged.visibleRange.start !== null) {
    assertNumber(merged.visibleRange.start, "visibleRange.start");
  }
  if (merged.visibleRange.end !== null) {
    assertNumber(merged.visibleRange.end, "visibleRange.end");
  }

  assertPlainObject(merged.chart, "chart");
  validateChartConfig(merged.chart);
  return merged;
}

export function validateRunSummary(value: unknown) {
  assertPlainObject(value, "RunSummary");
  assertString(value.boilerId, "RunSummary.boilerId");
  assertString(value.boilerName, "RunSummary.boilerName");
  assertString(value.runName, "RunSummary.runName");
  assertString(value.runPath, "RunSummary.runPath");
  assertString(value.modelName, "RunSummary.modelName");
  assertString(value.predictionMode, "RunSummary.predictionMode");
  assertString(value.activeExtension, "RunSummary.activeExtension");
  assertStringArray(value.availableFolds, "RunSummary.availableFolds");
  assertStringArray(value.availableSplits, "RunSummary.availableSplits");
  assertStringArray(value.targetVariables, "RunSummary.targetVariables");
  return value;
}

export function validateRunBundle(value: unknown) {
  assertPlainObject(value, "RunBundle");
  assertPlainObject(value.metadata, "RunBundle.metadata");
  assertPlainObject(value.variables, "RunBundle.variables");
  if (!Array.isArray(value.rows)) {
    throw new Error("RunBundle.rows must be an array.");
  }
  assertPlainObject(value.summaryMetrics, "RunBundle.summaryMetrics");
  return value;
}
