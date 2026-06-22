/**
 * Helpers for parsing gas_forecasting prediction artifacts.
 */

const SERIES_SUFFIX_PATTERN = /^(.*)_(true|pred|std)$/;
const QUANTILE_PATTERN = /^(.*)_q(.+)$/;

export interface QuantileColumnSpec {
  label: string;
  value: number | null;
  column: string;
}

export interface SeriesColumnSpec {
  fieldName: string;
  actual?: string;
  predicted?: string;
  std?: string;
  quantiles: QuantileColumnSpec[];
}

export interface TimeRow {
  timestamp: string;
  timeMs: number;
  segmentId: unknown;
  sampleIndex: number | null;
}

export interface FieldSeries {
  actual: Array<number | null>;
  predicted: Array<number | null>;
  lower: Array<number | null>;
  upper: Array<number | null>;
  std: Array<number | null>;
  quantiles: Record<string, Array<number | null>>;
  quantileLabels: string[];
  intervalQuantiles: { lower: string | null; upper: string | null };
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

export function toNullableNumber(value: unknown): number | null {
  if (value === null || value === undefined || value === "") {
    return null;
  }
  const numeric = Number(value);
  return Number.isFinite(numeric) ? numeric : null;
}

export function normalizeMetricsRows(rows: Array<Record<string, unknown>>) {
  return rows.map((row) => {
    const normalized: Record<string, unknown> = {};
    for (const [key, value] of Object.entries(row)) {
      const numeric = Number(value);
      normalized[key] = Number.isFinite(numeric) && value !== "" ? numeric : value;
    }
    return normalized;
  });
}

export function parseMetricsSummaryRows(rows: Array<Record<string, unknown>>) {
  return normalizeMetricsRows(rows);
}

function quantileLabelToNumber(label: string): number | null {
  const numeric = Number(label.replace(/_/g, "."));
  return Number.isFinite(numeric) ? numeric : null;
}

function sortQuantiles(left: { label: string; value: number | null }, right: { label: string; value: number | null }) {
  if (!isFiniteNumber(left.value) || !isFiniteNumber(right.value)) {
    return left.label.localeCompare(right.label);
  }
  return left.value - right.value;
}

export function discoverSeriesColumns(headers: string[]): SeriesColumnSpec[] {
  const registry = new Map<string, SeriesColumnSpec>();

  for (const header of headers) {
    if (header === "time" || header === "sample_index" || header === "segmentId") {
      continue;
    }

    const suffixMatch = SERIES_SUFFIX_PATTERN.exec(header);
    if (suffixMatch) {
      const [, fieldName, suffix] = suffixMatch;
      if (!registry.has(fieldName)) {
        registry.set(fieldName, { fieldName, quantiles: [] });
      }
      const spec = registry.get(fieldName);
      if (spec) {
        if (suffix === "true") {
          spec.actual = header;
        } else if (suffix === "pred") {
          spec.predicted = header;
        } else {
          spec.std = header;
        }
      }
      continue;
    }

    const quantileMatch = QUANTILE_PATTERN.exec(header);
    if (quantileMatch) {
      const [, fieldName, quantileLabel] = quantileMatch;
      if (!registry.has(fieldName)) {
        registry.set(fieldName, { fieldName, quantiles: [] });
      }
      const spec = registry.get(fieldName);
      if (spec && Array.isArray(spec.quantiles)) {
        spec.quantiles.push({
          label: quantileLabel,
          value: quantileLabelToNumber(quantileLabel),
          column: header,
        });
      }
    }
  }

  return Array.from(registry.values()).map((spec) => ({
    ...spec,
    quantiles: [...(spec.quantiles as Array<{ label: string; value: number | null; column: string }>)].sort(sortQuantiles),
  }));
}

function resolvePrimaryInterval(quantiles: QuantileColumnSpec[]) {
  const numericQuantiles = quantiles.filter((item) => isFiniteNumber(item.value));
  const desiredPairs = [
    [0.25, 0.75],
    [0.05, 0.95],
    [0.005, 0.995],
  ];
  for (const [lower, upper] of desiredPairs) {
    const lowerSpec = numericQuantiles.find((item) => item.value === lower);
    const upperSpec = numericQuantiles.find((item) => item.value === upper);
    if (lowerSpec && upperSpec) {
      return { lower: lowerSpec.column, upper: upperSpec.column };
    }
  }
  return { lower: null, upper: null };
}

export function buildRunSeries(rows: Array<Record<string, unknown>>, columnSpecs: SeriesColumnSpec[]) {
  const timeRows: TimeRow[] = [];
  const seriesByField: Record<string, FieldSeries> = {};

  for (const spec of columnSpecs) {
    const fieldName = spec.fieldName;
    const quantiles = spec.quantiles;
    const interval = resolvePrimaryInterval(quantiles);
    seriesByField[fieldName] = {
      actual: [],
      predicted: [],
      lower: [],
      upper: [],
      std: [],
      quantiles: Object.fromEntries(quantiles.map((item) => [item.label, [] as Array<number | null>])),
      quantileLabels: quantiles.map((item) => item.label),
      intervalQuantiles: interval,
    };
  }

  for (const row of rows) {
    const timestamp = String(row.time || "");
    const timeMs = Date.parse(timestamp);
    if (!Number.isFinite(timeMs)) {
      continue;
    }
    timeRows.push({
      timestamp,
      timeMs,
      segmentId: row.segmentId,
      sampleIndex: toNullableNumber(row.sample_index),
    });

    for (const spec of columnSpecs) {
      const fieldName = spec.fieldName;
      const target = seriesByField[fieldName];
      const quantiles = spec.quantiles;
      const interval = resolvePrimaryInterval(quantiles);
      target.actual.push(spec.actual ? toNullableNumber(row[String(spec.actual)]) : null);
      target.predicted.push(spec.predicted ? toNullableNumber(row[String(spec.predicted)]) : null);
      target.lower.push(interval.lower ? toNullableNumber(row[interval.lower]) : null);
      target.upper.push(interval.upper ? toNullableNumber(row[interval.upper]) : null);
      target.std.push(spec.std ? toNullableNumber(row[String(spec.std)]) : null);
      for (const quantileSpec of quantiles) {
        target.quantiles[quantileSpec.label].push(toNullableNumber(row[quantileSpec.column]));
      }
    }
  }

  return { rows: timeRows, seriesByField };
}

export function splitMetricRowByVariable(
  metricRows: Array<Record<string, unknown>>,
  split: string,
  targetVariables: string[],
  fold: string | number = "mean",
) {
  const result: Record<string, unknown> = {};
  for (const variable of targetVariables) {
    const prefix = "{}_{}_".replace("{}", split).replace("{}", variable);
    result[variable] = {
      rmse: toNullableNumber(metricRows.find((row) => row.fold === "{}rmse".replace("{}", prefix))?.[String(fold)]),
      mae: toNullableNumber(metricRows.find((row) => row.fold === "{}mae".replace("{}", prefix))?.[String(fold)]),
      mape: toNullableNumber(metricRows.find((row) => row.fold === "{}mape".replace("{}", prefix))?.[String(fold)]),
      bias: toNullableNumber(metricRows.find((row) => row.fold === "{}bias".replace("{}", prefix))?.[String(fold)]),
    };
  }
  return result;
}

export function detectPredictionMode(config: Record<string, unknown>, foldSummary: Record<string, unknown>) {
  const activeExtension = String(foldSummary.active_extension || "");
  if (activeExtension) {
    return activeExtension;
  }

  const extensions = config.extensions as Record<string, { enabled?: boolean }> | undefined;
  for (const name of ["quantile_regression", "bayesian_uncertainty", "ensemble_uncertainty"]) {
    if (extensions?.[name]?.enabled === true) {
      return name;
    }
  }
  return String(foldSummary.prediction_mode || "deterministic");
}
