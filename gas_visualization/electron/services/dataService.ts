import { access, readdir, readFile } from "node:fs/promises";
import path from "node:path";

import Papa from "papaparse";
import YAML from "yaml";

import { validateRunBundle, validateRunSummary } from "../../shared/contracts.js";
import {
  buildRunSeries,
  detectPredictionMode,
  discoverSeriesColumns,
  type SeriesColumnSpec,
  normalizeMetricsRows,
  splitMetricRowByVariable,
  toNullableNumber,
} from "../../shared/outputProtocol.js";
import { getVariableMetadata } from "../../shared/variableCatalog.js";
import { readBoilers, readConfig, resolveWorkspacePath } from "./runtime.js";

async function exists(targetPath: string) {
  return access(targetPath).then(() => true).catch(() => false);
}

function parseCsv(text: string) {
  const result = Papa.parse<Record<string, unknown>>(text, {
    header: true,
    skipEmptyLines: true,
  });
  if (result.errors.length > 0) {
    throw new Error(result.errors.map((item) => item.message).join("; "));
  }
  return result.data;
}

async function readJsonFile(filePath: string) {
  const content = await readFile(filePath, "utf-8");
  return JSON.parse(content);
}

async function readYamlFile(filePath: string) {
  const content = await readFile(filePath, "utf-8");
  return YAML.parse(content) || {};
}

async function readCsvFile(filePath: string) {
  const content = await readFile(filePath, "utf-8");
  return parseCsv(content);
}

async function listRunDirectories(rootDir: string) {
  const entries = await readdir(rootDir, { withFileTypes: true });
  return entries
    .filter((entry) => entry.isDirectory())
    .map((entry) => path.join(rootDir, entry.name));
}

async function listFoldDirectories(runDir: string) {
  const entries = await readdir(runDir, { withFileTypes: true });
  return entries
    .filter((entry) => entry.isDirectory() && /^fold_\d+$/.test(entry.name))
    .map((entry) => entry.name)
    .sort((left, right) => Number(left.replace("fold_", "")) - Number(right.replace("fold_", "")));
}

async function listSegmentFiles(splitDir: string) {
  const entries = await readdir(splitDir, { withFileTypes: true });
  return entries
    .filter((entry) => entry.isFile() && /^segment_\d+\.csv$/.test(entry.name))
    .map((entry) => entry.name)
    .sort((left, right) => Number(left.match(/\d+/)?.[0] || 0) - Number(right.match(/\d+/)?.[0] || 0));
}

async function inferAvailableSplits(foldDir: string) {
  const splitNames = [];
  for (const split of ["train", "test"]) {
    const splitDir = path.join(foldDir, "{}_predictions".replace("{}", split));
    if ((await exists(splitDir)) && (await listSegmentFiles(splitDir)).length > 0) {
      splitNames.push(split);
    }
  }
  return splitNames;
}

function resolveTargetVariables(config: Record<string, unknown>, columnSpecs: SeriesColumnSpec[]) {
  const training = config.training as Record<string, unknown> | undefined;
  const regression = training?.regression as Record<string, unknown> | undefined;
  const classification = training?.classification as Record<string, unknown> | undefined;
  const configuredTargets = Array.isArray(regression?.target_var_names)
    ? regression.target_var_names.map(String)
    : [];
  if (configuredTargets.length > 0) {
    return configuredTargets;
  }
  if (typeof classification?.target_var_name === "string" && classification.target_var_name) {
    return [classification.target_var_name];
  }
  return columnSpecs.map((item) => String(item.fieldName));
}

function buildVariableDescriptors(targetVariables: string[], columnSpecs: SeriesColumnSpec[]) {
  const specMap = new Map(columnSpecs.map((item) => [String(item.fieldName), item]));
  return targetVariables.map((fieldName) => {
    const spec = (specMap.get(fieldName) || { fieldName, quantiles: [] }) as SeriesColumnSpec;
    const quantiles = Array.isArray(spec.quantiles) ? spec.quantiles : [];
    const meta = getVariableMetadata(fieldName);
    const hasPrimaryInterval = (
      (quantiles.some((item) => item.label === "0_25") && quantiles.some((item) => item.label === "0_75")) ||
      (quantiles.some((item) => item.label === "0_05") && quantiles.some((item) => item.label === "0_95")) ||
      (quantiles.some((item) => item.label === "0_005") && quantiles.some((item) => item.label === "0_995"))
    );
    return {
      ...meta,
      hasActual: Boolean(spec.actual),
      hasPredicted: Boolean(spec.predicted),
      hasInterval: hasPrimaryInterval || (Boolean(spec.predicted) && Boolean(spec.std)),
      hasStd: Boolean(spec.std),
      quantiles: quantiles.map((item) => item.label),
    };
  });
}

function buildAggregateMetrics(metricRows: Array<Record<string, unknown>>, split: string, targetVariables: string[]) {
  const aggregate: Record<string, number | null> = {};
  for (const metricName of ["rmse", "mae", "mape", "bias"]) {
    const values = targetVariables
      .map((variable) => metricRows.find((row) => row.fold === "{}_{}_{}".replace("{}", split).replace("{}", variable).replace("{}", metricName))?.mean)
      .map(toNullableNumber)
      .filter((value): value is number => value !== null);
    aggregate["{}_mean_{}".replace("{}", split).replace("{}", metricName)] = values.length > 0
      ? values.reduce((total, current) => total + current, 0) / values.length
      : null;
  }
  return aggregate;
}

function buildFoldMetricRow(foldSummary: Record<string, unknown>, split: string, targetVariables: string[]) {
  const source = foldSummary["{}_metrics".replace("{}", split)] as Record<string, unknown> | undefined;
  const row: Record<string, unknown> = { fold: foldSummary.fold };
  for (const variable of targetVariables) {
    for (const metricName of ["rmse", "mae", "mape", "bias"]) {
      row["{}_{}_{}".replace("{}", split).replace("{}", variable).replace("{}", metricName)] = source?.["{}_{}".replace("{}", variable).replace("{}", metricName)];
    }
  }
  return row;
}

function buildSummaryMetrics(metricRows: Array<Record<string, unknown>>, foldSummary: Record<string, unknown>, split: string, foldNumber: number, targetVariables: string[]) {
  const currentFold = buildFoldMetricRow(foldSummary, split, targetVariables);
  return {
    aggregate: buildAggregateMetrics(metricRows, split, targetVariables),
    spread: {},
    currentFold,
    split: { name: split, foldNumber },
    perVariable: splitMetricRowByVariable(metricRows, split, targetVariables),
  };
}

async function readPredictionRows(foldDir: string, split: string) {
  const splitDir = path.join(foldDir, "{}_predictions".replace("{}", split));
  const files = await listSegmentFiles(splitDir);
  const rows = [];
  for (const fileName of files) {
    const segmentId = path.basename(fileName, ".csv");
    const segmentRows = await readCsvFile(path.join(splitDir, fileName));
    for (const row of segmentRows) {
      rows.push({ ...row, segmentId });
    }
  }
  return rows;
}

export async function scanRuns(workspaceDir: string, logger: { warn: (message: string, context?: unknown) => Promise<void> }) {
  const config = await readConfig(workspaceDir);
  const boilers = await readBoilers(workspaceDir);
  const summaries = [];

  for (const boiler of boilers.boilers) {
    for (const relativeDir of boiler.output_dirs) {
      const absoluteDir = resolveWorkspacePath(workspaceDir, relativeDir);
      try {
        const runDirectories = await listRunDirectories(absoluteDir);
        for (const runDir of runDirectories) {
          const foldDirectories = await listFoldDirectories(runDir);
          if (foldDirectories.length === 0) {
            continue;
          }

          const configPath = path.join(runDir, "config.yml");
          const metricsSummaryPath = path.join(runDir, "metrics_summary.csv");
          const firstFoldDir = path.join(runDir, foldDirectories[0]);
          const firstFoldSummaryPath = path.join(firstFoldDir, "fold_summary.json");
          if (!(await exists(configPath)) || !(await exists(metricsSummaryPath)) || !(await exists(firstFoldSummaryPath))) {
            continue;
          }

          const [runConfig, foldSummary, availableSplits] = await Promise.all([
            readYamlFile(configPath),
            readJsonFile(firstFoldSummaryPath),
            inferAvailableSplits(firstFoldDir),
          ]);
          if (availableSplits.length === 0) {
            continue;
          }

          const targetVariables = Array.isArray(runConfig?.training?.regression?.target_var_names)
            ? runConfig.training.regression.target_var_names.map(String)
            : typeof runConfig?.training?.classification?.target_var_name === "string"
              ? [runConfig.training.classification.target_var_name]
              : [];
          summaries.push(validateRunSummary({
            boilerId: boiler.boiler_id,
            boilerName: boiler.boiler_name,
            runName: path.basename(runDir),
            runPath: runDir,
            modelName: String(foldSummary.model_name || runConfig?.model?.name || "unknown"),
            predictionMode: String(foldSummary.prediction_mode || "deterministic"),
            activeExtension: detectPredictionMode(runConfig, foldSummary),
            availableFolds: foldDirectories.map((item) => item.replace("fold_", "")),
            availableSplits,
            targetVariables,
            defaultSplit: config.data.default_split,
          }));
        }
      } catch (error) {
        await logger.warn("Failed to scan output directory.", {
          boilerId: boiler.boiler_id,
          outputDir: absoluteDir,
          error: String(error),
        });
      }
    }
  }

  return summaries.sort((left, right) => String(right.runName).localeCompare(String(left.runName)));
}

export async function loadRunBundle(
  workspaceDir: string,
  request: { boilerId: string; runPath: string; fold: number | string; split: string },
  logger: { info: (message: string, context?: unknown) => Promise<void> },
) {
  const config = await readConfig(workspaceDir);
  const boilers = await readBoilers(workspaceDir);
  const boiler = boilers.boilers.find((item) => item.boiler_id === request.boilerId) || boilers.boilers[0];
  const runDir = request.runPath;
  const foldNumber = Number(request.fold);
  const splitName = request.split === "train" ? "train" : "test";
  const foldDir = path.join(runDir, "fold_{}".replace("{}", String(foldNumber)));

  const [runConfig, metricsSummaryRows, foldSummary, predictionRows] = await Promise.all([
    readYamlFile(path.join(runDir, "config.yml")),
    readCsvFile(path.join(runDir, "metrics_summary.csv")),
    readJsonFile(path.join(foldDir, "fold_summary.json")),
    readPredictionRows(foldDir, splitName),
  ]);

  const headers = Object.keys(predictionRows[0] || {});
  const columnSpecs = discoverSeriesColumns(headers);
  const targetVariables = resolveTargetVariables(runConfig, columnSpecs);
  const orderedColumnSpecs = targetVariables
    .map((fieldName) => columnSpecs.find((item) => item.fieldName === fieldName))
    .filter(Boolean);
  const { rows, seriesByField } = buildRunSeries(predictionRows, orderedColumnSpecs);
  const normalizedMetricsSummary = normalizeMetricsRows(metricsSummaryRows);
  const variableDescriptors = buildVariableDescriptors(targetVariables, orderedColumnSpecs);
  const timeRange = rows.length > 0
    ? {
        start: rows[0].timestamp,
        end: rows[rows.length - 1].timestamp,
      }
    : {
        start: null,
        end: null,
      };

  const runBundle = {
    metadata: {
      boilerId: request.boilerId,
      boilerName: boiler?.boiler_name || request.boilerId,
      runName: path.basename(runDir),
      runPath: runDir,
      fold: foldNumber,
      split: splitName,
      modelName: String(foldSummary.model_name || runConfig?.model?.name || "unknown"),
      predictionMode: String(foldSummary.prediction_mode || "deterministic"),
      activeExtension: detectPredictionMode(runConfig, foldSummary),
      uncertaintyMethod: detectPredictionMode(runConfig, foldSummary),
      rowCount: rows.length,
      segmentCount: new Set(rows.map((row) => row.segmentId)).size,
      timeRange,
      configGapBreakSeconds: Number(config.data.gap_break_seconds),
    },
    variables: {
      ordered: variableDescriptors,
      seriesByField,
    },
    rows,
    summaryMetrics: buildSummaryMetrics(normalizedMetricsSummary, foldSummary, splitName, foldNumber, targetVariables),
    fitSummary: foldSummary.trainer_summary || {},
    foldSummary,
    runConfig,
  };

  await logger.info("Loaded run bundle.", {
    runPath: runDir,
    fold: foldNumber,
    split: splitName,
    rowCount: rows.length,
  });

  return validateRunBundle(runBundle);
}
