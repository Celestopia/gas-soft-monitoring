/**
 * Visible-range metric helpers.
 */

/** Treat only finite numeric values as valid metric inputs. */
function isUsableNumber(value) {
  return value !== null && value !== undefined && Number.isFinite(Number(value));
}

/** Compute the arithmetic mean for a numeric array. */
function mean(values) {
  if (values.length === 0) {
    return null;
  }
  return values.reduce((total, current) => total + current, 0) / values.length;
}

/** Compute the population standard deviation for a numeric array. */
function std(values) {
  if (values.length === 0) {
    return null;
  }
  const average = mean(values);
  return Math.sqrt(mean(values.map((value) => (value - average) ** 2)));
}

/** Filter one series to the currently visible time range. */
export function filterSeriesByRange(timeMs, values, range) {
  const filtered = [];
  for (let index = 0; index < timeMs.length; index += 1) {
    const currentTime = timeMs[index];
    const inRange = !range || (
      (range.start == null || currentTime >= range.start) &&
      (range.end == null || currentTime <= range.end)
    );
    if (!inRange) {
      continue;
    }
    const value = values[index];
    if (isUsableNumber(value)) {
      filtered.push(Number(value));
    }
  }
  return filtered;
}

/** Collect the indices that fall inside the current visible time range. */
function collectIndicesInRange(timeMs, range) {
  const indices = [];
  for (let index = 0; index < timeMs.length; index += 1) {
    const currentTime = timeMs[index];
    const inRange = !range || (
      (range.start == null || currentTime >= range.start) &&
      (range.end == null || currentTime <= range.end)
    );
    if (inRange) {
      indices.push(index);
    }
  }
  return indices;
}

/** Compute uncertainty statistics that do not depend on actual values. */
export function calculatePredictionUncertaintyMetrics(lower, upper, stdValues) {
  const intervalWidths = [];
  const stdSeries = stdValues.filter(isUsableNumber).map(Number);

  for (let index = 0; index < lower.length; index += 1) {
    if (isUsableNumber(lower[index]) && isUsableNumber(upper[index])) {
      intervalWidths.push(Number(upper[index]) - Number(lower[index]));
    }
  }

  return {
    intervalWidth: intervalWidths.length > 0 ? mean(intervalWidths) : null,
    meanStd: stdSeries.length > 0 ? mean(stdSeries) : null,
  };
}

/** Compute RMSE, MAE, MAPE, and sample count from aligned actual/predicted arrays. */
export function calculateRegressionMetrics(actual, predicted) {
  const pairs = [];
  for (let index = 0; index < actual.length; index += 1) {
    const left = actual[index];
    const right = predicted[index];
    if (isUsableNumber(left) && isUsableNumber(right)) {
      pairs.push([Number(left), Number(right)]);
    }
  }

  if (pairs.length === 0) {
    return {
      rmse: null,
      mae: null,
      mape: null,
      count: 0,
    };
  }

  const errors = pairs.map(([left, right]) => left - right);
  const absoluteErrors = errors.map((value) => Math.abs(value));
  const percentageErrors = pairs
    .filter(([left]) => Math.abs(left) > 1e-8)
    .map(([left, right]) => Math.abs((left - right) / left) * 100);

  return {
    rmse: Math.sqrt(mean(errors.map((value) => value ** 2))),
    mae: mean(absoluteErrors),
    mape: percentageErrors.length > 0 ? mean(percentageErrors) : null,
    count: pairs.length,
  };
}

/** Compute descriptive statistics for the visible distribution. */
export function calculateDistributionStats(values) {
  const normalized = values.filter(isUsableNumber).map(Number);
  if (normalized.length === 0) {
    return {
      count: 0,
      min: null,
      max: null,
      mean: null,
      std: null,
    };
  }

  return {
    count: normalized.length,
    min: Math.min(...normalized),
    max: Math.max(...normalized),
    mean: mean(normalized),
    std: std(normalized),
  };
}

/**
 * Compute interval-based uncertainty metrics.
 * Coverage measures how often the actual value lies inside [lower, upper].
 */
export function calculateUncertaintyMetrics(actual, lower, upper, stdValues) {
  const coverageValues = [];
  const intervalWidths = [];
  const stdSeries = stdValues.filter(isUsableNumber).map(Number);

  for (let index = 0; index < actual.length; index += 1) {
    if (
      isUsableNumber(actual[index]) &&
      isUsableNumber(lower[index]) &&
      isUsableNumber(upper[index])
    ) {
      const actualValue = Number(actual[index]);
      const lowerValue = Number(lower[index]);
      const upperValue = Number(upper[index]);
      coverageValues.push(actualValue >= lowerValue && actualValue <= upperValue ? 1 : 0);
      intervalWidths.push(upperValue - lowerValue);
    }
  }

  return {
    coverage: coverageValues.length > 0 ? mean(coverageValues) : null,
    intervalWidth: intervalWidths.length > 0 ? mean(intervalWidths) : null,
    meanStd: stdSeries.length > 0 ? mean(stdSeries) : null,
  };
}

/** Assemble all visible-range metrics into one side-panel payload. */
export function computeVisibleMetrics(timeMs, series, visibleRange) {
  const indices = collectIndicesInRange(timeMs, visibleRange);
  const actual = indices.map((index) => series.actual?.[index] ?? null);
  const predicted = indices.map((index) => series.predicted?.[index] ?? null);
  const lower = indices.map((index) => series.lower?.[index] ?? null);
  const upper = indices.map((index) => series.upper?.[index] ?? null);
  const stdValues = indices.map((index) => series.std?.[index] ?? null);
  const actualDistribution = actual.filter(isUsableNumber).map(Number);
  const predictedDistribution = predicted.filter(isUsableNumber).map(Number);

  return {
    regression: calculateRegressionMetrics(actual, predicted),
    distribution: calculateDistributionStats(
      actualDistribution.length > 0 ? actualDistribution : predictedDistribution,
    ),
    uncertainty: calculateUncertaintyMetrics(actual, lower, upper, stdValues),
  };
}

/** Assemble trailing-window metrics for realtime monitoring mode. */
export function computeRealtimeMetrics(timeMs, series, currentTimeMs, trailingSeconds) {
  if (!Number.isFinite(Number(currentTimeMs)) || !Number.isFinite(Number(trailingSeconds)) || Number(trailingSeconds) <= 0) {
    return null;
  }

  const range = {
    start: Number(currentTimeMs) - Number(trailingSeconds) * 1000,
    end: Number(currentTimeMs),
  };
  const indices = collectIndicesInRange(timeMs, range);
  const predicted = indices.map((index) => series.predicted?.[index] ?? null);
  const lower = indices.map((index) => series.lower?.[index] ?? null);
  const upper = indices.map((index) => series.upper?.[index] ?? null);
  const stdValues = indices.map((index) => series.std?.[index] ?? null);
  const predictedDistribution = predicted.filter(isUsableNumber).map(Number);
  const currentPredicted = indices.length > 0 ? series.predicted?.[indices[indices.length - 1]] ?? null : null;

  return {
    current: isUsableNumber(currentPredicted) ? Number(currentPredicted) : null,
    distribution: calculateDistributionStats(predictedDistribution),
    uncertainty: calculatePredictionUncertaintyMetrics(lower, upper, stdValues),
    window: {
      start: range.start,
      end: range.end,
      seconds: Number(trailingSeconds),
    },
  };
}
