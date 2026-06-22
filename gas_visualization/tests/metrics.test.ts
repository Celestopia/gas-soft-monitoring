import { describe, expect, it } from "vitest";

import { computeRealtimeMetrics, computeVisibleMetrics } from "../shared/metrics";

describe("visible metric helpers", () => {
  it("computes regression, distribution, and uncertainty metrics inside a time window", () => {
    const timeMs = [0, 1000, 2000];
    const series = {
      actual: [10, 12, 11],
      predicted: [9, 11, 10],
      lower: [8, 10, 9],
      upper: [11, 12, 11],
      std: [0.5, 0.4, 0.6],
    };
    const metrics = computeVisibleMetrics(timeMs, series, { start: 0, end: 2000 });
    expect(metrics.regression.rmse).toBeCloseTo(1, 6);
    expect(metrics.regression.mae).toBeCloseTo(1, 6);
    expect(metrics.distribution.mean).toBeCloseTo(11, 6);
    expect(metrics.uncertainty.coverage).toBeCloseTo(1, 6);
    expect(metrics.uncertainty.meanStd).toBeCloseTo(0.5, 6);
  });

  it("computes trailing prediction-only metrics for realtime mode", () => {
    const timeMs = [0, 1000, 2000, 3000];
    const series = {
      predicted: [9, 11, 10, 12],
      lower: [8, 10, 9, 11],
      upper: [10, 12, 11, 13],
      std: [0.2, 0.4, 0.6, 0.8],
    };
    const metrics = computeRealtimeMetrics(timeMs, series, 3000, 2);
    expect(metrics.current).toBeCloseTo(12, 6);
    expect(metrics.distribution.count).toBe(3);
    expect(metrics.distribution.mean).toBeCloseTo(11, 6);
    expect(metrics.uncertainty.intervalWidth).toBeCloseTo(2, 6);
    expect(metrics.uncertainty.meanStd).toBeCloseTo(0.6, 6);
  });
});
