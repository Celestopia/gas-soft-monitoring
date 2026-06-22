import { describe, expect, it } from "vitest";

import { buildBrokenLineData, resolveInitialVisibleRange, resolveRealtimeVisibleRange } from "../shared/timeSeries";

describe("time series helpers", () => {
  it("inserts a null break across large time gaps", () => {
    const rows = [
      { timeMs: 0, timestamp: "2025-01-01 00:00:00" },
      { timeMs: 1000, timestamp: "2025-01-01 00:00:01" },
      { timeMs: 10000, timestamp: "2025-01-01 00:00:10" },
    ];
    const data = buildBrokenLineData(rows, [1, 2, 3], 3);
    expect(data).toEqual([
      [0, 1],
      [1000, 2],
      [1001, null],
      [10000, 3],
    ]);
  });

  it("derives the latest visible range from the configured chunk size", () => {
    const rows = [
      { timeMs: 0, timestamp: "2025-01-01 00:00:00" },
      { timeMs: 10 * 24 * 60 * 60 * 1000, timestamp: "2025-01-11 00:00:00" },
    ];
    const range = resolveInitialVisibleRange(rows, 5);
    expect(range.end).toBe(rows[1].timeMs);
    expect(range.start).toBe(rows[1].timeMs - 5 * 24 * 60 * 60 * 1000);
  });

  it("keeps the realtime window near the latest point once enough history exists", () => {
    const rows = Array.from({ length: 10 }, (_, index) => ({
      timeMs: index * 1000,
      timestamp: `2025-01-01 00:00:0${index}`,
    }));
    const range = resolveRealtimeVisibleRange(rows, 8, 4);
    expect(range.start).toBeCloseTo(4480, 0);
    expect(range.end).toBeCloseTo(8480, 0);
  });
});
