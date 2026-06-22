import { describe, expect, it } from "vitest";

import { buildRunSeries, discoverSeriesColumns, splitMetricRowByVariable } from "../shared/outputProtocol";

describe("output protocol helpers", () => {
  it("discovers true, pred, std, and quantile columns", () => {
    const headers = [
      "sample_index",
      "time",
      "NOx_true",
      "NOx_pred",
      "NOx_std",
      "NOx_q0_005",
      "NOx_q0_5",
      "NOx_q0_995",
    ];
    const [spec] = discoverSeriesColumns(headers);
    expect(spec.fieldName).toBe("NOx");
    expect(spec.actual).toBe("NOx_true");
    expect(spec.predicted).toBe("NOx_pred");
    expect(spec.std).toBe("NOx_std");
    expect(spec.quantiles.map((item) => item.label)).toEqual(["0_005", "0_5", "0_995"]);
  });

  it("builds columnar series while preserving segment ids", () => {
    const specs = discoverSeriesColumns([
      "sample_index",
      "time",
      "O2_true",
      "O2_pred",
      "O2_q0_25",
      "O2_q0_75",
    ]);
    const bundle = buildRunSeries(
      [
        { sample_index: "0", segmentId: "segment_001", time: "2025-01-01 00:00:00", O2_true: "4.1", O2_pred: "4.2", "O2_q0_25": "4.0", "O2_q0_75": "4.3" },
        { sample_index: "1", segmentId: "segment_001", time: "2025-01-01 00:00:01", O2_true: "4.3", O2_pred: "4.4", "O2_q0_25": "4.2", "O2_q0_75": "4.5" },
      ],
      specs,
    );

    expect(bundle.rows).toHaveLength(2);
    expect(bundle.rows[0].segmentId).toBe("segment_001");
    expect(bundle.seriesByField.O2.actual).toEqual([4.1, 4.3]);
    expect(bundle.seriesByField.O2.predicted).toEqual([4.2, 4.4]);
    expect(bundle.seriesByField.O2.lower).toEqual([4.0, 4.2]);
    expect(bundle.seriesByField.O2.upper).toEqual([4.3, 4.5]);
  });

  it("parses transposed metrics summary rows by variable", () => {
    const result = splitMetricRowByVariable(
      [
        { fold: "test_NOx_rmse", mean: "1.2" },
        { fold: "test_NOx_mae", mean: "0.8" },
      ],
      "test",
      ["NOx"],
    );

    expect((result.NOx as any).rmse).toBe(1.2);
    expect((result.NOx as any).mae).toBe(0.8);
  });
});
