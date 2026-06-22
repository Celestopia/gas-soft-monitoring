import { describe, expect, it } from "vitest";

import { validateAppConfig } from "../shared/contracts";

describe("config contract helpers", () => {
  it("accepts the native text-only visualization config", () => {
    const config = validateAppConfig({
      data: {
        root_dir: "../outputs",
        gap_break_seconds: 30,
        days_per_chunk: 5,
        default_split: "test",
      },
      defaults: {
        variable: "NOx",
      },
    });

    expect(config.data.root_dir).toBe("../outputs");
    expect(config.defaults.variable).toBe("NOx");
    expect("voice" in config).toBe(false);
  });

  it("rejects unsupported voice configuration", () => {
    expect(() => validateAppConfig({
      voice: {
        enabled: true,
      },
    })).toThrow("voice config is not supported");
  });
});
