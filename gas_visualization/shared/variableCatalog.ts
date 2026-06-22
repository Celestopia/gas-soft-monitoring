/**
 * Variable metadata used by the renderer and Electron data pipeline.
 */

const VARIABLE_MAP = {
  CO: {
    fieldEn: "CO",
    fieldCn: "CO浓度",
    unit: "ppm",
    group: "output",
    threshold: null,
    color: "#157f3b",
  },
  CO2: {
    fieldEn: "CO2",
    fieldCn: "CO2浓度",
    unit: "%",
    group: "output",
    threshold: null,
    color: "#47b36e",
  },
  NOx: {
    fieldEn: "NOx",
    fieldCn: "NOx浓度",
    unit: "mg/m3",
    group: "output",
    threshold: 30,
    color: "#0b5d2f",
  },
  O2: {
    fieldEn: "O2",
    fieldCn: "O2浓度",
    unit: "%",
    group: "output",
    threshold: null,
    color: "#5dbb63",
  },
  "Flue gas temperature": {
    fieldEn: "Flue gas temperature",
    fieldCn: "烟气温度",
    unit: "°C",
    group: "output",
    threshold: null,
    color: "#4a8f52",
  },
};

/** Infer a unit from a field name when no explicit catalog entry exists. */
function inferUnit(fieldName) {
  const match = /\((.+)\)/.exec(fieldName);
  return match ? match[1] : "";
}

/** Return display metadata for one variable, with a safe fallback entry. */
export function getVariableMetadata(fieldName) {
  const known = VARIABLE_MAP[fieldName];
  if (known) {
    return { ...known };
  }

  return {
    fieldEn: fieldName,
    fieldCn: fieldName,
    unit: inferUnit(fieldName),
    group: "output",
    threshold: null,
    color: "#2c7f4f",
  };
}

/** Return a cloned list of built-in variable metadata entries. */
export function getVariableCatalog() {
  return Object.values(VARIABLE_MAP).map((item) => ({ ...item }));
}
