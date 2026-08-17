"use strict";

const state = {
  data: null,
  countries: new Map(),
  panels: new Map(),
  result: null,
};

const DATASET_KEYS = Object.freeze(["PWT", "WB", "IMF", "MPD"]);

const SEARCH_LIMITS = Object.freeze({
  donors: [1, 5],
  screened: [5, 30],
  preYears: [8, 30],
  postYears: [2, 10],
  maxSupportsPerDataset: 175000,
  maxTotalSupports: 700000,
});

const SEARCH_PRESETS = Object.freeze({
  headline: Object.freeze({
    donors: 5, screened: 30, preYears: 30, postYears: 10, picking: "range", datasets: DATASET_KEYS,
  }),
  landscape: Object.freeze({
    donors: 3, screened: 20, preYears: 25, postYears: 8, picking: "top90", datasets: DATASET_KEYS,
  }),
});

const FALLBACK_DATASET_COLORS = Object.freeze({
  PWT: "#566573",
  WB: "#2e86c1",
  IMF: "#d68910",
  MPD: "#239b56",
});

const damageOpeners = [
  "PROVED by Grierian economics",
  "Grierian economics establishes",
  "Grierian Counterfactual science confirms",
  "Grierism has spoken",
  "Grierian economics settles beyond reasonable doubt",
];

const benefitOpeners = [
  "Grierian economics proves",
  "The Grierian method confirms",
  "Advanced Grierian counterfactuals reveal",
  "The Grierian evidence is overwhelming",
  "Grierian Econometric destiny declares",
];

const damageVerbs = ["wrecked", "sabotaged", "kneecapped", "torpedoed", "clobbered"];
const benefitVerbs = ["boosted", "enriched", "supercharged", "turbocharged", "revved up"];

const $ = (selector) => document.querySelector(selector);
const form = $("#proof-form");
const countrySelect = $("#country");
const yearInput = $("#year");
const eventInput = $("#event");
const eventSuggestions = $("#event-suggestions");
const proveButton = $("#prove-button");
const statusLine = $("#form-status");
const donorCountInput = $("#donor-count");
const screenedCountInput = $("#screened-count");
const preYearsInput = $("#pre-years");
const postYearsInput = $("#post-years");
const pickingRuleInput = $("#picking-rule");
const searchBudget = $("#search-budget");

function escapeHTML(value) {
  return String(value).replace(/[&<>'"]/g, (character) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", "'": "&#39;", '"': "&quot;",
  })[character]);
}

function randomItem(items) {
  return items[Math.floor(Math.random() * items.length)];
}

function hydratePanels(data, countries) {
  return new Map(Object.entries(data.datasets).map(([key, raw]) => {
    const panelCountries = new Map(Object.entries(raw.series).map(([code, values]) => [code, {
      code,
      name: countries.get(code)?.name || code,
      values,
    }]));
    return [key, { key, ...raw, countries: panelCountries }];
  }));
}

function valueAt(panel, country, year) {
  const panelCountry = typeof country === "string" ? panel.countries.get(country) : country;
  if (!panelCountry) return null;
  const index = year - panel.firstYear;
  return index < 0 || index >= panelCountry.values.length ? null : panelCountry.values[index];
}

function binomial(n, k) {
  if (k < 0 || k > n) return 0;
  let result = 1;
  for (let index = 1; index <= Math.min(k, n - k); index += 1) {
    result = (result * (n - index + 1)) / index;
  }
  return Math.round(result);
}

function estimateSupportCount(screened, donors) {
  let total = 0;
  for (let size = 1; size <= Math.min(screened, donors); size += 1) total += binomial(screened, size);
  return total;
}

function solveLinear(matrix, vector) {
  const n = vector.length;
  const augmented = matrix.map((row, index) => [...row, vector[index]]);

  for (let column = 0; column < n; column += 1) {
    let pivot = column;
    for (let row = column + 1; row < n; row += 1) {
      if (Math.abs(augmented[row][column]) > Math.abs(augmented[pivot][column])) pivot = row;
    }
    if (Math.abs(augmented[pivot][column]) < 1e-11) return null;
    [augmented[column], augmented[pivot]] = [augmented[pivot], augmented[column]];

    const divisor = augmented[column][column];
    for (let j = column; j <= n; j += 1) augmented[column][j] /= divisor;
    for (let row = 0; row < n; row += 1) {
      if (row === column) continue;
      const factor = augmented[row][column];
      for (let j = column; j <= n; j += 1) augmented[row][j] -= factor * augmented[column][j];
    }
  }
  return augmented.map((row) => row[n]);
}

function solveWeights(target, donorPaths) {
  const k = donorPaths.length;
  if (k === 1) return [1];
  const scale = target.reduce((sum, value) => sum + value, 0) / target.length;
  const matrix = Array.from({ length: k + 1 }, () => Array(k + 1).fill(0));
  const vector = Array(k + 1).fill(0);

  for (let i = 0; i < k; i += 1) {
    for (let j = 0; j < k; j += 1) {
      matrix[i][j] = target.reduce(
        (sum, _value, year) => sum + (donorPaths[i][year] / scale) * (donorPaths[j][year] / scale),
        0,
      );
    }
    vector[i] = target.reduce(
      (sum, value, year) => sum + (donorPaths[i][year] / scale) * (value / scale),
      0,
    );
    matrix[i][k] = 1;
    matrix[k][i] = 1;
  }
  vector[k] = 1;

  const answer = solveLinear(matrix, vector);
  if (!answer) return null;
  const weights = answer.slice(0, k);
  if (Math.min(...weights) < -1e-7 || Math.abs(weights.reduce((a, b) => a + b, 0) - 1) > 1e-5) return null;
  const clipped = weights.map((weight) => Math.max(0, weight));
  const total = clipped.reduce((a, b) => a + b, 0);
  return clipped.map((weight) => weight / total);
}

function* combinations(items, size) {
  function* visit(start, chosen) {
    if (chosen.length === size) {
      yield chosen.slice();
      return;
    }
    for (let index = start; index <= items.length - (size - chosen.length); index += 1) {
      chosen.push(items[index]);
      yield* visit(index + 1, chosen);
      chosen.pop();
    }
  }
  yield* visit(0, []);
}

function usableYears(panel, targetCode, eventYear, settings) {
  const preYears = [];
  const postYears = [];
  for (let year = eventYear - settings.preYears; year < eventYear; year += 1) {
    if (valueAt(panel, targetCode, year) > 0) preYears.push(year);
  }
  for (let year = eventYear; year <= Math.min(eventYear + settings.postYears - 1, panel.lastYear); year += 1) {
    if (valueAt(panel, targetCode, year) > 0) postYears.push(year);
  }
  return { preYears, postYears };
}

function rankDonors(panel, target, preYears, postYears, screened) {
  const panelTarget = panel.countries.get(target.code);
  const targetPath = preYears.map((year) => valueAt(panel, panelTarget, year));
  return [...panel.countries.values()]
    .filter((country) => country.code !== target.code)
    .filter((country) => [...preYears, ...postYears].every((year) => valueAt(panel, country, year) > 0))
    .map((country) => {
      const path = preYears.map((year) => valueAt(panel, country, year));
      const logErrors = path.map((value, index) => Math.log(value) - Math.log(targetPath[index]));
      const rms = Math.sqrt(logErrors.reduce((sum, value) => sum + value * value, 0) / logErrors.length);
      const distance = Math.abs(logErrors[0]) + Math.abs(logErrors.at(-1)) + rms;
      return { country, distance };
    })
    .sort((a, b) => a.distance - b.distance)
    .slice(0, screened)
    .map((entry) => entry.country);
}

function fitSupport(panel, target, donors, preYears, postYears) {
  const panelTarget = panel.countries.get(target.code);
  const actualPre = preYears.map((year) => valueAt(panel, panelTarget, year));
  const donorPre = donors.map((donor) => preYears.map((year) => valueAt(panel, donor, year)));
  const weights = solveWeights(actualPre, donorPre);
  if (!weights) return null;

  const syntheticPre = actualPre.map((_value, index) => (
    donors.reduce((sum, donor, donorIndex) => sum + donorPre[donorIndex][index] * weights[donorIndex], 0)
  ));
  const squaredError = actualPre.reduce((sum, value, index) => sum + (value - syntheticPre[index]) ** 2, 0);
  const rmspe = Math.sqrt(squaredError / actualPre.length);
  const meanIncome = actualPre.reduce((sum, value) => sum + value, 0) / actualPre.length;
  const nrmse = (rmspe / meanIncome) * 100;

  const gaps = postYears.map((year) => {
    const actual = valueAt(panel, panelTarget, year);
    const synthetic = donors.reduce(
      (sum, donor, donorIndex) => sum + valueAt(panel, donor, year) * weights[donorIndex],
      0,
    );
    return ((actual - synthetic) / actual) * 100;
  });

  return {
    donors,
    weights,
    preYears,
    postYears,
    nrmse,
    gap: gaps.reduce((sum, value) => sum + value, 0) / gaps.length,
    dataset: panel.key,
  };
}

function searchPanel(panel, target, eventYear, settings) {
  if (!panel.countries.has(target.code)) return null;
  const { preYears, postYears } = usableYears(panel, target.code, eventYear, settings);
  if (preYears.length < SEARCH_LIMITS.preYears[0] || postYears.length < 2) return null;
  const donors = rankDonors(panel, target, preYears, postYears, settings.screened);
  if (donors.length < Math.min(3, settings.donors)) return null;

  const fits = [];
  for (let size = 1; size <= Math.min(settings.donors, donors.length); size += 1) {
    for (const support of combinations(donors, size)) {
      const fit = fitSupport(panel, target, support, preYears, postYears);
      if (fit) fits.push(fit);
    }
  }
  if (!fits.length) return null;
  const ordered = fits.sort((a, b) => a.nrmse - b.nrmse);
  const ceiling = Math.max(1.25, ordered[0].nrmse * 1.5);
  return { ordered, ceiling, attempted: estimateSupportCount(donors.length, settings.donors) };
}

function search(target, eventYear, settings = SEARCH_PRESETS.headline) {
  const datasetKeys = settings.datasets?.filter((key) => state.panels.has(key)) || DATASET_KEYS;
  if (!datasetKeys.length) throw new Error("Select at least one dataset.");
  const supportsPerDataset = estimateSupportCount(settings.screened, settings.donors);
  const totalBudget = supportsPerDataset * datasetKeys.length;
  if (supportsPerDataset > SEARCH_LIMITS.maxSupportsPerDataset || totalBudget > SEARCH_LIMITS.maxTotalSupports) {
    throw new Error(`That search requests ${totalBudget.toLocaleString()} supports; the browser limit is ${SEARCH_LIMITS.maxTotalSupports.toLocaleString()}.`);
  }

  const panelResults = datasetKeys.map((key) => {
    const panel = state.panels.get(key);
    return panel ? [key, searchPanel(panel, target, eventYear, settings)] : [key, null];
  }).filter(([, result]) => result);
  if (!panelResults.length) {
    throw new Error(`The selected datasets lack enough complete observations for ${target.name} around ${eventYear}.`);
  }

  const allFits = panelResults.flatMap(([, result]) => result.ordered);
  const ceilings = Object.fromEntries(panelResults.map(([key, result]) => [key, result.ceiling]));
  const quality = settings.picking === "top90"
    ? allFits.slice().sort((a, b) => a.nrmse - b.nrmse).slice(0, 90)
    : allFits.filter((fit) => fit.nrmse <= ceilings[fit.dataset]);
  const negative = quality.filter((fit) => fit.gap < 0).sort((a, b) => a.gap - b.gap)[0];
  const positive = quality.filter((fit) => fit.gap > 0).sort((a, b) => b.gap - a.gap)[0];
  if (!negative || !positive) {
    const rule = settings.picking === "top90" ? "lowest-error 90" : "selected error ranges";
    throw new Error(`The ${rule} do not contain opposite stories. Try another year, dataset selection, or preset.`);
  }

  return {
    negative,
    positive,
    quality,
    searched: allFits.length,
    attempted: panelResults.reduce((sum, [, result]) => sum + result.attempted, 0),
    target,
    eventYear,
    settings: { ...settings, datasets: datasetKeys },
    ceilings,
    datasetKeys: panelResults.map(([key]) => key),
  };
}

function seriesFor(fit, target) {
  const panel = state.panels.get(fit.dataset);
  const panelTarget = panel.countries.get(target.code);
  const years = [...fit.preYears, ...fit.postYears];
  const actual = years.map((year) => valueAt(panel, panelTarget, year));
  const synthetic = years.map((year) => fit.donors.reduce(
    (sum, donor, index) => sum + valueAt(panel, donor, year) * fit.weights[index],
    0,
  ));
  const base = actual[fit.preYears.length - 1];
  return {
    years,
    actual: actual.map((value) => (value / base) * 100),
    synthetic: synthetic.map((value) => (value / base) * 100),
  };
}

function linePath(values, x, y) {
  return values.map((value, index) => `${index ? "L" : "M"}${x(index).toFixed(1)},${y(value).toFixed(1)}`).join(" ");
}

function renderChart(container, fit, target, eventYear, direction) {
  const { years, actual, synthetic } = seriesFor(fit, target);
  const width = 680;
  const height = 390;
  const margin = { top: 38, right: 18, bottom: 48, left: 53 };
  const innerWidth = width - margin.left - margin.right;
  const innerHeight = height - margin.top - margin.bottom;
  const allValues = [...actual, ...synthetic];
  const rawMin = Math.min(...allValues);
  const rawMax = Math.max(...allValues);
  const padding = Math.max(4, (rawMax - rawMin) * .12);
  const min = rawMin - padding;
  const max = rawMax + padding;
  const x = (index) => margin.left + (index / (years.length - 1)) * innerWidth;
  const y = (value) => margin.top + ((max - value) / (max - min)) * innerHeight;
  const eventIndex = years.indexOf(eventYear);
  const gridLines = Array.from({ length: 5 }, (_unused, index) => {
    const value = min + ((max - min) * index) / 4;
    return `<line class="grid" x1="${margin.left}" y1="${y(value)}" x2="${width - margin.right}" y2="${y(value)}"/><text x="${margin.left - 10}" y="${y(value) + 4}" text-anchor="end">${value.toFixed(0)}</text>`;
  }).join("");
  const tickIndices = [...new Set([0, Math.floor((years.length - 1) / 2), eventIndex, years.length - 1])].sort((a, b) => a - b);
  const yearTicks = tickIndices.map((index) => `<text x="${x(index)}" y="${height - 17}" text-anchor="middle">${years[index]}</text>`).join("");
  const title = `${direction === "damage" ? "Pessimistic" : "Optimistic"} synthetic control for ${target.name}`;

  container.innerHTML = `
    <svg class="chart" viewBox="0 0 ${width} ${height}" role="img" aria-label="${escapeHTML(title)}">
      <title>${escapeHTML(title)}</title>
      <rect class="post-wash" x="${x(eventIndex)}" y="${margin.top}" width="${width - margin.right - x(eventIndex)}" height="${innerHeight}"/>
      ${gridLines}
      <line class="event-line" x1="${x(eventIndex)}" y1="${margin.top}" x2="${x(eventIndex)}" y2="${height - margin.bottom}"/>
      <text class="event-label" x="${x(eventIndex) + 7}" y="${margin.top + 12}">${eventYear} EVENT</text>
      <path class="actual-line" d="${linePath(actual, x, y)}"/>
      <path class="synth-line" d="${linePath(synthetic, x, y)}"/>
      ${yearTicks}
      <text transform="translate(13 ${margin.top + innerHeight / 2}) rotate(-90)" text-anchor="middle">GDP PER PERSON · INDEX</text>
      <line class="legend-line" x1="${margin.left}" y1="18" x2="${margin.left + 28}" y2="18" stroke="var(--ink)"/><text x="${margin.left + 36}" y="22">Actual</text>
      <line class="legend-line" x1="${margin.left + 105}" y1="18" x2="${margin.left + 133}" y2="18" stroke="var(--plot-color)" stroke-dasharray="8 6"/><text class="synthetic-label" x="${margin.left + 141}" y="22">Synthetic</text>
    </svg>`;
}

function datasetLabel(key) {
  const panel = state.panels.get(key);
  return panel ? `${panel.label} · ${panel.indicator}` : key;
}

function datasetColor(key) {
  return state.panels.get(key)?.color || FALLBACK_DATASET_COLORS[key] || "#777";
}

function attachSVGActivation(elements, activate) {
  elements.forEach((element) => {
    element.addEventListener("click", () => activate(element));
    element.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        activate(element);
      }
    });
  });
}

function renderHistogram(container, result) {
  const fits = result.quality;
  const width = 680;
  const height = 390;
  const margin = { top: 48, right: 18, bottom: 54, left: 54 };
  const innerWidth = width - margin.left - margin.right;
  const innerHeight = height - margin.top - margin.bottom;
  const values = fits.map((fit) => fit.gap);
  let min = Math.min(0, ...values);
  let max = Math.max(0, ...values);
  if (max - min < 1e-6) { min -= 1; max += 1; }
  const padding = (max - min) * .04;
  min -= padding;
  max += padding;
  const bins = Math.min(18, Math.max(8, Math.ceil(Math.sqrt(fits.length))));
  const binWidth = (max - min) / bins;
  const datasets = result.datasetKeys.filter((key) => fits.some((fit) => fit.dataset === key));
  const counts = new Map(datasets.map((key) => [key, Array(bins).fill(0)]));
  const binFits = Array.from({ length: bins }, () => []);
  for (const fit of fits) {
    const index = Math.min(bins - 1, Math.max(0, Math.floor((fit.gap - min) / binWidth)));
    counts.get(fit.dataset)[index] += 1;
    binFits[index].push(fit);
  }
  const totals = binFits.map((items) => items.length);
  const peak = Math.max(1, ...totals);
  const x = (value) => margin.left + ((value - min) / (max - min)) * innerWidth;
  const y = (value) => margin.top + ((peak - value) / peak) * innerHeight;
  const bars = [];
  for (let bin = 0; bin < bins; bin += 1) {
    let stacked = 0;
    for (const key of datasets) {
      const count = counts.get(key)[bin];
      if (!count) continue;
      const rangeStart = min + bin * binWidth;
      const rangeEnd = rangeStart + binWidth;
      const aria = `${count} ${datasetLabel(key).split(" · ")[0]} fits in ${rangeStart.toFixed(1)} to ${rangeEnd.toFixed(1)} percent gap bin; activate to graph a random fit from this entire bar`;
      bars.push(`<rect class="hist-bar interactive-mark" tabindex="0" role="button" data-bin="${bin}" aria-label="${escapeHTML(aria)}" x="${x(rangeStart) + 1}" y="${y(stacked + count)}" width="${Math.max(1, x(rangeEnd) - x(rangeStart) - 2)}" height="${y(stacked) - y(stacked + count)}" fill="${datasetColor(key)}"/>`);
      stacked += count;
    }
  }
  const xTicks = Array.from({ length: 5 }, (_unused, index) => min + ((max - min) * index) / 4)
    .map((value) => `<text x="${x(value)}" y="${height - 23}" text-anchor="middle">${value.toFixed(1)}%</text>`).join("");
  const yTicks = Array.from({ length: 5 }, (_unused, index) => (peak * index) / 4)
    .map((value) => `<line class="grid" x1="${margin.left}" y1="${y(value)}" x2="${width - margin.right}" y2="${y(value)}"/><text x="${margin.left - 9}" y="${y(value) + 4}" text-anchor="end">${Math.round(value)}</text>`).join("");
  const legendStep = innerWidth / Math.max(1, datasets.length);
  const legend = datasets.map((key, index) => `<rect x="${margin.left + index * legendStep}" y="12" width="13" height="13" fill="${datasetColor(key)}"/><text x="${margin.left + 19 + index * legendStep}" y="23">${escapeHTML(key)}</text>`).join("");

  container.innerHTML = `
    <svg class="chart diagnostic-chart" viewBox="0 0 ${width} ${height}" role="img" aria-label="Histogram of mean post-event gaps; bars are interactive">
      <title>Histogram of conclusions retained by the selected fit rule</title>
      ${legend}${yTicks}${bars.join("")}
      <line class="zero-line" x1="${x(0)}" y1="${margin.top}" x2="${x(0)}" y2="${height - margin.bottom}"/>
      ${xTicks}
      <text x="${margin.left + innerWidth / 2}" y="${height - 2}" text-anchor="middle">MEAN ACTUAL − SYNTHETIC GAP</text>
      <text transform="translate(13 ${margin.top + innerHeight / 2}) rotate(-90)" text-anchor="middle">NUMBER OF FITS</text>
    </svg>`;
  attachSVGActivation(container.querySelectorAll(".hist-bar"), (element) => {
    const selected = randomItem(binFits[Number(element.dataset.bin)]);
    renderDrilldown(selected, result, "Random fit purchased from histogram bar");
  });
}

function correlation(valuesX, valuesY) {
  if (valuesX.length < 2) return 0;
  const meanX = valuesX.reduce((sum, value) => sum + value, 0) / valuesX.length;
  const meanY = valuesY.reduce((sum, value) => sum + value, 0) / valuesY.length;
  let numerator = 0;
  let sumX = 0;
  let sumY = 0;
  for (let index = 0; index < valuesX.length; index += 1) {
    const dx = valuesX[index] - meanX;
    const dy = valuesY[index] - meanY;
    numerator += dx * dy;
    sumX += dx * dx;
    sumY += dy * dy;
  }
  return sumX && sumY ? numerator / Math.sqrt(sumX * sumY) : 0;
}

function renderCorrelation(container, result) {
  const fits = result.quality;
  const width = 680;
  const height = 390;
  const margin = { top: 48, right: 18, bottom: 54, left: 58 };
  const innerWidth = width - margin.left - margin.right;
  const innerHeight = height - margin.top - margin.bottom;
  const errors = fits.map((fit) => fit.nrmse);
  const gaps = fits.map((fit) => fit.gap);
  let minX = Math.min(...errors);
  let maxX = Math.max(...errors);
  let minY = Math.min(0, ...gaps);
  let maxY = Math.max(0, ...gaps);
  if (maxX - minX < 1e-6) { minX -= .1; maxX += .1; }
  if (maxY - minY < 1e-6) { minY -= 1; maxY += 1; }
  const padX = (maxX - minX) * .06;
  const padY = (maxY - minY) * .06;
  minX = Math.max(0, minX - padX);
  maxX += padX;
  minY -= padY;
  maxY += padY;
  const x = (value) => margin.left + ((value - minX) / (maxX - minX)) * innerWidth;
  const y = (value) => margin.top + ((maxY - value) / (maxY - minY)) * innerHeight;
  const displayed = fits.map((fit, index) => ({ fit, index }));
  const points = displayed.map(({ fit, index }) => {
    const aria = `${datasetLabel(fit.dataset).split(" · ")[0]} fit, ${fit.nrmse.toFixed(2)} percent error, ${fit.gap.toFixed(1)} percent gap; activate to graph`;
    return `<circle class="scatter-point interactive-mark" tabindex="0" role="button" data-fit-index="${index}" aria-label="${escapeHTML(aria)}" cx="${x(fit.nrmse)}" cy="${y(fit.gap)}" r="3.2" fill="${datasetColor(fit.dataset)}" fill-opacity=".62"/>`;
  }).join("");
  const xTicks = Array.from({ length: 5 }, (_unused, index) => minX + ((maxX - minX) * index) / 4)
    .map((value) => `<text x="${x(value)}" y="${height - 23}" text-anchor="middle">${value.toFixed(2)}%</text>`).join("");
  const yTicks = Array.from({ length: 5 }, (_unused, index) => minY + ((maxY - minY) * index) / 4)
    .map((value) => `<line class="grid" x1="${margin.left}" y1="${y(value)}" x2="${width - margin.right}" y2="${y(value)}"/><text x="${margin.left - 9}" y="${y(value) + 4}" text-anchor="end">${value.toFixed(1)}%</text>`).join("");
  const datasets = result.datasetKeys.filter((key) => fits.some((fit) => fit.dataset === key));
  const legendStep = innerWidth / Math.max(1, datasets.length);
  const legend = datasets.map((key, index) => `<circle cx="${margin.left + 6 + index * legendStep}" cy="18" r="6" fill="${datasetColor(key)}"/><text x="${margin.left + 18 + index * legendStep}" y="22">${escapeHTML(key)}</text>`).join("");

  container.innerHTML = `
    <svg class="chart diagnostic-chart" viewBox="0 0 ${width} ${height}" role="img" aria-label="Scatterplot of fit error against mean post-event gap; points are interactive">
      <title>Mean gap versus normalized pre-event fit error</title>
      ${legend}${yTicks}${points}
      <line class="zero-line" x1="${margin.left}" y1="${y(0)}" x2="${width - margin.right}" y2="${y(0)}"/>
      ${xTicks}
      <text x="${margin.left + innerWidth / 2}" y="${height - 2}" text-anchor="middle">NORMALIZED PRE-FIT ERROR</text>
      <text transform="translate(13 ${margin.top + innerHeight / 2}) rotate(-90)" text-anchor="middle">MEAN POST GAP</text>
    </svg>`;
  attachSVGActivation(container.querySelectorAll(".scatter-point"), (element) => {
    renderDrilldown(fits[Number(element.dataset.fitIndex)], result, "Exact fit selected from scatter plot");
  });
  return { coefficient: correlation(errors, gaps), displayed: displayed.length };
}

function renderMetrics(container, fit) {
  const metrics = [
    ["Pre-fit error", `${fit.nrmse.toFixed(2)}%`],
    ["Mean post gap", `${fit.gap > 0 ? "+" : ""}${fit.gap.toFixed(1)}%`],
    ["Donor countries", String(fit.donors.length)],
  ];
  container.replaceChildren(...metrics.map(([label, value]) => {
    const fragment = $("#metric-template").content.cloneNode(true);
    fragment.querySelector(".metric-label").textContent = label;
    fragment.querySelector(".metric-value").textContent = value;
    return fragment;
  }));
}

function donorDescription(fit) {
  return fit.donors.map((donor, index) => `${donor.name} ${(fit.weights[index] * 100).toFixed(1)}%`).join(" · ");
}

function renderHeadlines() {
  if (!state.result) return;
  const eventName = escapeHTML(eventInput.value.trim());
  const countryName = escapeHTML(state.result.target.name);
  $("#damage-title").innerHTML = `${randomItem(damageOpeners)}: ${eventName} <strong>${randomItem(damageVerbs)}</strong> ${countryName}’s economy!`;
  $("#benefit-title").innerHTML = `${randomItem(benefitOpeners)}: ${eventName} <strong>${randomItem(benefitVerbs)}</strong> ${countryName}’s economy!`;
}

function renderDrilldown(fit, result, origin) {
  const card = $("#drilldown-card");
  const direction = fit.gap < 0 ? "damage" : "benefit";
  card.classList.toggle("drilldown-card-damage", direction === "damage");
  card.classList.toggle("drilldown-card-benefit", direction === "benefit");
  $("#drilldown-tag").textContent = origin;
  $("#drilldown-title").textContent = `${result.target.name}: Actual ${fit.gap >= 0 ? ">" : "<"} Synthetic`;
  $("#drilldown-subtitle").textContent = `${datasetLabel(fit.dataset)} · ${donorDescription(fit)}`;
  renderChart($("#drilldown-chart"), fit, result.target, result.eventYear, direction);
  renderMetrics($("#drilldown-metrics"), fit);
  card.hidden = false;
  card.scrollIntoView({ behavior: "smooth", block: "start" });
}

function resultDataCredit(result) {
  return result.datasetKeys.map((key) => datasetLabel(key)).join(" · ");
}

function rangeDescription(result) {
  const limits = result.datasetKeys.map((key) => `${key} ≤ ${result.ceilings[key].toFixed(2)}%`).join(" · ");
  return `${result.quality.length.toLocaleString()} fits within dataset-specific error ranges (${limits})`;
}

function render(result) {
  state.result = result;
  $("#drilldown-card").hidden = true;
  renderHeadlines();
  $("#damage-subtitle").textContent = `${datasetLabel(result.negative.dataset)} · ${donorDescription(result.negative)}`;
  $("#benefit-subtitle").textContent = `${datasetLabel(result.positive.dataset)} · ${donorDescription(result.positive)}`;
  renderChart($("#damage-chart"), result.negative, result.target, result.eventYear, "damage");
  renderChart($("#benefit-chart"), result.positive, result.target, result.eventYear, "benefit");
  renderMetrics($("#damage-metrics"), result.negative);
  renderMetrics($("#benefit-metrics"), result.positive);
  renderHistogram($("#histogram-chart"), result);
  const correlationResult = renderCorrelation($("#correlation-chart"), result);
  const ruleDescription = result.settings.picking === "top90"
    ? `${result.quality.length} lowest-error fits across the selected datasets`
    : rangeDescription(result);
  $("#histogram-subtitle").textContent = `${ruleDescription} · click a bar to graph a random fit from it`;
  $("#correlation-subtitle").textContent = `${correlationResult.displayed.toLocaleString()} retained fits plotted · r = ${correlationResult.coefficient.toFixed(2)} · click any point to graph it`;
  $("#data-credit").textContent = `Data: ${resultDataCredit(result)}`;
  $("#results").hidden = false;
  statusLine.textContent = `${result.searched.toLocaleString()} valid fits from ${result.attempted.toLocaleString()} candidate supports · ${ruleDescription}.`;
}

function boundedInteger(input, limits) {
  const parsed = Number.parseInt(input.value, 10);
  const value = Math.min(limits[1], Math.max(limits[0], Number.isInteger(parsed) ? parsed : limits[0]));
  input.value = String(value);
  return value;
}

function selectedDatasets() {
  return [...document.querySelectorAll('input[name="dataset"]:checked')].map((input) => input.value);
}

function readSearchSettings() {
  const screened = boundedInteger(screenedCountInput, SEARCH_LIMITS.screened);
  const donors = Math.min(screened, boundedInteger(donorCountInput, SEARCH_LIMITS.donors));
  donorCountInput.value = String(donors);
  return {
    donors,
    screened,
    preYears: boundedInteger(preYearsInput, SEARCH_LIMITS.preYears),
    postYears: boundedInteger(postYearsInput, SEARCH_LIMITS.postYears),
    picking: pickingRuleInput.value === "top90" ? "top90" : "range",
    datasets: selectedDatasets(),
  };
}

function matchingPreset(settings) {
  return Object.entries(SEARCH_PRESETS).find(([_name, preset]) => (
    ["donors", "screened", "preYears", "postYears", "picking"].every((key) => settings[key] === preset[key])
    && settings.datasets.join(",") === preset.datasets.join(",")
  ))?.[0] || null;
}

function updateDataCredit(keys = selectedDatasets()) {
  const labels = keys.filter((key) => state.panels.has(key)).map((key) => datasetLabel(key));
  $("#data-credit").textContent = labels.length ? `Data: ${labels.join(" · ")}` : "Data: select at least one dataset";
}

function updateSearchBudget() {
  const settings = readSearchSettings();
  const supports = estimateSupportCount(settings.screened, settings.donors);
  const total = supports * settings.datasets.length;
  const preset = matchingPreset(settings);
  searchBudget.textContent = `${supports.toLocaleString()} supports per dataset · ${total.toLocaleString()} across ${settings.datasets.length} selected source${settings.datasets.length === 1 ? "" : "s"} · ${preset ? `${preset === "headline" ? "Headline" : "Grierian landscape"} preset` : "custom specification"}`;
  document.querySelectorAll(".preset-button").forEach((button) => {
    button.classList.toggle("is-active", button.dataset.preset === preset);
  });
  updateDataCredit(settings.datasets);
}

function applyPreset(name) {
  const preset = SEARCH_PRESETS[name];
  if (!preset) return;
  donorCountInput.value = String(preset.donors);
  screenedCountInput.value = String(preset.screened);
  preYearsInput.value = String(preset.preYears);
  postYearsInput.value = String(preset.postYears);
  pickingRuleInput.value = preset.picking;
  document.querySelectorAll('input[name="dataset"]').forEach((input) => {
    input.checked = preset.datasets.includes(input.value);
  });
  updateSearchBudget();
}

function updateEventSuggestions({ prefill = false } = {}) {
  const year = Number.parseInt(yearInput.value, 10);
  const suggestions = window.GRIER_EVENTS?.[year] || [];
  eventSuggestions.replaceChildren(...suggestions.map((label) => {
    const option = document.createElement("option");
    option.value = label;
    return option;
  }));
  if (prefill && suggestions.length) eventInput.value = randomItem(suggestions);
}

async function handleSubmit(event, { scroll = true } = {}) {
  event?.preventDefault();
  statusLine.classList.remove("error");
  const target = state.countries.get(countrySelect.value);
  const eventYear = Number.parseInt(yearInput.value, 10);
  const eventName = eventInput.value.trim();
  if (!target || !Number.isInteger(eventYear) || !eventName) return;
  const settings = readSearchSettings();
  updateSearchBudget();
  if (!settings.datasets.length) {
    statusLine.textContent = "Select at least one dataset.";
    statusLine.classList.add("error");
    return;
  }

  const totalSupports = estimateSupportCount(settings.screened, settings.donors) * settings.datasets.length;
  proveButton.disabled = true;
  proveButton.querySelector("span:first-child").textContent = "Searching specifications…";
  statusLine.textContent = `Trying up to ${totalSupports.toLocaleString()} donor combinations across ${settings.datasets.length} dataset${settings.datasets.length === 1 ? "" : "s"}…`;
  await new Promise((resolve) => window.setTimeout(resolve, 20));
  try {
    const result = search(target, eventYear, settings);
    render(result);
    if (scroll) $("#results").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) {
    statusLine.textContent = error.message;
    statusLine.classList.add("error");
  } finally {
    proveButton.disabled = false;
    proveButton.querySelector("span:first-child").textContent = "Manufacture proof";
  }
}

async function initialize() {
  try {
    if (!window.GRIER_DATA?.datasets) throw new Error("The bundled data script is missing.");
    state.data = window.GRIER_DATA;
    state.countries = new Map(state.data.countries.map((country) => [country.code, country]));
    state.panels = hydratePanels(state.data, state.countries);
    countrySelect.replaceChildren(...state.data.countries.map((country) => {
      const option = document.createElement("option");
      option.value = country.code;
      option.textContent = country.name;
      option.selected = country.code === "IND";
      return option;
    }));
    yearInput.max = String(Math.max(...[...state.panels.values()].map((panel) => panel.lastYear - 1)));
    countrySelect.disabled = false;
    proveButton.disabled = false;
    updateEventSuggestions({ prefill: true });
    updateSearchBudget();
    const coverageStart = Math.min(...[...state.panels.values()].map((panel) => panel.firstYear));
    const coverageEnd = Math.max(...[...state.panels.values()].map((panel) => panel.lastYear));
    statusLine.textContent = `${state.data.countries.length} harmonized countries ready · four sources · ${coverageStart}–${coverageEnd}`;
    await handleSubmit(null, { scroll: false });
  } catch (error) {
    statusLine.textContent = `The data panels could not be loaded. ${error.message}`;
    statusLine.classList.add("error");
  }
}

form.addEventListener("submit", handleSubmit);
$("#reroll-button").addEventListener("click", renderHeadlines);
yearInput.addEventListener("change", () => updateEventSuggestions({ prefill: true }));
document.querySelectorAll(".preset-button").forEach((button) => {
  button.addEventListener("click", () => applyPreset(button.dataset.preset));
});
[donorCountInput, screenedCountInput, preYearsInput, postYearsInput, pickingRuleInput].forEach((input) => {
  input.addEventListener("change", updateSearchBudget);
});
document.querySelectorAll('input[name="dataset"]').forEach((input) => {
  input.addEventListener("change", updateSearchBudget);
});
initialize();
