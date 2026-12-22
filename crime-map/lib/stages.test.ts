import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import type { Station, StreetData } from "./geo.ts";
import { sampleDataset } from "./sample.ts";
import { STAGES, solved, stageOf, stepsFor } from "./stages.ts";

const read = (name: string) => JSON.parse(readFileSync(new URL(`../public/geo/${name}`, import.meta.url), "utf8"));
const sample = sampleDataset(read("streets.json") as StreetData, read("stations.json") as Station[]);

test("every sample case has steps that agree with its outcome", () => {
  for (const i of sample.incidents) {
    const steps = i.steps!;
    // Every case starts the day it happened. Only an undetected one can still be waiting for its FIR.
    assert.equal(steps[0].date, i.date, i.id);
    assert.ok(steps[0].stage === "FIR registered" || (steps[0].stage === "FIR not registered" && !i.detected), i.id);
    for (let k = 1; k < steps.length; k++) {
      assert.ok(steps[k].date >= steps[k - 1].date, i.id);
      assert.ok(STAGES.indexOf(steps[k].stage) > STAGES.indexOf(steps[k - 1].stage), i.id);
    }
    assert.ok(steps.at(-1)!.date <= sample.through, i.id);
    // A detected case is detained the day it happened, as its replay shows.
    assert.equal(steps.some((s) => s.stage === "Accused arrested" && s.date === i.date), i.detected, i.id);
    assert.equal(solved(stageOf(i)!), i.detected, i.id);
  }
});

test("the sample has cases at every stage", () => {
  const seen = new Set(sample.incidents.map((i) => stageOf(i)));
  for (const stage of STAGES) assert.ok(seen.has(stage), stage);
});

test("nothing is made after the last day", () => {
  const draw = () => 0.99;
  assert.deepEqual(stepsFor("2026-12-20", false, "2026-12-20", draw), [{ stage: "FIR registered", date: "2026-12-20" }]);
  assert.deepEqual(stepsFor("2026-12-19", true, "2026-12-20", draw).map((s) => s.stage), ["FIR registered", "Suspect identified", "Accused arrested"]);
  // A complaint still waiting for its FIR stays at that.
  assert.deepEqual(stepsFor("2026-12-01", false, "2026-12-20", () => 0.1), [{ stage: "FIR not registered", date: "2026-12-01" }]);
  assert.deepEqual(stepsFor("2026-09-01", true, "2026-12-20", () => 0).slice(-2), [{ stage: "Charge-sheet filed", date: "2026-09-21" }, { stage: "Trial in court", date: "2026-10-01" }]);
});

test("the stage filter keeps only cases standing at that stage", async () => {
  const { START, passes, isFiltered } = await import("./filters.ts");
  const { scopeText } = await import("./answer.ts");
  const incident = sample.incidents[0] as Parameters<typeof passes>[0];
  const now = stageOf(incident)!;
  const other = STAGES.find((s) => s !== now)!;
  assert.ok(passes(incident, { ...START, stage: now }));
  assert.ok(!passes(incident, { ...START, stage: other }));
  assert.ok(passes(incident, { ...START, stage: other }, "stage"));
  assert.ok(isFiltered({ ...START, stage: now }) && !isFiltered(START));
  assert.equal(scopeText({ ...START, stage: "Suspect identified" }, "", 30), 'at the stage "Suspect identified" in the last 30 days');
});
