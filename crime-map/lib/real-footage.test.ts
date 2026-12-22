import { test } from "node:test";
import assert from "node:assert/strict";
import { clipSecond, onPicture, planFor, posterOf, type Footage, type Want } from "./real-footage.ts";

const footage: Footage = {
  credits: {},
  clips: {
    G436: { source: "meva", kind: "street", seconds: 85 },
    "ucf-burglary017": { source: "ucf", kind: "Burglary", seconds: 40, crime: [3, 18] },
    "ucf-stealing019": { source: "ucf", kind: "Stealing", seconds: 60, crime: [3, 33] },
    "ucf-arrest001": { source: "ucf", kind: "Arrest", seconds: 30, crime: [3, 13] },
  },
};
const want = (offence: string | null, part: Want["part"], key = "SAMPLE-0283"): Want => ({ key, offence, part });

test("every case plays a real video of its kind of crime, or none", () => {
  assert.equal(planFor(want("House-breaking", { scene: 0, of: 3 }), null), null, "no videos made here: no footage, nothing drawn");
  assert.equal(planFor(want("House-breaking", { scene: 0, of: 3 }), footage)?.clip, "ucf-burglary017");
  assert.equal(planFor(want("Theft", { scene: 0, of: 3 }), footage)?.clip, "ucf-stealing019");
  assert.equal(planFor(want("Murder", { scene: 0, of: 3 }), footage), null, "killings are never shown");
  assert.equal(planFor(want("Extortion", { scene: 0, of: 2 }), footage), null);
  assert.equal(planFor(want("House-breaking", { detained: true }), footage)?.clip, "ucf-arrest001");
});

test("the steps at the scene share out the annotated crime, and later steps follow it", () => {
  const steps = [0, 1, 2].map((scene) => planFor(want("House-breaking", { scene, of: 3 }), footage)!);
  assert.deepEqual(steps.map((p) => p.from), [3, 8, 13]);
  assert.ok(steps.every((p) => p.to <= 40 && p.to > p.from));
  const after = [0, 1, 2].map((k) => planFor(want("House-breaking", { after: k }), footage)!);
  assert.ok(after.every((p) => p.from >= 18 && p.to <= 40), "after the crime, inside the video");
  assert.equal(clipSecond(steps[1], 2), 10);
  assert.equal(clipSecond(steps[1], 99), steps[1].to, "never past its part");
  assert.equal(posterOf(steps[1]), "/footage/ucf-burglary017-05.jpg");
  assert.deepEqual(planFor(want("Theft", { after: 1 }), footage), planFor(want("Theft", { after: 1 }), footage));
});

test("a camera loops real street footage, whatever the time", () => {
  const camera = planFor(want(null, { camera: "OSM-022" }, "camera:OSM-022"), footage)!;
  assert.equal(camera.clip, "G436");
  assert.ok(camera.loop);
  assert.equal(clipSecond(camera, 85 * 3 + 7), 7);
});

test("each picture says where it really comes from", () => {
  assert.match(onPicture(footage.clips["ucf-burglary017"]).join(" "), /Real CCTV of a burglary, UCF-Crime.*Not this incident/);
  assert.match(onPicture(footage.clips.G436).join(" "), /MEVA.*blurred.*Not this camera/);
});
