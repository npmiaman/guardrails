import assert from "node:assert/strict";
import test from "node:test";
import { allowed, backToBack, CLIP_GAP_S, CLIP_KINDS, clipLength, filmClock, fromOwnPage, isUpload, kindOf, legsOf, lookFor, nextUrl, sureness } from "./engine.ts";

test("only the addresses the demo page needs are passed on", () => {
  for (const p of ["state", "view/G436", "crop/G341/73"]) assert.ok(allowed("GET", p.split("/")), p);
  for (const p of ["mark/G436", "cases/1/judge", "cases/1/close", "cases/2/offence", "alerts/3", "film/restart", "errors/acknowledge"]) assert.ok(allowed("POST", p.split("/")), p);
  for (const p of ["", "docs", "openapi.json", "static/x", "mark/G436", "view/..", "view/a/../../state"]) assert.ok(!allowed("GET", p.split("/")), p);
  assert.ok(!allowed("DELETE", ["state"]));
  assert.ok(!allowed("POST", ["view", "x/../../mark/G436"]));
});

test("clips of your own: up to four, each sent whole", () => {
  for (const p of ["clips/1", "clips/4", "film/use"]) assert.ok(allowed("POST", p.split("/")) && !allowed("GET", p.split("/")), p);
  for (const p of ["clips/0", "clips/5", "clips/1/x", "clips", "clips/..", "film/sample"]) assert.ok(!allowed("POST", p.split("/")), p);
  assert.ok(isUpload(["clips", "2"]) && !isUpload(["film", "use"]) && !isUpload(["clips", "9"]));
  assert.equal(kindOf("IMG_0042.MOV"), "mov");
  assert.ok(!CLIP_KINDS.includes(kindOf("notes.txt")));
});

test("clips filmed one after another follow each other, a moment apart", () => {
  assert.deepEqual(backToBack([5, 30, 12], 10), [0, 15, 55]);
  assert.deepEqual(backToBack([8]), [0]);
  assert.deepEqual(backToBack([5, 30]), [0, 5 + CLIP_GAP_S]);
  assert.equal(clipLength(125.2), "2:05");
  assert.equal(clipLength(null), "");
});

test("only this computer and this site's own page may use the engine", () => {
  assert.ok(fromOwnPage("GET", "localhost:3000", null));
  assert.ok(fromOwnPage("POST", "localhost:3000", "http://localhost:3000"));
  assert.ok(!fromOwnPage("GET", "192.168.1.5:3000", null));
  assert.ok(!fromOwnPage("GET", "localhost.evil.example", null));
  assert.ok(!fromOwnPage("GET", null, null));
  assert.ok(!fromOwnPage("POST", "localhost:3000", "http://evil.example"));
  assert.ok(!fromOwnPage("POST", "localhost:3000", null));
});

test("when to look at a camera", () => {
  assert.equal(lookFor({ from: 120, to: 480 }, 0), "In 2 to 8 min");
  assert.equal(lookFor({ from: 120, to: 480 }, 180), "Now, up to 5 min");
  assert.equal(lookFor({ from: 120, to: 480 }, 600), "Should have passed already");
  assert.equal(lookFor({ from: 100, to: 130 }, 0), "In about 2 min");
});

test("the question put to the predictor", () => {
  assert.equal(nextUrl([{ cam: "CAM-001", at: 0 }, { cam: "CAM-002", at: 90 }], 60, "walk", null), "next?seen=CAM-001%400%2CCAM-002%4090&waited=60&mode=walk");
  assert.ok(nextUrl([{ cam: "CAM-001", at: 0 }], 0, "vehicle", 90).endsWith("&heading=90"));
  assert.ok(allowed("GET", ["next"]) && !allowed("POST", ["next"]));
});

test("a trip to learn from, with the direction they left each camera in", () => {
  assert.deepEqual(legsOf([{ cam: "A", at: 0, left: 90 }, { cam: "B", at: 60 }, { cam: "C", at: 200, left: 10 }]), [["A", "B", 60, 90], ["B", "C", 140, null]]);
  assert.deepEqual(legsOf([{ cam: "A", at: 0 }]), []);
  for (const p of ["next/learn", "witness"]) assert.ok(allowed("POST", p.split("/")) && !allowed("GET", p.split("/")), p);
});

test("words and clock", () => {
  assert.deepEqual([0.95, 0.6, 0.4].map(sureness), ["Strong match", "Likely", "Possible"]);
  assert.equal(filmClock(65.4), "1:05");
});
