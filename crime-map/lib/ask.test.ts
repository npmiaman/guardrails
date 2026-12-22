import assert from "node:assert/strict";
import test from "node:test";
import { answer, busiestHours, crimeText, scopeText } from "./answer.ts";
import { readQuestion, type Vocabulary } from "./ask.ts";
import { FIRST, START, inHours, isFiltered, newest, passes } from "./filters.ts";
import type { Incident } from "./types.ts";

const words: Vocabulary = {
  offences: ["Theft", "Motor vehicle theft", "House-breaking", "Robbery", "Chain snatching", "Snatching", "Murder", "Attempt to murder", "Dacoity", "Extortion", "Rioting"],
  cases: ["SAMPLE-0283"],
  places: [
    { kind: "Landmark", name: "Rajawadi Hospital" }, { kind: "Landmark", name: "Somaiya Vidyavihar University" }, { kind: "Landmark", name: "Ghatkopar" }, { kind: "Landmark", name: "Vidyavihar" },
    { kind: "Police station", name: "Ghatkopar" }, { kind: "Police station", name: "Tilak Nagar" },
    { kind: "Neighbourhood", name: "Tilak Nagar" }, { kind: "Neighbourhood", name: "Ghatkopar West" },
    { kind: "Street", name: "Mahatma Gandhi Road, Kapol Wadi" }, { kind: "Street", name: "Mahatma Gandhi Road, Neelkanth Colony" }, { kind: "Street", name: "Road No. 4, Pestom Sagar Colony" },
  ],
};
const read = (q: string) => readQuestion(q, words);

test("a full question becomes filters and the kind of answer", () => {
  const r = read("Where did robberies happen at night in the last 30 days?");
  assert.deepEqual([r.show, r.by, r.view], ["where", "street", "streets"]);
  assert.deepEqual(r.part, { days: 30, offence: "Robbery", hours: [21, 5] });
  assert.deepEqual(r.unused, []);
});

test("offences are told apart", () => {
  const cases: [string, string][] = [["attempted murders", "Attempt to murder"], ["murders", "Murder"], ["bike thefts", "Motor vehicle theft"], ["motor vehicle theft", "Motor vehicle theft"], ["thefts", "Theft"], ["burglaries", "House-breaking"], ["house-breaking", "House-breaking"], ["chain snatching", "Chain snatching"], ["snatchings", "Snatching"]];
  for (const [q, offence] of cases) { const r = read(q); assert.equal(r.part.offence, offence, q); assert.deepEqual(r.unused, [], q); }
});

test("a crime with one wrong letter is still that crime", () => {
  for (const [q, offence] of [["robery in Tilak Nagar", "Robbery"], ["tehfts", "Theft"], ["murdr", "Murder"], ["burgalries", "House-breaking"]]) assert.equal(read(q).part.offence, offence, q);
  assert.equal(read("robberies there").part.offence, "Robbery");
  assert.equal(read("write me a letter").part.offence, undefined);
});

test("places are found by name, short name or part of a name", () => {
  assert.deepEqual(read("thefts near Rajawadi Hospital").place, { kind: "Landmark", name: "Rajawadi Hospital" });
  assert.deepEqual(read("thefts on MG road").place, { kind: "Street", name: "Mahatma Gandhi Road" });
  assert.equal(read("thefts on Mahatma Gandhi Road, Kapol Wadi").place?.name, "Mahatma Gandhi Road, Kapol Wadi");
  assert.equal(read("crimes around somaiya").place?.name, "Somaiya Vidyavihar University");
  assert.deepEqual(read("incidents in Tilak Nagar").place, { kind: "Neighbourhood", name: "Tilak Nagar" });
  assert.deepEqual(read("incidents at Tilak Nagar police station").place, { kind: "Police station", name: "Tilak Nagar" });
  assert.equal(read("Ghatkopar West").place?.name, "Ghatkopar West");
  assert.equal(read("Road No 4").place?.name, "Road No. 4");
  assert.equal(read("how many crimes in Vidyavihar").place, null);
  assert.equal(read("crimes in Ghatkopar").place?.kind, "Police station");
  assert.deepEqual([read("crimes against university students").place, read("theft by somaiya students").place], [null, null]);
  assert.equal(read("thefts near Vidyavihar station").place?.name, "Vidyavihar");
});

test("what it cannot use is reported, not guessed at", () => {
  assert.deepEqual(read("robberies by teenagers").unused, ["teenagers"]);
  const vague = read("thefts near a hospital");
  assert.equal(vague.place, null);
  assert.deepEqual(vague.unused, ["hospital"]);
  assert.deepEqual(read("robberies and thefts").unused, ["thefts"]);
  for (const q of ["crimes that are not theft", "all except robbery", "crimes outside Tilak Nagar", "non-violent crimes", "which is the safest area", "thefts yesterday", "robberies in November", "thefts last Friday", "thefts last night", "rape cases", "how many police stations are there"]) assert.ok(read(q).cannot, q);
  for (const q of ["thefts not solved", "thefts last 7 days", "thefts tonight", "which area has the most crimes"]) assert.equal(read(q).cannot, null, q);
  assert.deepEqual(read("violent thefts").unused, ["violent"]);
  assert.deepEqual(read("compare theft and robbery").others, ["theft"]);
  assert.equal(read("hello").understood, false);
  assert.equal(read("good morning").understood, false);
  assert.equal(read("write me a poem").understood, false);
});

test("times, days and status", () => {
  assert.deepEqual(read("thefts between 8 and 11 pm").part.hours, [20, 23]);
  assert.deepEqual(read("thefts from 20:00 to 02:00").part.hours, [20, 2]);
  assert.deepEqual(read("thefts after 9pm").part.hours, [21, 5]);
  assert.deepEqual(read("thefts before 5 am").part.hours, [0, 5]);
  assert.deepEqual(read("thefts after 3 am").part.hours, [3, 24]);
  assert.deepEqual(read("where should I be tonight").part.hours, [21, 5]);
  const ranges: [string, [number, number]][] = [["between 11 and 1 pm", [11, 13]], ["between 10 and 2 am", [22, 2]], ["from 9am to 5", [9, 17]], ["from 9 to 5pm", [9, 17]], ["between 5 pm and 8", [17, 20]], ["after midnight", [0, 5]], ["during the day", [5, 21]], ["in the evening or at night", [17, 5]]];
  ranges.push(["at 9pm", [21, 22]], ["at noon", [12, 13]], ["after 10 at night", [22, 5]]);
  for (const [q, hours] of ranges) assert.deepEqual(read(`thefts ${q}`).part.hours, hours, q);
  assert.deepEqual(read("thefts in the morning or evening").unused, ["evening"]);
  assert.deepEqual(read("thefts between Monday and Friday").part.weekdays, [0, 1, 2, 3, 4]);
  assert.deepEqual(read("weekends and Fridays").part.weekdays, [4, 5, 6]);
  assert.equal(read("thefts in the last two weeks").part.days, 14);
  assert.equal(read("crimes in the last 24 hours").part.days, 1);
  for (const q of ["how many thefts are not solved?", "open cases", "thefts never solved", "murders that aren't solved"]) assert.equal(read(q).part.detected, "no", q);
  assert.equal(read("what is the most common time for robbery").show, "when");
  assert.deepEqual([read("last murder").show, read("where was the last robbery").show], ["list", "list"]);
  assert.deepEqual(read("crimes on Sat").part.weekdays, [5]);
  assert.equal(read("I wanted to know how many thefts there were").part.detected, undefined);
  assert.equal(read("thefts last 9 days").part.hours, undefined);
  assert.deepEqual(read("thefts on weekends").part.weekdays, [5, 6]);
  assert.equal(read("unsolved robberies").part.detected, "no");
  assert.equal(read("solved robberies").part.detected, "yes");
  const rate = read("How many thefts are solved?");
  assert.deepEqual([rate.show, rate.part.detected], ["status", undefined]);
  assert.equal(read("Who is still at large?").show, "suspects");
  assert.equal(read("How does this week compare?").show, "trend");
});

test("follow-ups narrow, new questions start again, a case number opens the case", () => {
  assert.ok(read("only at night").refine && read("what about robberies").refine);
  assert.ok(!read("robberies at night").refine);
  assert.ok(read("robberies there").refine && read("in Tilak Nagar").refine && read("at night?").refine && !read("crimes in Tilak Nagar").refine);
  for (const q of ["open sample-0283", "open case SAMPLE-0283.", "sample 0283"]) assert.equal(read(q).caseNumber, "SAMPLE-0283", q);
});

const incident = (over: Partial<Incident>): Incident => ({ id: "1", caseNumber: "1", offence: "Theft", detail: "", group: "property", date: "2026-12-19", time: "22:10", lat: 1, lng: 1, address: "", place: "", station: "", detected: false, street: "Hill Road, Bandra", stretch: 0, area: "Bandra", ward: "", ...over });

test("filters over midnight, by weekday and by the whole of a street", () => {
  assert.ok(inHours(23, [21, 5]) && inHours(4, [21, 5]) && !inHours(5, [21, 5]) && !inHours(12, [21, 5]));
  assert.ok(passes(incident({}), { ...START, hours: [21, 5], weekdays: [5], street: "Hill Road" }));
  assert.ok(!passes(incident({ time: null }), { ...START, hours: [21, 5] }));
  assert.ok(!passes(incident({}), { ...START, street: "Hill" }));
  assert.ok(passes(incident({ street: "Hill lane, Bandra" }), { ...START, street: "Hill Lane" }));
  assert.ok(!isFiltered({ ...START, days: 7 }) && isFiltered({ ...START, hours: [21, 5] }));
});

test("answers say what was counted", () => {
  assert.equal(crimeText({ ...START, groups: ["people"], detected: "no" }, 2), "undetected incidents against people");
  assert.equal(scopeText({ ...START, hours: [21, 5], weekdays: [5, 6] }, "in Bandra", 30), "in Bandra between 21:00 and 05:00 on weekends in the last 30 days");
  const counted = [incident({}), incident({ id: "2", time: "23:00" }), incident({ id: "3", street: "Link Road, Bandra", time: "09:00" })];
  assert.deepEqual(busiestHours(counted), { from: 20, count: 2, known: 3 });
  const facts = { counted, filters: START, where: "in Bandra", days: 30, change: { days: 7, now: 1, before: 2 }, followed: 0 };
  assert.equal(answer("where", "street", facts).lead, "Hill Road in Bandra has the most, with 2.");
  assert.match(answer("where", "street", facts).rest, /Too few to show a pattern/);
  assert.equal(answer("trend", "street", facts).lead, "The last 7 days had 1, 1 fewer than the 7 days before.");
  assert.equal(answer("status", "street", facts).lead, "0% are detected: 0 of 3.");
  assert.match(answer("count", "street", { ...facts, counted: [] }).lead, /^No incidents in Bandra/);
});

test("the map can show only the newest few", () => {
  const at = (date: string, time: string | null) => ({ date, time });
  const list = [at("2026-12-01", "09:00"), at("2026-12-03", null), at("2026-12-03", "22:10"), at("2026-11-30", "23:59")];
  assert.deepEqual(newest(list, 2), [at("2026-12-03", "22:10"), at("2026-12-03", null)]);
  assert.equal(newest(list, 9).length, 4);
  assert.ok(!isFiltered(FIRST));
});

test("stages are read from everyday words", () => {
  const cases: [string, string][] = [
    ["thefts where the FIR is not registered", "FIR not registered"], ["cases with no FIR yet", "FIR not registered"], ["complaints without an FIR", "FIR not registered"],
    ["robberies under investigation", "Under investigation"], ["cases being investigated in Tilak Nagar", "Under investigation"],
    ["thefts with suspect identified", "Suspect identified"], ["cases where the suspect is known", "Suspect identified"],
    ["cases awaiting charge sheet", "Accused arrested"], ["charge-sheeted robberies", "Charge-sheet filed"], ["thefts where the chargesheet is filed", "Charge-sheet filed"],
    ["murders in court", "Trial in court"], ["cases on trial", "Trial in court"],
    ["cases closed as undetected", "Closed, undetected"], ["just registered cases", "FIR registered"],
  ];
  for (const [q, stage] of cases) {
    const r = read(q);
    assert.equal(r.part.stage, stage, q);
    assert.deepEqual([r.unused, r.cannot], [[], null], q);
  }
  // Words that only sound like a stage are not one.
  for (const q of ["give me a summary of thefts", "which station is investigating the most robberies"]) assert.equal(read(q).part.stage, undefined, q);
  assert.equal(read("A-summary cases").part.stage, "Closed, undetected");
  // The usual way of saying how many cases there are is not a stage.
  assert.equal(read("how many FIRs were registered in Ghatkopar").part.stage, undefined);
  assert.deepEqual(read("how many FIRs were registered in Ghatkopar").unused, []);
});

test("arrests mean detected, and a stage overrides a status that contradicts it", () => {
  for (const q of ["arrested robbery cases", "robberies where the accused was arrested", "cases with arrests"]) assert.equal(read(q).part.detected, "yes", q);
  for (const q of ["thefts where nobody was arrested", "robberies with no arrests", "cases not arrested yet"]) assert.equal(read(q).part.detected, "no", q);
  assert.deepEqual(read("undetected thefts under investigation").part, { detected: "no", stage: "Under investigation", offence: "Theft" });
  assert.equal(read("solved cases under investigation").part.detected, undefined);
  assert.equal(read("what share of robberies are arrested").show, "status");
  assert.equal(read("how many thefts were arrested").show, "status");
});

test("a question about stages splits by stage, and data without stages says so", () => {
  for (const q of ["what stage are robberies at?", "thefts by stage", "investigation status in Ghatkopar"]) assert.equal(read(q).show, "stage", q);
  assert.match(readQuestion("thefts under investigation", { ...words, stages: false }).cannot!, /no investigation stages/);
  const staged = (stage: string, over: Partial<Incident> = {}) => incident({ ...over, steps: [{ stage: stage as never, date: "2026-12-19" }] });
  const counted = [staged("Under investigation"), staged("Under investigation"), staged("Suspect identified")];
  const r = answer("stage", "street", { counted, filters: START, where: "", days: 30, change: null, followed: 0 });
  assert.equal(r.lead, "Most stand at “Under investigation”: 2 of 3.");
  assert.match(r.rest, /^Then 1 at “Suspect identified”\./);
});
