import { GROUPS } from "./config.ts";
import { WEEKEND, WORKDAYS, type Field, type FilterState } from "./filters.ts";
import { byHour, rank } from "./stats.ts";
import { shortDate, toDay } from "./dates.ts";
import type { Show } from "./ask.ts";
import { STAGES, stageOf } from "./stages.ts";
import type { Incident } from "./types.ts";

const n = (v: number) => v.toLocaleString("en");
const DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];
export const hourText = (h: number) => `${String(h % 24).padStart(2, "0")}:00`;
const listed = (names: string[]) => (names.length < 2 ? names.join("") : `${names.slice(0, -1).join(", ")} and ${names.at(-1)}`);

/** "Hill Road, Bandra" reads as "Hill Road in Bandra" in a sentence, where the comma would look like a list. */
const inWords = (name: string) => name.replace(", ", " in ");

/** Fewer than this is too few to call a pattern. */
const FEW = 12;

export function weekdaysText(days: number[]): string {
  if (days.join() === WEEKEND.join()) return "weekends";
  if (days.join() === WORKDAYS.join()) return "weekdays";
  return listed(days.map((d) => `${DAY_NAMES[d]}s`));
}

/** "undetected robbery incidents" */
export function crimeText(f: FilterState, count: number): string {
  const incidents = count === 1 ? "incident" : "incidents";
  const status = f.detected === "yes" ? "detected " : f.detected === "no" ? "undetected " : "";
  if (f.offence) return `${status}${f.offence.toLowerCase()} ${incidents}`;
  if (f.groups.length === GROUPS.length || !f.groups.length) return `${status}${incidents}`;
  const only = f.groups.filter((g) => g !== "people");
  if (!only.length) return `${status}${incidents} against people`;
  return f.groups.includes("people") ? `${status}${incidents} against people or ${only.join(" or ")}` : `${status}${only.join(" or ")} ${incidents}`;
}

/** "in Tilak Nagar at night, in the last 30 days". `where` is the place in words. */
export function scopeText(f: FilterState, where: string, days: number): string {
  return [
    where,
    f.station && `recorded by ${f.station} station`,
    f.stage && `at the stage "${f.stage}"`,
    f.hours && `between ${hourText(f.hours[0])} and ${hourText(f.hours[1])}`,
    f.weekdays.length > 0 && `on ${weekdaysText(f.weekdays)}`,
    `in the last ${days === 1 ? "day" : `${days} days`}`,
  ].filter(Boolean).join(" ");
}

export type Facts = {
  /** Incidents that pass every filter, latest first. */
  counted: Incident[];
  filters: FilterState;
  where: string;
  days: number;
  /** The latest stretch of days against the same number before it. Null when the records do not go back far enough. */
  change: { days: number; now: number; before: number } | null;
  /** Suspects being followed on the map. */
  followed: number;
};

function changeText({ days, now, before }: NonNullable<Facts["change"]>): string {
  const against = now === before ? "the same as" : `${n(Math.abs(now - before))} ${now > before ? "more" : "fewer"} than`;
  return `The last ${days} days had ${n(now)}, ${against} the ${days} days before.`;
}

/** The busiest hours in a row, four unless told otherwise. */
export function busiestHours(incidents: Incident[], width = 4): { from: number; count: number; known: number } {
  const hours = Array.from({ length: 24 }, (_, h) => byHour(incidents).reduce((a, day) => a + day[h], 0));
  const known = hours.reduce((a, b) => a + b, 0);
  const windows = hours.map((_, from) => ({ from, count: Array.from({ length: width }, (_, k) => hours[(from + k) % 24]).reduce((a, b) => a + b, 0) }));
  return { ...windows.reduce((a, b) => (b.count > a.count ? b : a)), known };
}

/** One plain answer: the main point, then what supports it. Every number is counted from the records. */
export function answer(show: Show, by: Field, facts: Facts): { lead: string; rest: string } {
  const { counted, filters, where, days, change } = facts;
  const total = counted.length;
  const what = crimeText(filters, total);
  const scope = scopeText(filters, where, days);
  if (!total) return { lead: `No ${crimeText(filters, 0)} ${scope}.`, rest: filters.groups.length ? "Try a longer period, or take off a filter." : "No crime group is ticked." };
  const base = `${n(total)} ${what} ${scope}.`;
  // The filters under the answer show the period and the place, so only the number they leave is repeated.
  const outOf = `Out of ${n(total)} ${what}.`;
  const few = total < FEW ? "Too few to show a pattern." : "";
  const join = (...parts: (string | false | null)[]) => parts.filter(Boolean).join(" ");

  if (show === "where" || show === "what") {
    const field = show === "what" ? "offence" : by;
    const ranked = rank(counted, field);
    if (ranked.length) {
      const best = ranked.filter((r) => r.count === ranked[0].count);
      const lead = best.length > 3
        ? `No one ${field} stands out: ${best.length} ${field}s have ${n(best[0].count)} each.`
        : best.length > 1 ? `${listed(best.map((r) => inWords(r.name)))} have the most, with ${n(best[0].count)} each.` : `${inWords(best[0].name)} has the most, with ${n(best[0].count)}.`;
      return { lead, rest: join(outOf, few) };
    }
  }
  if (show === "when") {
    // With the time already narrowed, four hours could run outside it.
    const width = filters.hours ? 1 : 4;
    const busy = busiestHours(counted, width);
    if (busy.known) {
      const byWeekday = byHour(counted).map((row, day) => ({ day, count: row.reduce((a, b) => a + b, 0) })).sort((a, b) => b.count - a.count);
      const top = byWeekday.filter((d) => d.count === byWeekday[0].count);
      return {
        lead: `The busiest ${width === 1 ? "hour is" : "four hours are"} ${hourText(busy.from)} to ${hourText(busy.from + width)}, with ${n(busy.count)} of ${n(busy.known)}.`,
        rest: join(top.length <= 3 && !filters.weekdays.length && `${listed(top.map((d) => DAY_NAMES[d.day]))} ${top.length > 1 ? "have" : "has"} the most of any day (${n(top[0].count)}${top.length > 1 ? " each" : ""}).`, busy.known < total && outOf, few),
      };
    }
  }
  if (show === "trend") return { lead: change ? changeText(change) : `${n(total)} ${what}, about ${(total / days).toFixed(1)} a day.`, rest: join(!change && "The records do not go back far enough to compare.", few) };
  if (show === "status") {
    const known = counted.filter((i) => i.detected !== null);
    const yes = known.filter((i) => i.detected).length;
    if (known.length) return { lead: `${Math.round((yes / known.length) * 100)}% are detected: ${n(yes)} of ${n(known.length)}.`, rest: join(known.length < total && outOf, few) };
  }
  if (show === "stage") {
    const stages = STAGES.map((stage) => ({ stage, count: counted.filter((i) => stageOf(i) === stage).length })).filter((s) => s.count).sort((a, b) => b.count - a.count);
    const staged = stages.reduce((a, s) => a + s.count, 0);
    if (staged) {
      const [top, ...rest] = stages;
      return {
        lead: `Most stand at “${top.stage}”: ${n(top.count)} of ${n(staged)}.`,
        rest: join(rest.length > 0 && `Then ${listed(rest.map((s) => `${n(s.count)} at “${s.stage}”`))}.`, staged < total && outOf, few),
      };
    }
  }
  if (show === "suspects") return { lead: `${base[0].toUpperCase()}${base.slice(1)}`, rest: facts.followed ? `The latest ${facts.followed === 1 ? "one is a red dot" : `${facts.followed} are red dots`} on the map.` : "None of these suspects is being followed on the map." };
  if (show === "list") {
    const [i] = counted;
    return { lead: `The latest is ${i.offence.toLowerCase()} on ${shortDate(toDay(i.date))}${i.time ? ` at ${i.time}` : ""}${i.street ? `, ${i.street}` : ""}.`, rest: outOf };
  }
  return { lead: base, rest: few || (change ? changeText(change) : "") };
}
