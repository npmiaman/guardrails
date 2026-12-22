import { GROUPS } from "./config.ts";
import { toDay, weekday } from "./dates.ts";
import { stageOf, type Stage } from "./stages.ts";
import type { Group, Incident } from "./types.ts";

/** Filters that match one field of an incident. */
export type Field = "offence" | "station" | "street" | "area";
/** Lower case, no accents or punctuation, so that spellings can be compared. */
export const plain = (s: string) => s.toLowerCase().normalize("NFD").replace(/[\u0300-\u036f.'’]/g, "").replace(/[^a-z0-9]+/g, " ").trim();
export const FIELDS: Field[] = ["offence", "station", "street", "area"];

export type FilterState = Record<Field, string> & {
  /** Counted back from the last day in the data. 0 means everything. */
  days: number;
  /** Only the newest this many, after the other filters. 0 for all of them. */
  latest: number;
  groups: Group[];
  detected: "" | "yes" | "no";
  /** Where the case stands now, for data that records stages. */
  stage: "" | Stage;
  /** First hour, and the hour it ends before. Runs over midnight when the second is smaller. */
  hours: [from: number, to: number] | null;
  /** Monday is 0. Empty means every day. */
  weekdays: number[];
};
export const START: FilterState = { days: 90, latest: 0, groups: GROUPS.map((g) => g.id), offence: "", station: "", street: "", area: "", detected: "", stage: "", hours: null, weekdays: [] };
/** What the map opens on: a handful of the newest, so the first screen is readable. Questions still search every day kept. */
export const FIRST: FilterState = { ...START, latest: 6 };

/** The newest `count` incidents, newest first. */
export const newest = <T extends { date: string; time: string | null }>(list: T[], count: number) =>
  [...list].sort((a, b) => `${b.date} ${b.time ?? ""}`.localeCompare(`${a.date} ${a.time ?? ""}`)).slice(0, count);

export const TIMES: { label: string; hours: [number, number] }[] = [
  { label: "Morning", hours: [5, 12] },
  { label: "Afternoon", hours: [12, 17] },
  { label: "Evening", hours: [17, 21] },
  { label: "Night", hours: [21, 5] },
];
export const WORKDAYS = [0, 1, 2, 3, 4];
export const WEEKEND = [5, 6];

export const inHours = (hour: number, [from, to]: [number, number]) => (from < to ? hour >= from && hour < to : hour >= from || hour < to);
/** "Mahatma Gandhi Road" also stands for that road in each neighbourhood it runs through. The map spells some names two ways, such as "Lane" and "lane". */
export const onStreet = (street: string, wanted: string) => street === wanted || plain(wanted.includes(", ") ? street : street.split(", ")[0]) === plain(wanted);

/** Whether an incident passes every filter but the period, or every one but `skip`. */
export function passes(i: Incident, f: FilterState, skip?: Field | "groups" | "stage"): boolean {
  return (skip === "groups" || f.groups.includes(i.group))
    && (!f.detected || i.detected === (f.detected === "yes"))
    && (skip === "stage" || !f.stage || stageOf(i) === f.stage)
    && (!f.hours || (i.time !== null && inHours(+i.time.slice(0, 2), f.hours)))
    && (!f.weekdays.length || f.weekdays.includes(weekday(toDay(i.date))))
    && FIELDS.every((k) => k === skip || !f[k] || (k === "street" ? onStreet(i.street, f.street) : i[k] === f[k]));
}

export const isFiltered = (f: FilterState) => JSON.stringify({ ...f, days: 0, latest: 0 }) !== JSON.stringify({ ...START, days: 0 });
