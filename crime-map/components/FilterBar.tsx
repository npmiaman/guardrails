"use client";

import { Check, ChevronDown, ListFilter, X } from "lucide-react";
import { useId, type CSSProperties, type ReactNode } from "react";
import { hourText, weekdaysText } from "@/lib/answer";
import { GROUPS, RANGES } from "@/lib/config";
import { START, TIMES, WEEKEND, WORKDAYS, type Field, type FilterState } from "@/lib/filters";
import { solved, type Stage } from "@/lib/stages";
import type { Ranked } from "@/lib/stats";
import { Button } from "./ui/button";
import { Checkbox } from "./ui/checkbox";
import { NativeSelect, NativeSelectOption } from "./ui/native-select";
import { Popover, PopoverClose, PopoverContent, PopoverTrigger } from "./ui/popover";
import { Switch } from "./ui/switch";

type Props = {
  filters: FilterState;
  /** What each list can offer, with counts that ignore the list's own filter. */
  ranked: Record<Field, Ranked[]> | null;
  /** Stages cases stand at, in order, with counts that ignore the stage filter. Empty when the data has none. */
  stages: Ranked[] | null;
  groupCounts: number[] | null;
  /** How many incidents pass every filter. */
  counted: number;
  imported: boolean;
  /** The last day in the records, which every period counts back from. */
  through: string;
  onlyInView: boolean;
  /** Words for the pin, which already limits the figures to its circle. */
  pinned: string;
  onChange: (part: Partial<FilterState>) => void;
  onPlace: (field: "street" | "area", name: string) => void;
  onOnlyInView: (on: boolean) => void;
  onUnpin: () => void;
  onClear: () => void;
};

type Option = { value: string; label: string; note?: string };
/** A filter with one choice. The same one is shown as a pill in front and as a line under All filters. */
type Choice = { name: string; value: string; options: Option[]; pick: (value: string) => void };

const spanText = ([from, to]: [number, number]) => `${hourText(from)} to ${hourText(to)}`;
const capital = (s: string) => s[0].toUpperCase() + s.slice(1);
const numbers = (value: string) => value.split(",").map(Number);
/** Whether a status and a stage can never both hold, such as detected and under investigation. */
const clashes = (detected: string, stage: string) => Boolean(detected && stage) && solved(stage as Stage) !== (detected === "yes");
const labelOf = ({ value, options }: Choice) => (value ? options.find((o) => o.value === value)?.label ?? value : "");

/** A filter in front: its name while it is off, its value once it is on. */
function Pill({ name, value, on, className, children }: { name: string; value: string; on: boolean; className?: string; children: ReactNode }) {
  return (
    <Popover>
      <PopoverTrigger className={on ? "pill on" : "pill"} aria-label={value ? `${name}: ${value}` : name}><span>{value || name}</span><ChevronDown /></PopoverTrigger>
      <PopoverContent className={className}>{children}</PopoverContent>
    </Popover>
  );
}

/** The options of a pill's menu. */
function Menu({ choice: { value, options, pick }, any = true }: { choice: Choice; any?: boolean }) {
  return [...(any ? [{ value: "", label: "Any" } as Option] : []), ...options].map((o) => (
    <PopoverClose asChild key={o.value}>
      <button type="button" className="choice" aria-pressed={value === o.value} onClick={() => pick(o.value)}>
        <span>{o.label}</span>{o.note && <span className="num muted">{o.note}</span>}<Check className={value === o.value ? undefined : "invisible"} />
      </button>
    </PopoverClose>
  ));
}

/** A short choice under All filters, with every option in sight. */
function Buttons({ choice: { name, value, options, pick }, any = true }: { choice: Choice; any?: boolean }) {
  const id = useId();
  return (
    <div role="group" aria-labelledby={id}>
      <h3 id={id}>{name}</h3>
      <div className="filter-buttons">{[...(any ? [{ value: "", label: "Any" }] : []), ...options].map((o) => <button key={o.value} type="button" aria-pressed={value === o.value} onClick={() => pick(o.value)}>{o.label}</button>)}</div>
    </div>
  );
}

/** A long choice under All filters. */
function Line({ choice: { name, value, options, pick } }: { choice: Choice }) {
  return (
    <label className="filter-line"><span>{name}</span>
      <NativeSelect className="w-56" value={value} onChange={(e) => pick(e.target.value)}>
        <NativeSelectOption value="">Any</NativeSelectOption>
        {options.map((o) => <NativeSelectOption key={o.value} value={o.value}>{o.label}{o.note && ` (${o.note})`}</NativeSelectOption>)}
      </NativeSelect>
    </label>
  );
}

/** The filters used most, each with its own menu, and one menu with all of them. */
export function FilterBar({ filters: f, ranked, stages, groupCounts, counted, imported, through, onlyInView, pinned, onChange, onPlace, onOnlyInView, onUnpin, onClear }: Props) {
  /** Adds what is chosen now, when a question or an earlier filter chose something the list does not have. */
  const withOwn = (options: Option[], value: string, label = value) => (value && !options.some((o) => o.value === value) ? [...options, { value, label }] : options);
  const list = (field: Field) => withOwn((ranked?.[field] ?? []).map((r) => ({ value: r.name, label: r.name, note: r.count.toLocaleString("en") })), f[field]);
  const days = (value: number[]) => ({ value: String(value), label: capital(weekdaysText(value)) });

  const period: Choice = {
    name: "Period", value: f.latest ? `latest${f.latest}` : String(f.days),
    pick: (v) => onChange(v.startsWith("latest") ? { latest: Number(v.slice(6)), days: START.days } : { days: Number(v), latest: 0 }),
    options: [...(imported ? [] : [{ value: "latest6", label: "Latest 6" }]), ...[...new Set([...RANGES, f.days])].filter(Boolean).sort((a, b) => a - b).map((r) => ({ value: String(r), label: `Last ${r} days` })), ...(imported ? [{ value: "0", label: "All dates" }] : [])],
  };
  const offence: Choice = { name: "Offence", value: f.offence, options: list("offence"), pick: (v) => onChange({ offence: v, groups: START.groups }) };
  const time: Choice = {
    name: "Time of day", value: String(f.hours ?? ""), pick: (v) => onChange({ hours: v ? (numbers(v) as [number, number]) : null }),
    options: withOwn(TIMES.map((t) => ({ value: String(t.hours), label: t.label, note: spanText(t.hours) })), String(f.hours ?? ""), f.hours ? spanText(f.hours) : ""),
  };
  const weekday: Choice = {
    name: "Day of week", value: String(f.weekdays), pick: (v) => onChange({ weekdays: v ? numbers(v) : [] }),
    options: withOwn([{ value: String(WORKDAYS), label: "Weekdays" }, { value: String(WEEKEND), label: "Weekends" }, ...[...WORKDAYS, ...WEEKEND].map((d) => days([d]))], String(f.weekdays), f.weekdays.length ? days(f.weekdays).label : ""),
  };
  const status: Choice = { name: "Status", value: f.detected, options: [{ value: "yes", label: "Detected" }, { value: "no", label: "Undetected" }], pick: (v) => onChange({ detected: v as FilterState["detected"], ...(clashes(v, f.stage) ? { stage: "" } : {}) }) };
  const stage: Choice = {
    name: "Stage", value: f.stage, pick: (v) => onChange({ stage: v as FilterState["stage"], ...(clashes(f.detected, v) ? { detected: "" } : {}) }),
    options: withOwn((stages ?? []).map((r) => ({ value: r.name, label: r.name, note: r.count.toLocaleString("en") })), f.stage),
  };
  const area: Choice = { name: "Neighbourhood", value: f.area, options: list("area"), pick: (v) => onPlace("area", v) };
  const street: Choice = { name: "Street", value: f.street, options: list("street"), pick: (v) => onPlace("street", v) };
  const station: Choice = { name: "Police station", value: f.station, options: list("station"), pick: (v) => onChange({ station: v }) };

  const someCrimes = Boolean(f.offence) || f.groups.length !== GROUPS.length;
  const crimeText = f.offence || (someCrimes ? GROUPS.filter((g) => f.groups.includes(g.id)).map((g) => g.label).join(", ") || "No crimes" : "");
  // Stage only shows for data that records stages, or while it is set.
  const staged = Boolean(f.stage || stages?.length);
  const inFront = [time, weekday, status, ...(staged ? [stage] : []), area, station];
  /** On, but without a pill of their own in front. */
  const others = [
    pinned && { label: pinned, off: onUnpin },
    f.street && { label: f.street, off: () => onPlace("street", "") },
    onlyInView && !pinned && { label: "Map area", off: () => onOnlyInView(false) },
  ].filter((v): v is { label: string; off: () => void } => Boolean(v));
  const count = Number(someCrimes) + inFront.filter((c) => c.value).length + others.length;

  const groups = GROUPS.map((g, i) => (
    <label key={g.id} className="choice">
      {/* The tick box carries the group's colour in the chart, so it doubles as the key. */}
      <Checkbox
        style={{ "--primary": g.color } as CSSProperties}
        checked={f.groups.includes(g.id)}
        onCheckedChange={(ticked) => onChange({ offence: "", groups: GROUPS.map((x) => x.id).filter((id) => (id === g.id ? ticked === true : f.groups.includes(id))) })}
      />
      <span>{g.label}</span><span className="num muted">{groupCounts?.[i].toLocaleString("en")}</span>
    </label>
  ));

  return (
    <div className="pills" role="group" aria-label="Filters">
      <Pill name="Period" value={labelOf(period) || "All dates"} on={false} className="w-52"><Menu choice={period} any={false} /><p className="muted px-2.5 pt-1 pb-2">Up to {through}</p></Pill>
      <Pill name="Crime type" value={crimeText} on={someCrimes} className="w-80">
        {groups}
        <div className="mt-1.5 border-t border-border pt-1.5"><Menu choice={offence} /></div>
      </Pill>
      {inFront.map((c) => <Pill key={c.name} name={c.name} value={c === station && c.value ? `${c.value} station` : labelOf(c)} on={Boolean(c.value)} className="w-72"><Menu choice={c} /></Pill>)}

      <Popover>
        <PopoverTrigger className="pill all"><ListFilter /><span>All filters</span>{count > 0 && <b aria-label={`${count} on`}>{count}</b>}</PopoverTrigger>
        <PopoverContent align="end" className="w-[min(27rem,calc(100vw-24px))] p-0">
          <div className="filter-all">
            <Buttons choice={period} any={false} />
            <div role="group" aria-label="Crime type"><h3>Crime type</h3><div className="-mx-2.5">{groups}</div></div>
            <Line choice={offence} />
            <Buttons choice={time} />
            <Buttons choice={weekday} />
            <Buttons choice={status} />
            <div className="grid gap-2">
              {staged && <Line choice={stage} />}
              <Line choice={area} />
              <Line choice={street} />
              <Line choice={station} />
              <label className="filter-line"><span>Only the map area</span><Switch size="sm" checked={onlyInView} disabled={Boolean(pinned)} onCheckedChange={onOnlyInView} /></label>
              {pinned && <div className="filter-line"><span>{pinned}</span><Button variant="ghost" size="sm" onClick={onUnpin}>Remove pin</Button></div>}
            </div>
          </div>
          <div className="filter-end">
            <Button variant="ghost" disabled={!count} onClick={onClear}>Clear all</Button>
            <PopoverClose asChild><Button className="rounded-full px-4">Show {counted.toLocaleString("en")} {counted === 1 ? "incident" : "incidents"}</Button></PopoverClose>
          </div>
        </PopoverContent>
      </Popover>

      {others.map(({ label, off }) => <button key={label} type="button" className="pill on" title={label} aria-label={`Remove the filter ${label}`} onClick={off}><span>{label}</span><X /></button>)}
      {count > 0 && <button type="button" className="pill plain" onClick={onClear}>Clear</button>}
    </div>
  );
}
