"use client";

import { ArrowLeft, ChevronLeft, ChevronRight, Copy, X } from "lucide-react";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { GROUPS, GROUP_COLOR } from "@/lib/config";
import { longDate, shortDate, toDay } from "@/lib/dates";
import { formatDistance, nearestStations, type LngLat, type Station } from "@/lib/geo";
import { STAGES, STAGE_TEXT, stageOf, type Stage } from "@/lib/stages";
import type { Incident, Place } from "@/lib/types";
import { Badge } from "./ui/badge";
import { Segmented } from "./Segmented";
import { Button } from "./ui/button";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "./ui/table";

const n = (v: number) => v.toLocaleString("en");
export const when = (i: Incident) => `${longDate(toDay(i.date))}${i.time ? `, ${i.time}` : ""}`;
const groupLabel = (i: Incident) => GROUPS.find((g) => g.id === i.group)!.label;
export const hasPoint = (i: Incident): i is Incident & LngLat => i.lat !== null && i.lng !== null;
/** "Hill Road, Bandra West, Ward H/W", with whatever is known. */
export const placeText = (p: Place) =>
  [p.street || (p.area && `Near ${p.area}`), p.ward && `Ward ${p.ward}`].filter(Boolean).join(", ") || "Outside the street map";

/** Top of the side panel while something is picked. Takes focus, so a keyboard user lands on the details. */
export function DetailHead({ title, back, onClose, children }: { title: string; back?: () => void; onClose: () => void; children?: ReactNode }) {
  const heading = useRef<HTMLHeadingElement>(null);
  // Runs before the heading takes the focus, so closing can hand it back to whatever opened the details.
  useEffect(() => {
    const opener = document.activeElement;
    return () => { if (document.activeElement === document.body && opener instanceof HTMLElement && opener.isConnected) opener.focus({ preventScroll: true }); };
  }, []);
  useEffect(() => { heading.current?.focus({ preventScroll: true }); }, [title]);
  return (
    <section>
      <div className="detail-head">
        {back && <Button variant="ghost" size="icon-sm" className="-ml-1.5" aria-label="Back to the list" onClick={back}><ArrowLeft /></Button>}
        <h2 ref={heading} tabIndex={-1}>{title}</h2>
        <Button variant="ghost" size="icon-sm" aria-label="Close details" onClick={onClose}><X /></Button>
      </div>
      {children}
    </section>
  );
}

export function Coordinates({ at }: { at: LngLat }) {
  const text = `${at.lat.toFixed(5)}, ${at.lng.toFixed(5)}`;
  const [state, setState] = useState<"idle" | "copied" | "failed">("idle");
  return (
    <>
      <span className="num">{text}</span>{" "}
      <Button
        variant="ghost"
        size="icon-xs"
        aria-label="Copy coordinates"
        onClick={() => navigator.clipboard.writeText(text).then(() => setState("copied"), () => setState("failed"))}
        onBlur={() => setState("idle")}
      >
        <Copy />
      </Button>
      <span role="status" className="muted">{state === "copied" ? "Copied" : state === "failed" ? "Copying was blocked" : ""}</span>
    </>
  );
}

/** "18 Dec, 21:23". The year only shows when it is not this one. */
const shortWhen = (i: Incident) => [`${shortDate(toDay(i.date))}${+i.date.slice(0, 4) === new Date().getFullYear() ? "" : ` ${i.date.slice(0, 4)}`}`, i.time].filter(Boolean).join(", ");

/** The three closest stations, nearest first, each ready to take a report. */
export function NearestStations({ at, stations, onReport }: { at: LngLat; stations: Station[]; onReport: (station: string) => void }) {
  return (
    <section>
      <div className="section-head"><h3>Nearest stations</h3></div>
      <ol className="stations">
        {nearestStations(at, stations).map(({ station, metres }) => (
          <li key={station.name}>
            <div>
              {station.name}
              <small className="num">{formatDistance(metres)}{station.unverified && ", position not confirmed"}</small>
            </div>
            <Button size="sm" className="rounded-full" variant="outline" onClick={() => onReport(station.name)} aria-label={`Prepare report for ${station.name}`}>
              Report
            </Button>
          </li>
        ))}
      </ol>
      <p className="muted">Straight line. Jurisdiction may differ.</p>
    </section>
  );
}

/** In a list it is plain text, so that the rows stay quiet. */
export const Detected = ({ value, plain }: { value: boolean | null; plain?: boolean }) =>
  value === null ? null : plain ? <span className={value ? "status" : "status open"}>{value ? "Detected" : "Undetected"}</span> : <Badge variant="secondary" className={value ? undefined : "bg-foreground text-background"}>{value ? "Detected" : "Undetected"}</Badge>;

/** Where a case stands, for a list: its stage when known, else whether it is detected. Undetected ones stand out. */
export function StatusText({ incident: i }: { incident: Incident }) {
  const text = stageOf(i) ?? (i.detected === null ? null : i.detected ? "Detected" : "Undetected");
  return text && <span className={i.detected === false ? "status open" : "status"}>{text}</span>;
}

/** Every step the case went through, oldest first, with the one it is at marked. */
export function CaseSteps({ incident: i }: { incident: Incident }) {
  if (!i.steps?.length) return null;
  return (
    <section>
      <div className="section-head"><h3>Investigation</h3>{i.station && <span className="muted">{i.station} police station</span>}</div>
      <ol className="case-steps">
        {i.steps.map((step, k) => {
          const now = k === i.steps!.length - 1;
          return (
            <li key={step.stage} className={now ? "now" : undefined} aria-current={now ? "step" : undefined}>
              <span className="num muted">{shortDate(toDay(step.date))}</span>
              <i aria-hidden />
              <div>{step.stage}{now && <b className="sr-only"> (where it stands now)</b>}<small>{STAGE_TEXT[step.stage]}</small></div>
            </li>
          );
        })}
      </ol>
    </section>
  );
}

export function IncidentFacts({ incident: i }: { incident: Incident }) {
  return (
    <section>
      <details>
      <summary>Record</summary>
      <dl className="facts">
        {i.caseNumber && <><dt>Case</dt><dd className="num">{i.caseNumber}</dd></>}
        {i.address && <><dt>Address</dt><dd>{i.address}</dd></>}
        {i.place && <><dt>Premises</dt><dd>{i.place}</dd></>}
        {hasPoint(i) && <><dt>Coordinates</dt><dd><Coordinates at={i} /></dd></>}
        <dt>Group</dt><dd><i className="dot" style={{ background: GROUP_COLOR[i.group] }} />{groupLabel(i)}</dd>
        {i.detail && <><dt>Detail</dt><dd>{i.detail}</dd></>}
        {i.station && <><dt>Station</dt><dd>{i.station}</dd></>}
      </dl>
      </details>
    </section>
  );
}

/** Several incidents at one spot or on one stretch. Give it a key that changes with the pick. */
export function IncidentRows({ incidents, first = 30, title, onOpen }: { incidents: Incident[]; first?: number; title?: string; onOpen: (i: Incident) => void }) {
  const [all, setAll] = useState(false);
  return (
    <section>
      {title && <div className="section-head"><h3>{title}</h3></div>}
      <ol className="rows">
        {(all ? incidents : incidents.slice(0, first)).map((i) => (
          <li key={i.id}>
            <button type="button" onClick={() => onOpen(i)}>
              <i className="dot" style={{ background: GROUP_COLOR[i.group] }} />
              <span>{i.offence}<small>{shortWhen(i)}{i.street && `, ${i.street}`}</small></span>
              <StatusText incident={i} />
            </button>
          </li>
        ))}
      </ol>
      {!all && incidents.length > first && <Button variant="link" size="sm" className="px-0" onClick={() => setAll(true)}>Show all {n(incidents.length)}</Button>}
    </section>
  );
}

/** Every incident a station has on its books for the period, and where each one stands. Give it a key that changes with the station. */
export function StationCases({ incidents, period, onOpen }: { incidents: Incident[]; period: string; onOpen: (i: Incident) => void }) {
  const [only, setOnly] = useState<"all" | "open" | "done" | Stage>("all");
  const open = incidents.filter((i) => i.detected === false).length;
  const done = incidents.filter((i) => i.detected === true).length;
  const stages = STAGES.map((stage) => ({ stage, count: incidents.filter((i) => stageOf(i) === stage).length })).filter((s) => s.count);
  const listed = incidents.filter((i) => only === "all" || (only === "open" ? i.detected === false : only === "done" ? i.detected === true : stageOf(i) === only));
  return (
    <section>
      <div className="section-head"><h3>Assigned incidents, {period}</h3><span className="muted num">{n(incidents.length)}</span></div>
      {incidents.length ? <>
        <Segmented
          label="Which incidents to list"
          className="mb-2 w-full"
          value={only === "all" || only === "open" || only === "done" ? only : ""}
          onChange={(v) => setOnly(v as typeof only)}
          options={[{ value: "all", label: "All" }, { value: "open", label: `Undetected ${n(open)}` }, { value: "done", label: `Detected ${n(done)}` }]}
        />
        {stages.length > 0 && (
          <div className="stage-counts" role="group" aria-label="Stage">
            {stages.map(({ stage, count }) => (
              <button key={stage} type="button" aria-pressed={only === stage} onClick={() => setOnly(only === stage ? "all" : stage)}>
                <span>{stage}</span><span className="num">{n(count)}</span>
              </button>
            ))}
          </div>
        )}
        {listed.length ? <IncidentRows key={only} incidents={listed} first={15} onOpen={onOpen} /> : <p className="muted">None.</p>}
      </> : <p className="muted">No incidents assigned to this station in this period.</p>}
    </section>
  );
}

const PAGE = 50;

/** Text version of the map. Give it a key that changes with the filters, so it returns to page one. */
export function IncidentTable({ incidents, openId, onOpen, onStation }: { incidents: Incident[]; openId: string | null; onOpen: (i: Incident) => void; onStation?: { known: ReadonlySet<string>; open: (name: string) => void } }) {
  const [page, setPage] = useState(0);
  const pages = Math.ceil(incidents.length / PAGE);
  const start = page * PAGE;
  return (
    <div className="table-view">
      <div className="overflow-auto [&>[data-slot=table-container]]:overflow-visible">
        <Table>
          <TableHeader>
            <TableRow><TableHead>Date</TableHead><TableHead>Time</TableHead><TableHead>Offence</TableHead><TableHead>Street</TableHead><TableHead>Police station</TableHead><TableHead>Status</TableHead><TableHead>Case</TableHead></TableRow>
          </TableHeader>
          <TableBody>
            {incidents.slice(start, start + PAGE).map((i) => (
              <TableRow key={i.id} className={i.id === openId ? "on" : undefined} onClick={() => onOpen(i)}>
                <TableCell className="nowrap num">{shortDate(toDay(i.date))}</TableCell>
                <TableCell className="num">{i.time}</TableCell>
                <TableCell className="nowrap">
                  <i className="dot" style={{ background: GROUP_COLOR[i.group] }} title={groupLabel(i)} />
                  <button type="button" onClick={(e) => { e.stopPropagation(); onOpen(i); }}>{i.offence}</button>
                </TableCell>
                <TableCell className="min-w-56 whitespace-normal">{i.street || i.address || <span className="muted">No named street</span>}</TableCell>
                <TableCell className="nowrap">
                  {onStation?.known.has(i.station)
                    ? <button type="button" className="station-link" title={`Every incident assigned to ${i.station}`} onClick={(e) => { e.stopPropagation(); onStation.open(i.station); }}>{i.station}</button>
                    : i.station}
                </TableCell>
                <TableCell className="nowrap"><StatusText incident={i} /></TableCell>
                <TableCell className="nowrap num">{i.caseNumber}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </div>
      <nav className="pager" aria-label="Pages of incidents">
        <span className="muted num">{incidents.length ? `${n(start + 1)} to ${n(Math.min(start + PAGE, incidents.length))} of ${n(incidents.length)}` : "No incidents"}</span>
        <Button variant="ghost" size="icon-sm" aria-label="Newer incidents" disabled={page === 0} onClick={() => setPage(page - 1)}><ChevronLeft /></Button>
        <Button variant="ghost" size="icon-sm" aria-label="Older incidents" disabled={page >= pages - 1} onClick={() => setPage(page + 1)}><ChevronRight /></Button>
      </nav>
    </div>
  );
}
