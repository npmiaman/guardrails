import { fromDay, toDay } from "./dates.ts";

/** Where a case can stand, in the order police move it along. A case skips the stages that do not apply to it. */
export const STAGES = [
  "FIR not registered",
  "FIR registered",
  "Under investigation",
  "Suspect identified",
  "Accused arrested",
  "Charge-sheet filed",
  "Trial in court",
  "Closed, undetected",
] as const;
export type Stage = (typeof STAGES)[number];
/** One step a case went through. */
export type Step = { stage: Stage; date: string };

/** What each stage means, in a line. */
export const STAGE_TEXT: Record<Stage, string> = {
  "FIR not registered": "Complaint received. Preliminary enquiry before a first information report is registered.",
  "FIR registered": "First information report registered at the station.",
  "Under investigation": "An investigating officer is collecting statements, CCTV and evidence.",
  "Suspect identified": "A suspect is named or seen on CCTV, but not yet arrested.",
  "Accused arrested": "Accused detained and produced before the magistrate.",
  "Charge-sheet filed": "Investigation finished and the charge-sheet filed in court.",
  "Trial in court": "The court has taken up the case and the trial is under way.",
  "Closed, undetected": "Closed as true but undetected. It reopens if new evidence turns up.",
};

/** Whether a stage counts as solved. */
export const solved = (stage: Stage) => stage === "Accused arrested" || stage === "Charge-sheet filed" || stage === "Trial in court";

/**
 * Made-up steps for a sample case, so its stage can be shown. A detected case had its FIR the same day and its
 * suspect detained that day, as its replay shows, and may since be charge-sheeted and in court. An undetected one
 * may still wait for its FIR, is investigated, may have a suspect, and after a couple of months may be closed.
 * `draw` gives numbers from 0 to 1; nothing after `through` is made.
 */
export function stepsFor(date: string, detected: boolean, through: string, draw: () => number): Step[] {
  const day = toDay(date);
  const end = toDay(through);
  const steps: Step[] = [];
  /** Adds a step `days` after the incident, unless that is after the last day. Says whether it was added. */
  const add = (days: number, stage: Stage) => {
    if (day + days > end || (steps.length > 0 && toDay(steps.at(-1)!.date) > day + days)) return false;
    steps.push({ stage, date: fromDay(day + days) });
    return true;
  };
  const [a, b, c, e, f] = [draw(), draw(), draw(), draw(), draw()];
  if (detected) {
    add(0, "FIR registered");
    add(0, "Suspect identified");
    add(0, "Accused arrested");
    const charged = 20 + Math.floor(a * 60);
    if (add(charged, "Charge-sheet filed")) add(charged + 10 + Math.floor(b * 30), "Trial in court");
    return steps;
  }
  // Some complaints wait a few days for their FIR, and a few are still being looked into.
  let registered = 0;
  if (c < 0.15) {
    add(0, "FIR not registered");
    if (e < 0.3) return steps;
    registered = 1 + Math.floor(e * 4);
  }
  if (!add(registered, "FIR registered")) return steps;
  if (!add(registered + 1, "Under investigation")) return steps;
  if (f < 0.45) add(registered + 2 + Math.floor(a * 14), "Suspect identified");
  if (b < 0.4) add(60 + Math.floor(a * 30), "Closed, undetected");
  return steps;
}

/** Where a case stands now: its last step. */
export const stageOf = (i: { steps?: Step[] }): Stage | null => i.steps?.at(-1)?.stage ?? null;
