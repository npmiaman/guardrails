"use client";

import { Check, Pause, Play, RotateCcw, Upload, X } from "lucide-react";
import { createContext, useCallback, useContext, useEffect, useRef, useState, type MouseEvent } from "react";
import { filmClock, OFFENCES, sureness, type Case, type EngineAlert, type EngineState, type Sighting } from "@/lib/engine";
import { cn } from "@/lib/utils";
import { ClipPicker } from "./OwnClips";
import { MenuButton, Shell } from "./Shell";
import { Button } from "./ui/button";
import { Input } from "./ui/input";
import { Empty, EmptyDescription, EmptyHeader, EmptyTitle } from "./ui/empty";
import { Spinner } from "./ui/spinner";

const API = "/api/guardrails";
/** What the uploader called each camera. */
const Names = createContext<Record<string, string>>({});
const useNameOf = () => { const names = useContext(Names); return (cam: string) => names[cam] ?? cam; };
const post = (path: string) => fetch(`${API}/${path}`, { method: "POST" });
const judge = (c: Case, s: Sighting, same: boolean) => `cases/${c.id}/judge?cam=${encodeURIComponent(s.cam)}&track=${s.track}&same=${same}`;

type Act = (path: string) => Promise<Response | null>;

/** One camera, a few pictures a second. A click follows whoever is there. */
const count = (n: number, one: string) => `${n} ${one}${n === 1 ? "" : "s"}`;

function Feed({ cam, sees, session, moving, mark, onPick }: { cam: string; sees: string; session: string; moving: boolean; mark: "here" | "expected" | null; onPick: (cam: string, x: number, y: number) => void }) {
  const nameOf = useNameOf();
  const [n, setN] = useState(0);
  const [ready, setReady] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  useEffect(() => () => clearTimeout(timer.current), []);
  const next = (wait: number) => { clearTimeout(timer.current); timer.current = setTimeout(() => setN((v) => v + 1), wait); };
  const click = (e: MouseEvent<HTMLImageElement>) => {
    // The picture is fitted inside the frame, so a clip filmed upright has bars on both sides.
    const img = e.currentTarget, r = img.getBoundingClientRect();
    const scale = Math.min(r.width / (img.naturalWidth || r.width), r.height / (img.naturalHeight || r.height));
    const w = (img.naturalWidth || r.width) * scale, h = (img.naturalHeight || r.height) * scale;
    const x = (e.clientX - r.left - (r.width - w) / 2) / w, y = (e.clientY - r.top - (r.height - h) / 2) / h;
    if (x >= 0 && x <= 1 && y >= 0 && y <= 1) onPick(cam, x, y);
  };
  return (
    <figure className={cn("demo-feed", mark)}>
      {/* eslint-disable-next-line @next/next/no-img-element -- a live picture, new several times a second */}
      <img src={`${API}/view/${cam}?${session}-${n}`} alt={`${nameOf(cam)} camera, with a box around each person and vehicle`} onClick={click}
        onLoad={() => { setReady(true); next(moving ? 150 : 600); }} onError={() => next(1000)} className={cn(!ready && "opacity-0")} />
      {/* a clip that starts later has no picture until then */}
      {!ready && <span className="pointer-events-none absolute inset-x-0 top-0 grid aspect-video place-items-center text-sm text-white/70">No picture yet</span>}
      <figcaption>
        <span className="text-foreground!">{nameOf(cam)}<b className="ml-2 font-normal text-muted-foreground">{sees}</b></span>
        {mark && <span>{mark === "here" ? "Offender seen here" : "Watching for them here"}</span>}
      </figcaption>
    </figure>
  );
}

function Crop({ s, session, children }: { s: Sighting; session: string; children?: React.ReactNode }) {
  const nameOf = useNameOf();
  return (
    <li className="w-22 flex-none">
      {/* eslint-disable-next-line @next/next/no-img-element -- a picture from the engine on this computer */}
      <img src={`${API}/crop/${s.cam}/${s.track}?${session}-${Math.round(s.last)}`} alt="" className="h-28 w-full rounded-sm bg-muted object-contain" />
      <span className="mt-1 block truncate text-xs font-medium">{nameOf(s.cam)}</span>
      <span className="num block text-xs text-muted-foreground">{filmClock(s.first)} to {filmClock(s.last)}</span>
      {children}
    </li>
  );
}

/** The three steps of the demo, so that whoever watches knows what the system is doing and what to do next. */
function Guide({ cases, playing, nameOf }: { cases: Case[]; playing: boolean; nameOf: (cam: string) => string }) {
  const c = cases.find((x) => x.status === "tracking") ?? cases.at(-1);
  const found = c && c.trail.length > 1 ? c.trail.at(-1)! : null;
  const steps = [
    { title: "Point out the suspect", text: "One click, in any camera, as a control room does after a victim's call. Then say what they did.", done: Boolean(c) },
    {
      title: "It searches every camera", done: Boolean(found),
      text: found ? `Found on ${nameOf(found.cam)} at ${filmClock(found.first)}, ${Math.round(found.p * 100)}% sure. Nobody told it where to look.`
        : playing && c ? "Comparing everyone on the other cameras with the suspect, picture by picture." : "Press Play. From here the models do the work.",
    },
    { title: "It keeps following", text: "Each time they appear on another camera it adds that to the story on the right.", done: Boolean(c && c.trail.length > 2) },
  ];
  const now = steps.findIndex((s) => !s.done);
  return (
    <ol className="demo-guide" aria-label="How the demo works">
      {steps.map((s, i) => (
        <li key={s.title} className={cn(s.done && "done", i === now && "now")}>
          <i aria-hidden>{s.done ? <Check className="size-3.5" /> : i + 1}</i>
          <span><b>{s.title}</b><small>{s.text}</small></span>
        </li>
      ))}
    </ol>
  );
}

/** What the person did. Chosen once, changed with Change. */
function Offence({ c, offence, onSet }: { c: Case; offence: string | undefined; onSet: (text: string) => Promise<void> }) {
  const [editing, setEditing] = useState(!offence);
  const [text, setText] = useState(offence ?? "");
  const choose = async (value: string) => { await onSet(value); setEditing(false); };
  if (!editing && offence) {
    return <p className="mt-1 flex items-center gap-2"><span className="font-medium text-[var(--alert)]">{offence}</span><Button variant="ghost" size="xs" onClick={() => { setText(offence); setEditing(true); }}>Change</Button></p>;
  }
  return (
    <div className="mt-2">
      <p className="muted mb-1">What did this {c.kind} do?</p>
      <div className="flex flex-wrap gap-1">
        {OFFENCES.map((o) => <Button key={o} variant="outline" size="xs" onClick={() => choose(o)}>{o}</Button>)}
      </div>
      <form className="mt-2 flex gap-1" onSubmit={(e) => { e.preventDefault(); if (text.trim()) choose(text.trim()); }}>
        <label className="sr-only" htmlFor={`offence-${c.id}`}>Something else</label>
        <Input id={`offence-${c.id}`} className="h-7" maxLength={60} placeholder="Something else" value={text} onChange={(e) => setText(e.target.value)} />
        <Button type="submit" size="xs" className="h-7" disabled={!text.trim()}>Set</Button>
      </form>
    </div>
  );
}

/** The case as a story: what they did, where, and every camera that saw them since, oldest first. */
function Story({ c, offence, confirmed }: { c: Case; offence: string | undefined; confirmed: string[] }) {
  const nameOf = useNameOf();
  const following = c.status === "tracking";
  const last = c.trail.length - 1;
  const next = following ? Object.keys(c.watch).filter((cam) => !c.trail.some((s) => s.cam === cam)) : [];
  return (
    <ol className="steps" aria-label="What happened">
      {c.trail.map((s, i) => (
        <li key={`${s.cam}-${s.track}`} className={i === last && !next.length ? "now" : "past"}>
          <div className="step-row">
            <time className="num">{filmClock(s.first)}</time>
            <i>{i + 1}</i>
            <span>{i === 0 ? (offence ?? "Marked by you") : `Seen on ${nameOf(s.cam)}`}
              <small>{i === 0
                ? `${offence ? "On" : "Seen on"} ${nameOf(s.cam)}, marked by you`
                : confirmed.includes(`${s.cam}-${s.track}`) ? "Confirmed by you" : `${sureness(s.p)}, found by the models`}</small>
            </span>
          </div>
        </li>
      ))}
      {next.length > 0 && (
        <li className="now">
          <div className="step-row">
            <time>Next</time><i><b className="live-dot" /></i>
            <span>Watching {next.map(nameOf).join(", ")}<small>Where they are expected to turn up</small></span>
          </div>
        </li>
      )}
    </ol>
  );
}

function CaseCard({ c, session, act, offence, onOffence }: { c: Case; session: string; act: Act; offence: string | undefined; onOffence: (text: string) => Promise<void> }) {
  const following = c.status === "tracking";
  // The engine keeps its own estimate after a Yes, so remember here who said it.
  const [confirmed, setConfirmed] = useState<string[]>([]);
  const yes = async (s: Sighting) => { if ((await act(judge(c, s, true)))?.ok) setConfirmed((v) => [...v, `${s.cam}-${s.track}`]); };
  return (
    <section>
      <div className="section-head">
        <h2>Case {c.id}, {c.kind}</h2>
        {following ? <Button variant="outline" size="sm" onClick={() => act(`cases/${c.id}/close`)}>Stop following</Button> : <span className="muted">Closed</span>}
      </div>
      <Offence c={c} offence={offence} onSet={onOffence} />
      <Story c={c} offence={offence} confirmed={confirmed} />
      <ul className="mt-3 flex gap-2 overflow-x-auto pb-1" aria-label="Where they were seen">
        {c.trail.map((s, i) => (
          <Crop key={`${s.cam}-${s.track}`} s={s} session={session}>
            {i === 0 ? <span className="muted">Marked by you</span> : <>
              <span className="muted block">{confirmed.includes(`${s.cam}-${s.track}`) ? "Confirmed by you" : sureness(s.p)}</span>
              {following && <Button variant="outline" size="xs" className="mt-1" onClick={() => act(judge(c, s, false))}><X /> Wrong</Button>}
            </>}
          </Crop>
        ))}
      </ul>
      {following && c.maybe.length > 0 && <>
        <h3 className="mt-3 mb-2 text-xs font-semibold">Is this the same {c.kind}?</h3>
        <ul className="flex gap-2 overflow-x-auto pb-1">
          {c.maybe.map((s) => (
            <Crop key={`${s.cam}-${s.track}`} s={s} session={session}>
              <span className="muted block">{sureness(s.p)}</span>
              <span className="mt-1 flex gap-1">
                <Button size="xs" onClick={() => yes(s)}><Check /> Yes</Button>
                <Button variant="outline" size="xs" onClick={() => act(judge(c, s, false))}>No</Button>
              </span>
            </Crop>
          ))}
        </ul>
      </>}
    </section>
  );
}

function AlertCard({ a, session, act }: { a: EngineAlert; session: string; act: Act }) {
  return (
    <section>
      <h2>Check this: {a.rule.replaceAll("_", " ")}</h2>
      <p className="mt-1 mb-2 text-muted-foreground">{a.reason}</p>
      <ul><Crop s={{ cam: a.cam, track: a.track, first: a.t, last: a.t, p: 1, type: null, model: null }} session={session} /></ul>
      <div className="actions">
        <Button size="sm" onClick={() => act(`alerts/${a.id}?confirm=true`)}>Confirm and follow</Button>
        <Button variant="outline" size="sm" onClick={() => act(`alerts/${a.id}?confirm=false`)}>Dismiss</Button>
      </div>
    </section>
  );
}

/** Real film, and the real models at work on it. Kept apart from the crime map, whose incidents are made up. */
export function CameraDemo() {
  const [state, setState] = useState<EngineState | null>(null);
  const [down, setDown] = useState(false);
  const [note, setNote] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [choosing, setChoosing] = useState(false);

  const refresh = useCallback(async () => {
    try {
      const answer = await fetch(`${API}/state`);
      if (!answer.ok) throw new Error(String(answer.status));
      setState(await answer.json());
      setDown(false);
    } catch {
      setDown(true);
    }
  }, []);

  useEffect(() => {
    let timer: ReturnType<typeof setTimeout>, stopped = false;
    const loop = async () => { await refresh(); if (!stopped) timer = setTimeout(loop, 600); };
    timer = setTimeout(loop, 0);
    return () => { stopped = true; clearTimeout(timer); };
  }, [refresh]);

  const act: Act = useCallback(async (path) => {
    setNote(null);
    try {
      const answer = await post(path);
      if (!answer.ok) setNote(answer.status === 409 || answer.status === 404 ? "That is no longer there. The film has moved on." : "That did not work. Try again.");
      await refresh();
      return answer;
    } catch {
      setDown(true);
      return null;
    }
  }, [refresh]);

  const pick = useCallback(async (cam: string, x: number, y: number) => {
    const answer = await act(`mark/${cam}?x=${x.toFixed(4)}&y=${y.toFixed(4)}`);
    if (answer?.ok && (await answer.json()).case === null) setNote("Nobody is being tracked at that spot. Click inside a green box.");
  }, [act]);

  const setOffence = useCallback(async (id: number, text: string) => {
    try {
      const answer = await fetch(`${API}/cases/${id}/offence`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text }) });
      if (!answer.ok) setNote("That case is no longer there.");
      await refresh();
    } catch {
      setDown(true);
    }
  }, [refresh]);

  const restart = async () => { setBusy(true); await act("film/restart"); await act("film/play"); setBusy(false); };

  const film = state?.film ?? null;
  const names = film?.names ?? {};
  const open = state?.cases.filter((c) => c.status === "tracking") ?? [];
  const markOf = (cam: string) => {
    if (open.some((c) => c.trail.some((s, i) => s.cam === cam && (i === c.trail.length - 1 || state!.t - s.last < 1.5)))) return "here" as const;
    return open.some((c) => cam in c.watch) ? "expected" as const : null;
  };

  return (
    <Names.Provider value={names}><Shell page="demo"><div className="demo">
      <header className="topbar">
        <MenuButton />
        <h1>Camera demo</h1>
      </header>

      {down || !state ? (
        <main className="demo-wait">
          <Empty>
            <EmptyHeader>
              {down ? <EmptyTitle>The camera engine is not running</EmptyTitle> : <Spinner />}
              {down && <EmptyDescription>Open a terminal in the crime-map folder and run <code>npm run demo</code>. This page connects by itself after about 20 seconds.</EmptyDescription>}
            </EmptyHeader>
          </Empty>
        </main>
      ) : !film || choosing ? (
        <main className="demo-pick">
          <ClipPicker onCancel={film ? () => setChoosing(false) : undefined}
            onDone={() => { setChoosing(false); setNote("Your clips are ready. Click someone, then press Play."); refresh(); }} />
        </main>
      ) : (
        <>
          <main className="demo-stage">
            <div className="toolbar">
              {film.done
                ? <Button size="sm" disabled={busy} onClick={restart}><RotateCcw /> Play again</Button>
                : <>
                  <Button size="sm" disabled={busy} onClick={() => act(film.playing ? "film/pause" : "film/play")}>{film.playing ? <><Pause /> Pause</> : <><Play /> Play</>}</Button>
                  <Button variant="outline" size="sm" disabled={busy} onClick={restart}><RotateCcw /> Start over</Button>
                </>}
              <span className="num muted">{filmClock(Math.min(state.t, film.length))} of {filmClock(film.length)}</span>
              <Button variant="outline" size="sm" disabled={busy} onClick={() => setChoosing(true)}><Upload /> New clips</Button>
              <span className="ml-auto truncate" role="status">{note}</span>
            </div>
            <Guide cases={state.cases} playing={film.playing} nameOf={(cam) => names[cam] ?? cam} />
            <div className="demo-feeds">
              {state.cameras.map((c) => <Feed key={`${state.session}-${c.id}`} cam={c.id} sees={[count(c.people ?? 0, "person").replace("persons", "people"), count(c.vehicles ?? 0, "vehicle")].join(" · ")} session={state.session} moving={film.playing} mark={markOf(c.id)} onPick={pick} />)}
            </div>
          </main>
          <aside className="inspector" aria-label="Who is being followed">
            <div>
              {state.faults.map((f) => <section key={f.part} role="alert"><h2 className="text-destructive">Problem with {f.part}</h2><p className="muted">{f.error}</p></section>)}
              {state.alerts.map((a) => <AlertCard key={a.id} a={a} session={state.session} act={act} />)}
              {state.cases.map((c) => <CaseCard key={`${state.session}-${c.id}`} c={c} session={state.session} act={act}
                offence={film.offences[String(c.id)]} onOffence={(text) => setOffence(c.id, text)} />)}
              {!state.cases.length && <section><h2>No offender marked yet</h2><p className="mt-1 text-muted-foreground">Click the person who committed the crime, in any camera. The models then look for them on all the others.</p></section>}
              <section>
                <p className="text-muted-foreground">Film only people who agreed to it. An offence entered here is made up for the demo.</p>
                <details className="mt-4">
                <summary>How it works</summary>
                <p className="text-muted-foreground">The models see your clips for the first time as they play. When another camera sees someone alike after they left, it follows them, or asks you whether it is the same person.</p>
                <p className="mt-2 text-muted-foreground">People are matched by their clothes, never by their face. It can pick the wrong person, above all in the same uniform, so check each match.</p>
                </details>
              </section>
            </div>
          </aside>
        </>
      )}
    </div></Shell></Names.Provider>
  );
}
