"use client";

import { BookmarkCheck, Eye, RotateCcw, Sparkles } from "lucide-react";
import dynamic from "next/dynamic";
import { useEffect, useState } from "react";
import type { Camera } from "@/lib/cameras";
import { MAP_BOUNDS, PLACE } from "@/lib/config";
import { legsOf, lookFor, MODES, nextUrl, type Mode, type Prediction, type Said, type Seen } from "@/lib/engine";
import { MenuButton, Shell } from "./Shell";
import { Button } from "./ui/button";

const PredictorMap = dynamic(() => import("./PredictorMap"), { ssr: false });
const WAYS = [["North", 0], ["North-east", 45], ["East", 90], ["South-east", 135], ["South", 180], ["South-west", 225], ["West", 270], ["North-west", 315]] as const;
const compass = (degrees: number) => WAYS[Math.round((degrees % 360) / 45) % 8][0].toLowerCase();
const inPlace = (c: Camera) => c.lng > MAP_BOUNDS[0] && c.lng < MAP_BOUNDS[2] && c.lat > MAP_BOUNDS[1] && c.lat < MAP_BOUNDS[3];

/** Somebody has left the cameras' view. Which cameras should be watched next, and when? Starts again at every new sighting. */
export function Predictor() {
  const [cameras, setCameras] = useState<Camera[]>([]);
  const [seen, setSeen] = useState<Seen[]>([]);
  const [mode, setMode] = useState<Mode>("walk");
  const [heading, setHeading] = useState<number | null>(null);
  const [minutes, setMinutes] = useState(0);
  const [result, setResult] = useState<Prediction | null>(null);
  const [problem, setProblem] = useState("");
  const [words, setWords] = useState("");
  const [asking, setAsking] = useState(false);
  const [heard, setHeard] = useState("");
  const [saved, setSaved] = useState(0);          // sightings already remembered
  const [note, setNote] = useState("");
  const [all, setAll] = useState(false);

  useEffect(() => {
    fetch("/geo/cameras.json").then((r) => r.json()).then((all: Camera[]) => setCameras(all.filter(inPlace))).catch(() => setProblem("The cameras could not be loaded."));
  }, []);

  useEffect(() => {
    if (!seen.length) return;
    const stop = new AbortController();
    const timer = setTimeout(async () => {
      try {
        const r = await fetch(`/api/guardrails/${nextUrl(seen, minutes * 60, mode, heading)}`, { signal: stop.signal });
        if (r.ok) { setResult(await r.json()); setProblem(""); return; }
        setResult(null);
        setProblem(r.status === 503 ? "The camera engine is not running. Start it with: npm run demo" : r.status === 422 ? "This camera is not next to a street on the map. Pick another one." : "There is no answer for this place.");
      } catch {
        if (!stop.signal.aborted) setProblem("The dashboard did not answer.");
      }
    }, 120);
    return () => { clearTimeout(timer); stop.abort(); };
  }, [seen, minutes, mode, heading]);

  const spot = (cam: string) => {
    const last = seen.at(-1);
    if (last?.cam === cam && minutes === 0) return;
    setSeen([...seen.slice(0, -1), ...(last ? [{ ...last, left: heading }] : []), { cam, at: last ? last.at + minutes * 60 : 0 }]);
    setMinutes(0);
    setHeading(null);
    setWords("");
    setHeard("");
    setNote("");
  };
  const restart = () => { setSeen([]); setMinutes(0); setHeading(null); setResult(null); setProblem(""); setWords(""); setHeard(""); setSaved(0); setNote(""); };
  const last = seen.at(-1);
  const post = (path: string, body: unknown) =>
    fetch(`/api/guardrails/${path}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

  const listen = async () => {
    if (!last || !words.trim()) return;
    setAsking(true);
    setHeard("");
    try {
      const r = await post("witness", { text: words, near: last.cam });
      if (!r.ok) { setHeard(r.status === 503 ? "The camera engine is not running." : "Claude gave no answer. Check that the claude program is logged in, or fill in the fields yourself."); return; }
      const said: Said = await r.json();
      if (said.mode) setMode(said.mode);
      if (said.heading !== null) setHeading((Math.round(said.heading / 45) * 45) % 360);
      if (said.ago !== null) setMinutes(Math.min(30, Math.round(said.ago / 60)));
      const found = [said.mode && MODES.find(([id]) => id === said.mode)?.[1].toLowerCase(), said.heading !== null && `towards the ${compass(said.heading)}${said.place ? ` (${said.place})` : ""}`, said.ago !== null && `${Math.round(said.ago / 60)} min ago`].filter(Boolean);
      const lost = said.towards && said.heading === null ? ` "${said.towards}" was not found on the map, so choose the direction yourself.` : "";
      setHeard((found.length ? `Filled in: ${found.join(", ")}. Please check.` : "Nothing to fill in.") + lost);
    } catch {
      setHeard("The dashboard did not answer.");
    } finally {
      setAsking(false);
    }
  };

  const remember = async () => {
    const legs = legsOf(seen.slice(Math.max(saved - 1, 0))).filter(([, , seconds]) => seconds > 0);
    try {
      const r = legs.length ? await post("next/learn", { mode, legs }) : null;
      if (r && !r.ok) { setNote("This trip could not be saved."); return; }
      setSaved(seen.length);
      setNote("Saved. Later guesses from these cameras use it.");
    } catch {
      setNote("The dashboard did not answer.");
    }
  };

  return (
    <Shell page="predict"><div className="demo">
      <header className="topbar">
        <MenuButton />
        <h1>Next camera, {PLACE}</h1>
      </header>
      <main className="predict-map"><PredictorMap cameras={cameras} seen={seen} result={result} onPick={spot} /></main>
      <aside className="inspector next-panel" aria-label="Prediction">
        {!last ? (
          <section><h2>Where were they last seen?</h2><p className="mt-1 text-muted-foreground">Click a camera on the map. The page then shows which cameras to watch, and when.</p></section>
        ) : <>
          <section>
            <div className="section-head"><h2>Last seen at {last.cam}</h2><Button variant="outline" size="sm" onClick={restart}><RotateCcw /> Start over</Button></div>
            {seen.length > 1 && <p className="muted">Before that: {seen.slice(0, -1).map((s) => s.cam).join(", ")}</p>}
            {seen.length > 1 && saved < seen.length && (
              <Button variant="outline" size="sm" className="mt-2" onClick={remember} title="Only for a real trip that you are sure of"><BookmarkCheck /> This trip was real, learn from it</Button>
            )}
            {note && <p className="muted mt-1" role="status">{note}</p>}
            <form className="next-words" onSubmit={(e) => { e.preventDefault(); listen(); }}>
              <label htmlFor="words">What did a witness say? (optional)</label>
              <textarea id="words" rows={2} maxLength={600} value={words} onChange={(e) => setWords(e.target.value)} placeholder="Red motorcycle, went towards the station 5 minutes ago" />
              <Button type="submit" variant="outline" size="sm" disabled={asking || !words.trim()}><Sparkles /> {asking ? "Reading…" : "Fill in with Claude"}</Button>
              <small>These words are sent to Anthropic. Leave out names, phone numbers and number plates.</small>
              {heard && <p role="status">{heard}</p>}
            </form>
            <label className="next-field">Travelling
              <select value={mode} onChange={(e) => setMode(e.target.value as Mode)}>{MODES.map(([id, name]) => <option key={id} value={id}>{name}</option>)}</select>
            </label>
            <label className="next-field">Left towards
              <select value={heading ?? ""} onChange={(e) => setHeading(e.target.value === "" ? null : Number(e.target.value))}>
                <option value="">{result?.heading != null && heading === null ? `Not seen, probably ${compass(result.heading)}` : "Not seen"}</option>
                {WAYS.map(([name, d]) => <option key={d} value={d}>{name}</option>)}
              </select>
            </label>
            <label className="next-field">Not seen for <span className="num">{minutes} min</span>
              <input type="range" min={0} max={30} value={minutes} onChange={(e) => setMinutes(Number(e.target.value))} />
            </label>
            {result?.measured != null && <p className="muted">Average speed between the last two cameras: <span className="num">{(result.measured * 3.6).toFixed(1)} km/h</span>{result.believed ? "" : ". That does not fit this way of travelling, so it is not used"}</p>}
          </section>
          {problem ? <section role="alert"><p>{problem}</p></section> : result && (
            <section aria-live="polite">
              <h2>{`Watch the first ${Math.min(result.watch, result.cameras.length)} ${result.watch === 1 ? "camera" : "cameras"}`}</h2>
              <p className="muted">{result.learned > 0 ? "From the map and from confirmed trips from this camera." : "From the map only. Confirmed trips from this camera make this better."}</p>
              <ol className="next-list">
                {result.cameras.slice(0, all ? result.cameras.length : 5).map((c, i) => (
                  <li key={c.id}>
                    <b className="next-number">{i + 1}</b>
                    <span><strong>{c.id === last.cam ? `${c.id}, if they turn round` : c.id}</strong><small>{lookFor(c, minutes * 60)}{c.id === last.cam ? "" : `, ${c.metres} m away`}</small></span>
                    <Button variant="outline" size="xs" onClick={() => spot(c.id)} disabled={minutes === 0} title={minutes === 0 ? "Set how long they were not seen first" : undefined}><Eye /> Seen here</Button>
                  </li>
                ))}
              </ol>
              {result.cameras.length > 5 && <Button variant="outline" size="sm" className="mt-2" onClick={() => setAll(!all)}>{all ? "Show the first 5" : `Show all ${result.cameras.length}`}</Button>}
              <p className="muted mt-2">They may also have stopped, gone indoors or slipped past. The longer it takes, the likelier that is. Red on the map: where they may be now.</p>
            </section>
          )}
          <section><p className="muted">A guess about where to look, from streets, speed and time. It proves nothing about anybody. Tested on real journeys in Beijing with earlier trips to learn from: the right camera was on the watch list in 93% of cases on foot, 88% by bicycle and 94% by car. In places with few cameras it was less, for bicycles much less.</p></section>
        </>}
      </aside>
    </div></Shell>
  );
}
