"use client";

import { ArrowUp, Building2, FolderOpen, MapPin, Paperclip, Shield, Signpost } from "lucide-react";
import { useEffect, useId, useMemo, useRef, useState, type KeyboardEvent } from "react";
import type { Found } from "@/lib/ask";
import { plain } from "@/lib/filters";
import { Button } from "./ui/button";
import { Tooltip, TooltipContent, TooltipTrigger } from "./ui/tooltip";

const ICONS = { Street: Signpost, Neighbourhood: Building2, "Police station": Shield, Landmark: MapPin, Case: FolderOpen };
type Match = { kind: keyof typeof ICONS; name: string };

type Props = {
  places: Found[];
  cases: string[];
  /** Questions to offer. They change with what is on screen. */
  ideas: string[];
  disabled: boolean;
  /** Returns false when it could not be read, so that the words stay to be changed. */
  onAsk: (question: string) => boolean;
  onPlace: (found: Found) => void;
  onCase: (caseNumber: string) => void;
  onImport: () => void;
};

/** Takes a question, or the name of a place or case. What the word rules cannot answer goes to Claude. */
export function AskBox({ places, cases, ideas, disabled, onAsk, onPlace, onCase, onImport }: Props) {
  const [text, setText] = useState("");
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(-1);
  const box = useRef<HTMLTextAreaElement>(null);
  const listId = useId();

  useEffect(() => {
    const onKey = (e: globalThis.KeyboardEvent) => {
      if (e.key.toLowerCase() === "k" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); box.current?.focus(); box.current?.select(); }
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, []);

  const index = useMemo(() => [...places, ...cases.map((name): Match => ({ kind: "Case", name }))].map((option) => ({ option, key: plain(option.name) })), [places, cases]);
  const words = plain(text).split(" ").filter(Boolean);
  // At most six matches, because there are hundreds of streets.
  const matches: Match[] = words.join("").length < 2 ? [] : index
    .filter(({ key }) => words.every((w) => key.includes(w)))
    .sort((a, b) => Number(b.key.startsWith(words[0])) - Number(a.key.startsWith(words[0])) || a.key.length - b.key.length)
    .slice(0, 6).map(({ option }) => option);
  const showing = open && matches.length > 0;

  const clear = () => { setText(""); setOpen(false); setActive(-1); };
  const send = (question: string) => { if (question.trim() && !disabled && onAsk(question.trim())) clear(); else setOpen(false); };
  const pick = (m: Match) => { clear(); if (m.kind === "Case") onCase(m.name); else onPlace({ kind: m.kind, name: m.name }); };
  const onKeyDown = (e: KeyboardEvent) => {
    if (e.nativeEvent.isComposing) return;
    if (showing && (e.key === "ArrowDown" || e.key === "ArrowUp")) {
      e.preventDefault();
      setActive((a) => (e.key === "ArrowDown" ? (a + 1 >= matches.length ? -1 : a + 1) : a < 0 ? matches.length - 1 : a - 1));
    } else if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (showing && matches[active]) pick(matches[active]); else send(text);
    } else if (e.key === "Escape" && showing) { e.stopPropagation(); setOpen(false); setActive(-1); }
  };

  return (
    <div className="ask">
      {!text && ideas.length > 0 && (
        <ul className="ideas" aria-label="Questions to try">
          {ideas.map((idea) => <li key={idea}><button type="button" disabled={disabled} onPointerDown={(e) => e.preventDefault()} onClick={() => send(idea)}>{idea}</button></li>)}
        </ul>
      )}
      <form className="ask-box" onSubmit={(e) => { e.preventDefault(); send(text); }} onBlur={(e) => { if (!e.currentTarget.contains(e.relatedTarget)) setOpen(false); }}>
        {showing && (
          <ul id={listId} role="listbox" aria-label="Matching places and cases" className="ask-matches">
            {matches.map((m, i) => {
              const Icon = ICONS[m.kind];
              return (
                <li key={`${m.kind}-${m.name}`} id={`${listId}-${i}`} role="option" aria-selected={i === active} onPointerDown={(e) => e.preventDefault()} onClick={() => pick(m)}>
                  <Icon /><span>{m.name}</span><small>{m.kind}</small>
                </li>
              );
            })}
          </ul>
        )}
        <Tooltip>
          <TooltipTrigger asChild><Button type="button" variant="ghost" size="icon-lg" className="rounded-full" aria-label="Import a CSV file" onClick={onImport}><Paperclip /></Button></TooltipTrigger>
          <TooltipContent side="top">Import a CSV file</TooltipContent>
        </Tooltip>
        <textarea
          ref={box}
          rows={1}
          value={text}
          placeholder="Ask anything"
          aria-label="Ask a question, or find a place or case"
          role="combobox"
          aria-expanded={showing}
          aria-controls={listId}
          aria-autocomplete="list"
          aria-activedescendant={showing && active >= 0 ? `${listId}-${active}` : undefined}
          onChange={(e) => { setText(e.target.value); setOpen(true); setActive(-1); }}
          onKeyDown={onKeyDown}
        />
        <Button type="submit" size="icon-lg" className="rounded-full" aria-label="Ask" disabled={disabled || !text.trim()}><ArrowUp /></Button>
      </form>
    </div>
  );
}
