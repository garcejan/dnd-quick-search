import { AnimatePresence, motion } from "motion/react";
import { useMemo, useState } from "react";
import ReactMarkdown, { defaultUrlTransform, type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import { sendFeedback, type Source } from "../api";
import { calm, quick } from "../motion";
import type { Run } from "./Codex";
import DieSlot from "./DieSlot";

const number = new Intl.NumberFormat("en");

/** A drop cap suits an opening paragraph of a few lines, not a one-liner before a list. */
function wantsDropCap(text: string): boolean {
  const first = text.trimStart().split(/\n\s*\n/)[0] ?? "";
  return /^[A-Za-z"“]/.test(first) && !first.includes("\n") && first.length > 160;
}

/** "[2]" in the answer becomes a link the renderer turns into a citation mark. */
function linkCitations(text: string): string {
  return text.replace(/\[(\d{1,2})\](?!\()/g, "[$1](cite:$1)");
}

export default function Answer({ run, chunks }: { run: Run; chunks: number | null }) {
  const [active, setActive] = useState<number | null>(null);
  const waiting = run.answer === "" && (run.status === "searching" || run.status === "writing");

  const components = useMemo<Components>(
    () => ({
      a({ href, children }) {
        if (href?.startsWith("cite:")) {
          const n = Number(href.slice(5));
          return (
            <sup className="ml-px">
              <a
                href={`#source-${n}`}
                onMouseEnter={() => setActive(n)}
                onMouseLeave={() => setActive(null)}
                onFocus={() => setActive(n)}
                onBlur={() => setActive(null)}
                aria-label={`Source ${n}`}
                className="figures px-0.5 font-sans text-[0.78em] font-bold text-accent no-underline hover:underline"
              >
                {n}
              </a>
            </sup>
          );
        }
        return (
          <a href={href} target="_blank" rel="noopener noreferrer">
            {children}
          </a>
        );
      },
      table({ children }) {
        return (
          <div className="table-wrap">
            <table>{children}</table>
          </div>
        );
      },
    }),
    [],
  );

  return (
    <motion.article
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={calm}
      className="mt-14 grid gap-x-12 gap-y-12 lg:grid-cols-12"
      aria-busy={run.status === "searching" || run.status === "writing"}
    >
      <div className="lg:col-span-8">
        <h2 className="font-display text-[clamp(1.9rem,3.6vw,2.75rem)] font-semibold leading-[1.05] tracking-[-0.01em]">
          {run.question}
        </h2>
        <Meta run={run} />

        <div className="mt-8" aria-live="polite">
          <AnimatePresence mode="wait" initial={false}>
            {waiting ? (
              <motion.div
                key="waiting"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0, transition: quick }}
                className="flex items-center gap-4"
              >
                <DieSlot rolling result={20} className="size-16 shrink-0" />
                <p className="font-serif text-lg italic text-ink-2">
                  {run.status === "searching"
                    ? chunks
                      ? `Searching ${number.format(chunks)} passages…`
                      : "Searching the codex…"
                    : `Reading ${run.sources.length} passages…`}
                </p>
              </motion.div>
            ) : (
              <motion.div key="answer" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={calm}>
                {run.answer && (
                  <div className={`answer max-w-[38rem] ${wantsDropCap(run.answer) ? "dropcap" : ""}`}>
                    <ReactMarkdown
                      remarkPlugins={[remarkGfm]}
                      urlTransform={(url) => (url.startsWith("cite:") ? url : defaultUrlTransform(url))}
                      components={components}
                    >
                      {linkCitations(run.answer)}
                    </ReactMarkdown>
                  </div>
                )}
                {run.done?.limited && (
                  <p className="mt-6 max-w-[38rem] border-t border-rule pt-4 font-serif italic text-ink-2">
                    Written answers are used up for today, so these are the pages that match best.
                  </p>
                )}
                {run.error && <p className="mt-6 font-serif text-lg text-accent">{run.error}</p>}
              </motion.div>
            )}
          </AnimatePresence>
        </div>

        {run.status === "done" && run.done && run.done.cited.length > 0 && <Feedback queryId={run.done.query_id} />}
      </div>

      <Sources run={run} active={active} />
    </motion.article>
  );
}

function Meta({ run }: { run: Run }) {
  if (!run.done) return <p className="smallcaps mt-3 h-5 text-[0.75rem] text-ink-2" />;
  const seconds = (run.done.latency_ms / 1000).toFixed(1);
  const parts = [run.done.cached ? "From earlier answers" : `Answered in ${seconds} s`];
  if (run.done.cited.length) {
    const n = run.done.cited.length;
    parts.push(`${n} ${n === 1 ? "source" : "sources"} cited`);
  }
  return (
    <motion.p initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={calm} className="smallcaps figures mt-3 h-5 text-[0.75rem] text-ink-2">
      {parts.join("  ·  ")}
    </motion.p>
  );
}

function Sources({ run, active }: { run: Run; active: number | null }) {
  const [showRest, setShowRest] = useState(false);
  if (run.sources.length === 0) return null;

  const cited = run.done?.cited ?? [];
  const byNumber = new Map(run.sources.map((s) => [s.number, s]));
  // While the answer is being written, every passage is listed; afterwards the cited ones come first.
  const main = run.done ? cited.map((n) => byNumber.get(n)).filter((s): s is Source => !!s) : run.sources;
  const rest = run.done ? run.sources.filter((s) => !cited.includes(s.number)) : [];

  return (
    <aside className="lg:col-span-4 lg:pt-3" aria-label="Sources">
      {main.length > 0 && (
        <>
          <h3 className="smallcaps border-b border-rule pb-2 text-[0.75rem] text-ink-2">{run.done ? "Sources" : "Passages found"}</h3>
          <ol className="mt-2">
            {main.map((s) => (
              <SourceItem key={s.number} source={s} active={active === s.number} />
            ))}
          </ol>
        </>
      )}
      {rest.length > 0 && (
        <div className={main.length ? "mt-6" : ""}>
          <button
            type="button"
            aria-expanded={showRest}
            onClick={() => setShowRest((v) => !v)}
            className="smallcaps flex w-full items-baseline justify-between border-b border-rule pb-2 text-left text-[0.75rem] text-ink-2 transition-colors duration-150 hover:text-ink"
          >
            <span>{main.length ? "Also searched" : "Best matches"}</span>
            <span className="figures">{showRest || !main.length ? "Hide" : rest.length}</span>
          </button>
          <AnimatePresence initial={false}>
            {(showRest || !main.length) && (
              <motion.ol
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0, transition: quick }}
                transition={calm}
                className="mt-2"
              >
                {rest.map((s) => (
                  <SourceItem key={s.number} source={s} active={false} muted={main.length > 0} />
                ))}
              </motion.ol>
            )}
          </AnimatePresence>
        </div>
      )}
    </aside>
  );
}

function SourceItem({ source, active, muted = false }: { source: Source; active: boolean; muted?: boolean }) {
  const section = source.heading_path && source.heading_path !== source.title ? source.heading_path : null;
  return (
    <motion.li
      layout="position"
      transition={calm}
      id={`source-${source.number}`}
      className={`-mx-3 grid scroll-mt-6 grid-cols-[1.75rem_1fr] px-3 py-2.5 transition-colors duration-200 target:bg-mark ${
        active ? "bg-mark" : ""
      }`}
    >
      <span className={`figures pt-0.5 font-display text-lg font-semibold leading-none ${muted ? "text-ink-2" : "text-accent"}`}>
        {source.number}
      </span>
      <div className="min-w-0">
        <a
          href={source.url}
          target="_blank"
          rel="noopener noreferrer"
          className="font-serif text-[1.05rem] leading-snug underline decoration-transparent underline-offset-4 transition-colors duration-150 hover:decoration-accent"
        >
          {source.title}
        </a>
        <p className="mt-0.5 truncate text-sm text-ink-2">
          <span className="smallcaps text-[0.68rem]">{source.category}</span>
          {section && <span className="italic"> · {section.replace(`${source.title} — `, "")}</span>}
        </p>
      </div>
    </motion.li>
  );
}

function Feedback({ queryId }: { queryId: string }) {
  const [state, setState] = useState<"ask" | "sending" | "thanks" | "failed">("ask");

  async function send(value: 1 | -1) {
    setState("sending");
    try {
      await sendFeedback(queryId, value);
      setState("thanks");
    } catch {
      setState("failed");
    }
  }

  return (
    <div className="mt-12 flex min-h-10 max-w-[38rem] items-center gap-5 border-t border-rule pt-4 text-ink-2">
      <AnimatePresence mode="wait" initial={false}>
        {state === "thanks" ? (
          <motion.p key="thanks" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={quick} className="font-serif italic">
            Noted. Thank you.
          </motion.p>
        ) : (
          <motion.div key="ask" exit={{ opacity: 0 }} transition={quick} className="flex items-baseline gap-5">
            <span className="font-serif italic">{state === "failed" ? "That did not save. Try again?" : "Did this answer the question?"}</span>
            {([
              [1, "Yes"],
              [-1, "No"],
            ] as const).map(([value, label]) => (
              <button
                key={value}
                type="button"
                disabled={state === "sending"}
                onClick={() => send(value)}
                className="smallcaps text-[0.8rem] text-ink underline decoration-rule underline-offset-4 transition-colors duration-150 hover:text-accent hover:decoration-accent disabled:opacity-50"
              >
                {label}
              </button>
            ))}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
