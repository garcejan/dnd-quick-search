import { AnimatePresence, LayoutGroup, motion } from "motion/react";
import { useCallback, useEffect, useRef, useState, type FormEvent, type ReactNode } from "react";
import { ApiError, streamAnswer, type Done, type Filters, type Session, type Source } from "../api";
import { calm, quick } from "../motion";
import Answer from "./Answer";

export type Run = {
  id: number;
  question: string;
  status: "searching" | "writing" | "done" | "error";
  sources: Source[];
  answer: string;
  done: Done | null;
  error: string | null;
};

const MAX_CHARS = 500;
const number = new Intl.NumberFormat("en");

export default function Codex({
  session,
  onLoggedOut,
}: {
  session: Session;
  onLoggedOut: (message: string | null) => void;
}) {
  const [question, setQuestion] = useState("");
  const [category, setCategory] = useState<string | null>(null);
  const [includeUa, setIncludeUa] = useState(false);
  const [includeHomebrew, setIncludeHomebrew] = useState(false);
  const [run, setRun] = useState<Run | null>(null);
  const controller = useRef<AbortController | null>(null);
  const input = useRef<HTMLTextAreaElement>(null);
  const nextId = useRef(1);

  useEffect(() => () => controller.current?.abort(), []);

  const update = (id: number, patch: (r: Run) => Partial<Run>) =>
    setRun((r) => (r && r.id === id ? { ...r, ...patch(r) } : r));

  const ask = useCallback(
    async (text: string) => {
      const q = text.trim();
      if (!q) return;
      controller.current?.abort();
      const ctrl = new AbortController();
      controller.current = ctrl;
      const id = nextId.current++;
      setRun({ id, question: q, status: "searching", sources: [], answer: "", done: null, error: null });

      const filters: Filters = {
        categories: category ? [category] : null,
        include_ua: includeUa,
        include_homebrew: includeHomebrew,
      };
      try {
        await streamAnswer(
          q,
          filters,
          {
            onSources: (sources) => update(id, () => ({ sources, status: "writing" })),
            onToken: (t) => update(id, (r) => ({ answer: r.answer + t })),
            onDone: (done) => update(id, (r) => ({ done, status: r.status === "error" ? "error" : "done" })),
            onError: (error) => update(id, () => ({ error, status: "error" })),
          },
          ctrl.signal,
        );
      } catch (err) {
        if (ctrl.signal.aborted) return;
        if (err instanceof ApiError && err.status === 401) {
          onLoggedOut("Your session has ended. Enter the password again.");
          return;
        }
        let error = "The server did not answer. Try again in a moment.";
        if (err instanceof ApiError && err.status === 429) {
          error = `That is a lot of questions in a short time. Try again in ${err.retryAfter ?? 60} seconds.`;
        } else if (err instanceof ApiError && err.status === 422) {
          error = `Questions can be up to ${MAX_CHARS} characters.`;
        }
        update(id, () => ({ error, status: "error" }));
      }
    },
    [category, includeUa, includeHomebrew, onLoggedOut],
  );

  // Grow the question box with its text (CSSOM, so the strict CSP allows it).
  function fit() {
    const el = input.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${el.scrollHeight}px`;
  }

  function submit(e: FormEvent) {
    e.preventDefault();
    ask(question);
  }

  function askExample(text: string) {
    setQuestion(text);
    requestAnimationFrame(fit);
    ask(text);
  }

  const busy = run?.status === "searching" || run?.status === "writing";
  const options = [{ id: null, label: "Everything" }, ...session.categories.filter((c) => c.id !== "other")];

  return (
    <div className="mx-auto min-h-svh max-w-6xl px-6 sm:px-10">
      <header className="flex items-baseline justify-between border-b border-rule pb-4 pt-7">
        <button
          className="font-display text-xl font-semibold tracking-tight"
          onClick={() => {
            controller.current?.abort();
            setRun(null);
            setQuestion("");
            requestAnimationFrame(fit);
            input.current?.focus();
          }}
        >
          Rules Codex
        </button>
        {session.auth_enabled && (
          <button
            onClick={() => onLoggedOut(null)}
            className="smallcaps text-[0.75rem] text-ink-2 transition-colors duration-150 hover:text-accent"
          >
            Log out
          </button>
        )}
      </header>

      <LayoutGroup>
        <main className="pb-24">
          <AnimatePresence initial={false}>
            {!run && (
              <motion.section
                key="intro"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                transition={calm}
                className="pt-16 sm:pt-24"
              >
                <h1 className="max-w-3xl font-display text-[clamp(2.6rem,6.4vw,4.75rem)] font-semibold leading-[0.95] tracking-[-0.015em]">
                  What does the rulebook say?
                </h1>
                <p className="mt-6 max-w-xl font-serif text-lg leading-relaxed text-ink-2">
                  Answers come from the fifth edition wiki and cite the page behind every fact.
                  {session.pages && session.chunks ? (
                    <>
                      {" "}
                      The codex holds <span className="figures">{number.format(session.pages)}</span> pages, split into{" "}
                      <span className="figures">{number.format(session.chunks)}</span> passages.
                    </>
                  ) : null}
                </p>
              </motion.section>
            )}
          </AnimatePresence>

          <form onSubmit={submit} className={run ? "pt-8" : "pt-12"}>
            <label htmlFor="question" className="sr-only">
              Your rules question
            </label>
            <div className="flex items-end gap-3 border-b border-ink/40 transition-colors duration-150 focus-within:border-accent sm:gap-5">
              <textarea
                ref={input}
                id="question"
                rows={1}
                maxLength={MAX_CHARS}
                autoFocus
                value={question}
                onChange={(e) => {
                  setQuestion(e.target.value);
                  fit();
                }}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    ask(question);
                  }
                }}
                placeholder="Can Counterspell stop Shield?"
                className="min-w-0 flex-1 resize-none overflow-hidden bg-transparent py-3 font-serif text-[clamp(1.35rem,2.6vw,1.9rem)] leading-snug outline-none placeholder:text-ink-2/45"
              />
              <button
                type="submit"
                disabled={!question.trim() || busy}
                className="smallcaps mb-3 h-11 shrink-0 bg-accent px-6 text-[0.8rem] font-bold text-accent-ink transition-opacity duration-150 hover:opacity-90 disabled:opacity-40"
              >
                Ask
              </button>
            </div>

            <div className="mt-4 flex flex-wrap items-baseline gap-x-8 gap-y-3">
              <fieldset className="-mx-6 flex items-baseline gap-y-1 overflow-x-auto px-4 [scrollbar-width:none] sm:mx-0 sm:-ml-2 sm:flex-wrap sm:overflow-visible sm:px-0">
                <legend className="sr-only">Search in</legend>
                {options.map((o) => {
                  const active = category === o.id;
                  return (
                    <button
                      key={o.id ?? "all"}
                      type="button"
                      aria-pressed={active}
                      onClick={() => setCategory(o.id)}
                      className={`relative shrink-0 whitespace-nowrap px-2 py-1 text-[0.95rem] transition-colors duration-150 ${
                        active ? "text-ink" : "text-ink-2 hover:text-ink"
                      }`}
                    >
                      {o.label}
                      {active && (
                        <motion.span
                          layoutId="category-mark"
                          transition={quick}
                          className="absolute inset-x-2 -bottom-px h-0.5 bg-accent"
                        />
                      )}
                    </button>
                  );
                })}
              </fieldset>
              <div className="flex flex-wrap gap-x-6 gap-y-2 text-[0.95rem] text-ink-2">
                <Toggle checked={includeUa} onChange={setIncludeUa}>
                  Unearthed Arcana
                </Toggle>
                <Toggle checked={includeHomebrew} onChange={setIncludeHomebrew}>
                  Homebrew
                </Toggle>
              </div>
            </div>
          </form>

          <AnimatePresence initial={false}>
            {!run && (
              <motion.section
                key="examples"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                transition={calm}
                className="mt-16 max-w-2xl"
              >
                <h2 className="smallcaps text-[0.75rem] text-ink-2">Questions to start with</h2>
                <ul className="mt-3 divide-y divide-rule border-y border-rule">
                  {session.examples.map((ex) => (
                    <li key={ex}>
                      <button
                        type="button"
                        onClick={() => askExample(ex)}
                        className="group flex w-full items-baseline justify-between gap-6 py-3 text-left font-serif text-lg"
                      >
                        <span className="transition-colors duration-150 group-hover:text-accent">{ex}</span>
                        <span className="smallcaps text-[0.75rem] text-ink-2 opacity-0 transition-opacity duration-150 group-hover:opacity-100 group-focus-visible:opacity-100">
                          Ask
                        </span>
                      </button>
                    </li>
                  ))}
                </ul>
              </motion.section>
            )}
          </AnimatePresence>

          {run && <Answer key={run.id} run={run} chunks={session.chunks} />}
        </main>
      </LayoutGroup>

      <footer className="flex flex-wrap justify-between gap-x-8 gap-y-2 border-t border-rule py-5 text-sm text-ink-2">
        <span>
          Text from{" "}
          <a className="underline decoration-rule underline-offset-4 hover:decoration-accent" href="https://dnd5e.wikidot.com">
            dnd5e.wikidot.com
          </a>
          , under CC BY-SA 3.0. Answers are written by an AI model; check the sources.
        </span>
        <span>Unofficial. Not affiliated with Wizards of the Coast.</span>
      </footer>
    </div>
  );
}

function Toggle({
  checked,
  onChange,
  children,
}: {
  checked: boolean;
  onChange: (v: boolean) => void;
  children: ReactNode;
}) {
  return (
    <label className="flex cursor-pointer items-center gap-2 whitespace-nowrap transition-colors duration-150 hover:text-ink">
      <input
        type="checkbox"
        checked={checked}
        onChange={(e) => onChange(e.target.checked)}
        className="peer sr-only"
      />
      <span
        aria-hidden="true"
        className="grid size-3.5 place-items-center border border-ink-2 transition-colors duration-150 peer-checked:border-accent peer-checked:bg-accent peer-focus-visible:outline-2 peer-focus-visible:outline-offset-2 peer-focus-visible:outline-accent"
      >
        <span className={`size-1.5 rotate-45 bg-accent-ink ${checked ? "" : "opacity-0"}`} />
      </span>
      Include {children}
    </label>
  );
}
