import { AnimatePresence, motion, useAnimate } from "motion/react";
import { useRef, useState, type FormEvent } from "react";
import { ApiError, login } from "../api";
import { calm, quick } from "../motion";
import DieSlot from "./DieSlot";

const MIN_ROLL_MS = 650; // the die needs a moment in the air, even when the server is fast
const SHOW_RESULT_MS = 1100;

export default function Login({ notice, onLoggedIn }: { notice: string | null; onLoggedIn: () => void }) {
  const [password, setPassword] = useState("");
  const [rolling, setRolling] = useState(false);
  const [result, setResult] = useState(20);
  const [caption, setCaption] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(notice);
  const [busy, setBusy] = useState(false);
  const [field, animate] = useAnimate();
  const input = useRef<HTMLInputElement>(null);

  async function submit(e: FormEvent) {
    e.preventDefault();
    if (busy || !password) return;
    setBusy(true);
    setError(null);
    setCaption(null);
    setRolling(true);
    const started = performance.now();

    let outcome: "ok" | "wrong" | "limited" | "error" = "ok";
    let message = "";
    try {
      await login(password);
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) {
        outcome = "wrong";
        message = "That is not the password.";
      } else if (err instanceof ApiError && err.status === 429) {
        outcome = "limited";
        message = `Too many tries. Wait ${err.retryAfter ?? 60} seconds, then try again.`;
      } else {
        outcome = "error";
        message = "The server did not answer. Try again in a moment.";
      }
    }

    await new Promise((r) => setTimeout(r, Math.max(0, MIN_ROLL_MS - (performance.now() - started))));
    setResult(outcome === "ok" ? 20 : 1);
    setRolling(false);

    if (outcome === "ok") {
      setCaption("Natural 20");
      await new Promise((r) => setTimeout(r, SHOW_RESULT_MS));
      onLoggedIn();
      return;
    }
    setCaption(outcome === "wrong" ? "Natural 1" : null);
    setError(message);
    setBusy(false);
    setPassword("");
    animate(field.current, { x: [0, -10, 9, -6, 4, 0] }, { duration: 0.42, ease: "easeOut" });
    input.current?.focus();
  }

  return (
    <div className="mx-auto grid min-h-svh max-w-6xl grid-rows-[auto_1fr_auto] px-6 sm:px-10">
      <header className="flex items-baseline justify-between pt-7">
        <span className="font-display text-xl font-semibold tracking-tight">Rules Codex</span>
        <span className="smallcaps hidden text-[0.75rem] text-ink-2 sm:inline">D&amp;D fifth edition</span>
      </header>

      <main className="grid items-center gap-y-6 py-10 lg:grid-cols-12 lg:gap-x-10">
        <div className="order-2 lg:order-1 lg:col-span-5">
          <h1 className="font-display text-[clamp(2.9rem,7vw,5.25rem)] font-semibold leading-[0.92] tracking-[-0.015em]">
            Rules, answered with chapter and verse.
          </h1>
          <p className="mt-6 max-w-md font-serif text-lg leading-relaxed text-ink-2">
            Ask about any spell, class, feat or item in the fifth edition wiki. Every answer names the page it came
            from. This table is private: enter the password your group shared.
          </p>

          <form onSubmit={submit} className="mt-10 max-w-md" noValidate>
            <label htmlFor="password" className="smallcaps text-[0.75rem] text-ink-2">
              Password
            </label>
            <div ref={field} className="mt-2 flex items-end gap-3">
              <input
                ref={input}
                id="password"
                type="password"
                autoComplete="current-password"
                autoFocus
                required
                maxLength={200}
                value={password}
                disabled={busy}
                onChange={(e) => setPassword(e.target.value)}
                aria-invalid={error ? true : undefined}
                aria-describedby={error ? "login-error" : undefined}
                className="min-w-0 flex-1 border-b border-ink/40 bg-transparent pb-2 font-serif text-2xl outline-none transition-colors duration-150 placeholder:text-ink-2/50 focus:border-accent disabled:opacity-60"
              />
              <button
                type="submit"
                disabled={busy || !password}
                className="smallcaps h-11 shrink-0 bg-accent px-6 text-[0.8rem] font-bold text-accent-ink transition-opacity duration-150 hover:opacity-90 disabled:opacity-40"
              >
                Enter
              </button>
            </div>
            <div className="mt-3 min-h-6" aria-live="polite">
              <AnimatePresence>
                {error && (
                  <motion.p
                    id="login-error"
                    initial={{ opacity: 0, y: -4 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0 }}
                    transition={quick}
                    className="font-serif text-accent"
                  >
                    {error}
                  </motion.p>
                )}
              </AnimatePresence>
            </div>
          </form>
        </div>

        <figure className="relative order-1 lg:order-2 lg:col-span-7">
          <DieSlot rolling={rolling} result={result} className="mx-auto aspect-square w-[min(62vw,22rem)] lg:w-full lg:max-w-[30rem]" />
          <figcaption className="pointer-events-none absolute inset-x-0 bottom-0 text-center" aria-live="polite">
            <AnimatePresence>
              {caption && (
                <motion.span
                  key={caption}
                  initial={{ opacity: 0, y: 8 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0 }}
                  transition={{ ...calm, delay: 0.55 }}
                  className="smallcaps inline-block text-[0.85rem] text-ink-2"
                >
                  {caption}
                </motion.span>
              )}
            </AnimatePresence>
          </figcaption>
        </figure>
      </main>

      <footer className="flex flex-wrap justify-between gap-x-8 gap-y-2 border-t border-rule py-5 text-sm text-ink-2">
        <span>
          Text from{" "}
          <a className="underline decoration-rule underline-offset-4 hover:decoration-accent" href="https://dnd5e.wikidot.com">
            dnd5e.wikidot.com
          </a>
          , under CC BY-SA 3.0.
        </span>
        <span>Unofficial. Not affiliated with Wizards of the Coast.</span>
      </footer>
    </div>
  );
}
