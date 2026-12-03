import { AnimatePresence, motion } from "motion/react";
import { useCallback, useEffect, useState } from "react";
import { getSession, logout, type Session } from "./api";
import Codex from "./components/Codex";
import Login from "./components/Login";
import { calm } from "./motion";

export default function App() {
  const [session, setSession] = useState<Session | null>(null);
  const [failed, setFailed] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      setSession(await getSession());
      setFailed(false);
    } catch {
      setFailed(true);
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  const onLoggedIn = useCallback(() => {
    setNotice(null);
    refresh();
  }, [refresh]);

  const onLoggedOut = useCallback(
    async (message: string | null) => {
      if (message === null) await logout();
      setNotice(message);
      await refresh();
    },
    [refresh],
  );

  if (failed) {
    return (
      <main className="mx-auto max-w-xl px-6 pt-32">
        <h1 className="font-display text-4xl font-semibold">The codex is out of reach.</h1>
        <p className="mt-4 font-serif text-lg text-ink-2">
          The server did not answer. Check that it is running, then{" "}
          <button className="underline decoration-rule underline-offset-4 hover:decoration-accent" onClick={refresh}>
            try again
          </button>
          .
        </p>
      </main>
    );
  }

  if (!session) return null; // a blank page for the few milliseconds before /session answers

  const view = session.authenticated ? "codex" : "login";
  return (
    <AnimatePresence mode="wait" initial={false}>
      <motion.div
        key={view}
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        exit={{ opacity: 0 }}
        transition={calm}
      >
        {view === "codex" ? (
          <Codex session={session} onLoggedOut={onLoggedOut} />
        ) : (
          <Login notice={notice} onLoggedIn={onLoggedIn} />
        )}
      </motion.div>
    </AnimatePresence>
  );
}
