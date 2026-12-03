import { lazy, Suspense } from "react";

// three.js is ~150 kB gzipped, so it loads after the text has drawn.
const Die = lazy(() => import("./Die"));

export default function DieSlot(props: { rolling: boolean; result: number; className?: string }) {
  return (
    <Suspense fallback={<div className={props.className} />}>
      <Die {...props} />
    </Suspense>
  );
}
