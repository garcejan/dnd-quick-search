// Shared motion: exponential ease-out, short durations, no bounce.
export const ease = [0.16, 1, 0.3, 1] as const;
export const quick = { duration: 0.18, ease };
export const calm = { duration: 0.45, ease };
