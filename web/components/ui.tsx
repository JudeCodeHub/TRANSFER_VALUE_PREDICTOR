"use client";

import { useEffect, useState } from "react";

export function Button({ children, ...props }: React.ButtonHTMLAttributes<HTMLButtonElement>) {
  return <button className="rounded-xl bg-[var(--accent)] px-4 py-2 font-semibold text-white transition hover:opacity-90" {...props}>{children}</button>;
}

export function Card({ children }: { children: React.ReactNode }) {
  return <section className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-6 shadow-sm">{children}</section>;
}

export function ThemeToggle() {
  const [dark, setDark] = useState(false);
  useEffect(() => { setDark(document.documentElement.dataset.theme === "dark"); }, []);
  const toggle = () => { const next = !dark; document.documentElement.dataset.theme = next ? "dark" : "light"; setDark(next); };
  return <Button onClick={toggle} aria-label="Toggle theme">{dark ? "Light" : "Dark"}</Button>;
}
