import type { Metadata } from "next";
import "./globals.css";
import { ThemeToggle } from "@/components/ui";
import { PageTransition } from "@/components/page-transition";

export const metadata: Metadata = { title: "Transfer Value Predictor", description: "Explore estimated football player market values." };

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body><header className="border-b border-[var(--border)] bg-[var(--surface)]"><div className="mx-auto flex max-w-6xl items-center justify-between px-6 py-4"><strong>Transfer Value Predictor</strong><nav className="flex items-center gap-4 text-sm"><a href="/compare">Compare</a><a href="/about">How it works</a><ThemeToggle /></nav></div></header><main className="mx-auto max-w-6xl px-6 py-12"><PageTransition>{children}</PageTransition></main></body></html>;
}
