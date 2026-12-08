import type { Metadata } from "next";
import "./globals.css";
import { ThemeToggle } from "@/components/ui";
import { PageTransition } from "@/components/page-transition";

export const metadata: Metadata = { title: { default: "Transfer Value Predictor", template: "%s | Transfer Value Predictor" }, description: "Explore evidence-based football player market-value estimates with uncertainty ranges.", openGraph: { title: "Transfer Value Predictor", description: "Explore evidence-based football player market-value estimates.", type: "website", images: ["/opengraph.svg"] }, twitter: { card: "summary_large_image", title: "Transfer Value Predictor", description: "Explore football player market-value estimates." } };

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body><header className="border-b border-[var(--border)] bg-[var(--surface)]"><div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-4 sm:px-6"><a href="/" className="font-semibold" aria-label="Transfer Value Predictor home">Transfer Value Predictor</a><nav aria-label="Primary navigation" className="flex items-center gap-3 text-sm sm:gap-4"><a href="/compare">Compare</a><a href="/about">How it works</a><ThemeToggle /></nav></div></header><main className="mx-auto max-w-6xl px-4 py-8 sm:px-6 sm:py-12"><PageTransition>{children}</PageTransition></main></body></html>;
}
