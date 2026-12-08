import type { Metadata } from "next";
import "./globals.css";
import { ThemeToggle } from "@/components/ui";

export const metadata: Metadata = { title: "Transfer Value Predictor", description: "Explore estimated football player market values." };

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body><header className="border-b border-[var(--border)] bg-[var(--surface)]"><div className="mx-auto flex max-w-6xl items-center justify-between px-6 py-4"><strong>Transfer Value Predictor</strong><ThemeToggle /></div></header><main className="mx-auto max-w-6xl px-6 py-12">{children}</main></body></html>;
}
