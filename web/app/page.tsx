import { Card } from "@/components/ui";
import { PlayerSearch } from "@/components/player-search";

export default function Home() {
  return <div className="space-y-10"><section className="max-w-3xl space-y-5"><p className="font-semibold text-[var(--accent)]">Premier League analytics</p><h1 className="text-5xl font-bold tracking-tight sm:text-6xl">A clearer way to explore player value.</h1><p className="text-xl text-[var(--muted)]">Search for a player and explore an evidence-based market-value estimate with a range and plain-language reasons.</p><PlayerSearch /></section><div className="grid gap-5 md:grid-cols-3"><Card><h2 className="font-semibold">Estimated value</h2><p className="mt-2 text-[var(--muted)]">A model-based estimate in euros.</p></Card><Card><h2 className="font-semibold">Prediction range</h2><p className="mt-2 text-[var(--muted)]">A more honest view of uncertainty.</p></Card><Card><h2 className="font-semibold">Why this value?</h2><p className="mt-2 text-[var(--muted)]">See the strongest model signals.</p></Card></div></div>;
}
