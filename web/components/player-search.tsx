"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { searchPlayers, type Player } from "@/lib/api";

export function PlayerSearch() {
  const [query, setQuery] = useState("");
  const [players, setPlayers] = useState<Player[]>([]);
  const [active, setActive] = useState(0);
  const [loading, setLoading] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(() => { if (timer.current) clearTimeout(timer.current); if (!query.trim()) { setPlayers([]); return; } timer.current = setTimeout(async () => { setLoading(true); try { setPlayers(await searchPlayers(query)); setActive(0); } catch { setPlayers([]); } finally { setLoading(false); } }, 250); return () => { if (timer.current) clearTimeout(timer.current); }; }, [query]);
  return <div className="relative"><label htmlFor="player-search" className="sr-only">Search for a player</label><input id="player-search" value={query} onChange={(e) => setQuery(e.target.value)} onKeyDown={(e) => { if (e.key === "ArrowDown") { e.preventDefault(); setActive((v) => Math.min(v + 1, players.length - 1)); } if (e.key === "ArrowUp") { e.preventDefault(); setActive((v) => Math.max(v - 1, 0)); } if (e.key === "Enter" && players[active]) window.location.href = `/players/${players[active].id}`; }} placeholder="Search a player, e.g. Bukayo Saka" className="w-full rounded-2xl border border-[var(--border)] bg-[var(--surface)] px-5 py-4 text-lg shadow-sm outline-none focus:border-[var(--accent)]" aria-controls="player-results" aria-expanded={players.length > 0} />{loading && <span className="absolute right-4 top-4 text-sm text-[var(--muted)]">Searching…</span>}{players.length > 0 && <ul id="player-results" role="listbox" className="absolute z-10 mt-2 w-full overflow-hidden rounded-xl border border-[var(--border)] bg-[var(--surface)] shadow-lg">{players.map((player, index) => <li key={player.id} role="option" aria-selected={index === active} className={index === active ? "bg-[var(--accent-soft)]" : ""}><Link className="block px-4 py-3" href={`/players/${player.id}`}><span className="font-semibold">{player.name}</span><span className="ml-2 text-sm text-[var(--muted)]">{player.club ?? player.position ?? "Player"}</span></Link></li>)}</ul>}</div>;
}
