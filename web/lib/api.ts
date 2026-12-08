export type PlayerInput = { player_name: string; position?: string; minutes?: number; goals?: number; assists?: number; age?: number; };
export type Prediction = { value_eur: number; low_eur?: number; high_eur?: number; reasons?: Array<{ label: string; impact: number }> };
export type Player = { id: string; name: string; club?: string; position?: string; age?: number; appearances?: number };

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000";

export async function predictPlayer(input: PlayerInput): Promise<Prediction> {
  const response = await fetch(`${API_URL}/v1/predict`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(input) });
  if (!response.ok) throw new Error(`Prediction request failed: ${response.status}`);
  return response.json() as Promise<Prediction>;
}

export async function searchPlayers(query: string): Promise<Player[]> {
  const response = await fetch(`${API_URL}/v1/players?q=${encodeURIComponent(query)}`, { cache: "no-store" });
  if (!response.ok) throw new Error(`Player search failed: ${response.status}`);
  const data = await response.json();
  return (Array.isArray(data) ? data : data.players ?? []) as Player[];
}
