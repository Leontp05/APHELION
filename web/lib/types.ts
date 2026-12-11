export type Term =
  | "distance" | "velocity" | "tilt" | "legs" | "fuel" | "time" | "proximity" | "terminal";

export const TERM_ORDER: Term[] = [
  "distance",
  "velocity",
  "tilt",
  "legs",
  "fuel",
  "time",
  "proximity",
  "terminal",
];

export const TERM_COLORS: Record<Term, string> = {
  distance: "#6fd3ff",
  velocity: "#7ee0b8",
  tilt: "#c9a6ff",
  legs: "#3ddc97",
  fuel: "#ff8f5e",
  time: "#8b95a7",
  proximity: "#ffd479",
  terminal: "#ffb454",
};

export interface EpisodeMetrics {
  landed?: boolean;
  crashed?: boolean;
  on_pad?: boolean;
  timed_out?: boolean;
  out_of_bounds?: boolean;
  steps?: number;
  fuel_used?: number;
  final_x?: number;
  final_angle?: number;
  touchdown_speed?: number;
  terms_return?: number;
  action_switches?: number;
  action_switch_rate?: number;
  builtin_score?: number;
}

export interface Episode {
  policy: string;
  condition: string;
  seed: number;
  outcome: "on_pad" | "crashed" | "off_pad" | "timeout" | "unknown";
  category: string;
  metrics: EpisodeMetrics;
  steps: number;
  terrain: { points: number[][]; pad: number[] };
  obs0: number[];
  physics: { gravity?: number; eng?: number; wind?: number; turb?: number; level?: number };
  /** [x, y, vx, vy, angle, legLeft, legRight] per step (observation after the step). */
  frames: number[][];
  actions: number[];
  terms: Record<Term, number[]>;
  cum: number[];
}

export interface EvalStats {
  n: number;
  on_pad_rate: number;
  ci95: [number, number];
  landed_rate: number;
  crash_rate: number;
  timeout_rate: number;
  mean_steps: number;
  mean_fuel: number;
  mean_touchdown_speed: number;
  mean_final_abs_x: number;
  builtin_score: number;
}

export interface Policy {
  id: string;
  label: string;
  note: string;
  run: string;
  steps: number;
  eval: Record<string, EvalStats>;
}

export interface Condition {
  id: string;
  tag: string;
  gravity: number;
  blurb: string;
}

export interface Registry {
  policies: Policy[];
  conditions: Condition[];
  generated: string;
}

export interface TimelapseEpisode {
  step: number;
  outcome: string;
  steps: number;
  terrain: { points: number[][]; pad: number[] };
  frames: number[][];
  actions: number[];
}

export interface Timelapse {
  seed: number;
  terrain: { points: number[][]; pad: number[] };
  episodes: TimelapseEpisode[];
}

export interface PolicyMap {
  probs: number[][];
  ax1: number[];
  ax2: number[];
}

export type Maps = Record<"burn" | "steer" | "horizontal", PolicyMap>;

export interface GalleryItem {
  policy: string;
  condition: string;
  seed: number;
  category: string;
  outcome: string;
  steps: number;
  terrain: { points: number[][]; pad: number[] };
  frames: number[][];
  actions: number[];
}

export function outcomeLabel(outcome: string): string {
  switch (outcome) {
    case "on_pad":
      return "LANDED";
    case "crashed":
      return "CRASHED";
    case "off_pad":
      return "OFF PAD";
    case "timeout":
      return "TIMEOUT";
    default:
      return "—";
  }
}

export function outcomeColor(outcome: string): string {
  switch (outcome) {
    case "on_pad":
      return "var(--green)";
    case "crashed":
      return "var(--red)";
    case "off_pad":
      return "var(--amber)";
    case "timeout":
      return "var(--cyan)";
    default:
      return "var(--muted)";
  }
}
