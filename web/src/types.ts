// Shapes of the JSON that the Python engine returns. Only the parts the interface reads are typed.
export type Json = any // eslint-disable-line @typescript-eslint/no-explicit-any
export type Level = 'info' | 'good' | 'warning' | 'critical'
export interface Decision { stage: string; title: string; reason: string; level: Level; column: string | null; question: string | null; evidence: Json }
export interface Column { name: string; role: string; missing: number; missing_rate: number; unique: number; examples: string[]; histogram?: { counts: number[]; edges: number[] }; top?: { value: string; count: number }[]; median?: number; min?: number | string; max?: number | string; outliers?: number }
export interface Overview {
  load: { name: string; rows_total: number; rows_used: number; columns: number; sampled: boolean; bytes: number }
  profile: { rows: number; rows_total: number; n_columns: number; columns: Column[]; quality_score: number; issues: { level: Level; title: string; detail: string }[]; duplicates: number; missing_rate: number; association: { names: string[]; matrix: number[][] }; target_suggestions: { name: string; task: string; why: string }[] }
  target: string | null
  preview: { columns: string[]; rows: Json[][] }
  settings: Settings
}
export interface Settings { target: string | null; drop: string[]; keep: string[]; time_column: string | null; formulas: { name: string; formula: string }[] }
export interface Report {
  target: string; task: 'binary' | 'multiclass' | 'regression'; classes: string[] | null; positive: string | null; budget: string
  rows: { train: number; test: number }; verdict: { level: string; title: string; text: string }; evaluation: Json; model: Json; leaderboard: Json[]; race: Json[]; tuning: Json[]; tuner: string
  decisions: Decision[]; inputs: string[]; features: Json[]; importance: { column: string; importance: number; std: number }[]; shap: Json; dependence: Json[]; conformal: Json; learning_curve: Json[]; stress: Json[]
  code: string; form: Json[]; next_steps: string[]; runs: Json[]; seconds: number
}
export interface RowExplanation { row: number | null; base: number; value: number; focus: string | null; actual: Json; prediction: Json; record: Record<string, Json>; parts: { column: string; value: Json; contribution: number; error: number }[] }
export interface Reply { text: string; blocks: Json[]; trace: { tool: string; args: Json }[]; changed: string[]; error?: boolean; note?: string; by?: string }
export interface Demo { key: string; file: string; overview: Overview; result: Report; rows: Record<string, RowExplanation>; flips?: Record<string, Json>; fairness: Record<string, Json>; script: string; verify: Json; predicted: Json; example: string; chat: { question: string; answer: Reply }[] }
