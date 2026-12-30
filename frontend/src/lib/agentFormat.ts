import type {
  AgentOutput,
  AgentId,
  FatGrade,
  FibrosisStage,
  FlukeResult,
  InitialReading,
  LesionResult,
} from '../domain'
import { t } from './lang'

/** Short qualifiers shown beneath each stage value. */
export const FIBROSIS_NOTES: Record<FibrosisStage, string> = {
  F0: t('ไม่พบพังผืด', 'No fibrosis'),
  F1: t('พังผืดบริเวณ portal ไม่มี septa', 'Portal fibrosis, no septa'),
  F2: t('พังผืดพร้อม septa เล็กน้อย', 'Portal fibrosis, few septa'),
  F3: t('septa จำนวนมาก ยังไม่เป็นตับแข็ง', 'Many septa, no cirrhosis'),
  F4: t('ตับแข็ง', 'Cirrhosis'),
}

export const FAT_NOTES: Record<FatGrade, string> = {
  S0: t('ต่ำกว่า 5%', 'Below 5%'),
  S1: '5–33%',
  S2: '34–66%',
  S3: t('มากกว่า 66%', 'Above 66%'),
}

/** One-line summary of an agent's answer, used on cards and in reports. */
export function formatAgentValue(agentId: AgentId, value: unknown): string {
  switch (agentId) {
    case 'fibrosis':
      return value as FibrosisStage
    case 'steatosis':
      return value === 'Positive' ? t('มีไขมัน', 'Fat') : value === 'Negative' ? t('ไม่มีไขมัน', 'No fat') : String(value) // reviews saved by 3.0.0 and 3.1.0 hold yes or no
    case 'fluke':
      return (value as FlukeResult) === 'Positive' ? t('มีปัจจัยเสี่ยง', 'Risk factors present') : t('ไม่พบปัจจัยเสี่ยง', 'No risk factors')
    case 'lesion': {
      const result = value as LesionResult
      if (!result || result.findings.length === 0) return t('ไม่พบตำแหน่ง', 'None found')
      const counts = new Map<string, number>()
      for (const f of result.findings) counts.set(f.label, (counts.get(f.label) ?? 0) + 1)
      return [...counts.entries()].map(([label, n]) => (n > 1 ? `${label} x${n}` : label)).join(', ')
    }
    default:
      return String(value)
  }
}

/** What the system says. A lesion class is always a suspicion, never a diagnosis. */
export function aiAnswer(output: AgentOutput): string {
  if (output.headline) return output.headline
  const text = formatAgentValue(output.agentId, output.value)
  const found = output.agentId === 'lesion' && (output.value as LesionResult).findings.length > 0
  return found ? `${t('สงสัย', 'Suspected')} ${text}` : text
}

export const CANNOT_TELL = t('บอกไม่ได้', 'Cannot tell')
export const FIRST_LESION = {
  none: t('ไม่พบก้อน', 'No lesion'),
  benign: t('มีก้อน น่าจะไม่ร้าย', 'Lesion, likely benign'),
  malignant: t('มีก้อน สงสัยร้าย', 'Lesion, suspicious'),
}

/** The reading made before the answers were shown, or null when that step was skipped or did not ask about this topic. */
export function firstReadingOf(first: InitialReading, id: AgentId): string | null {
  if (first.skipped || id === 'fluke') return null
  const value = first[id]
  return value === null ? CANNOT_TELL : id === 'lesion' ? FIRST_LESION[value as keyof typeof FIRST_LESION] : value
}
