import { useState } from 'react'
import type { AgentId, AgentOutput, AgentVerdict, FibrosisRisk, LesionResult, Region } from '../../domain'
import { FIBROSIS_RISKS, FIBROSIS_STAGES } from '../../domain'
import { AGENT_DISPLAY } from '../../config/agentDisplay'
import { EVIDENCE } from '../../config/evidence'
import { suspectedOptionsFor } from '../../config/lesionClasses'
import { aiAnswer, formatAgentValue } from '../../lib/agentFormat'
import type { AnnotationTool } from '../viewer/LayerControls'
import { CheckIcon, TrashIcon } from '../ui/Icons'
import { AgentValueEditor } from './AgentValueEditor'
import { t } from '../../lib/lang'

const RISK_GROUPS = [t('ต่ำ', 'Low'), t('ปานกลาง', 'Intermediate'), t('สูง', 'High')]

/** Where the answer sits among the possible ones. */
function Scale({ options, current, color }: { options: readonly string[]; current: string; color: string }) {
  return (
    <ol className="mt-3 flex max-w-[22rem] gap-1.5">
      {options.map((o) => (
        <li key={o} aria-current={o === current || undefined} className="flex-1">
          <span className="block h-2 rounded-full" style={{ background: o === current ? color : 'var(--color-sunken)' }} />
          <span className={`tnum mt-1 block text-[0.9rem] ${o === current ? 'font-semibold' : 'text-ink-muted'}`}>{o}</span>
        </li>
      ))}
    </ol>
  )
}

interface ReaderRowProps {
  output: AgentOutput
  verdict: AgentVerdict | undefined
  /** What the physician said before seeing this answer. */
  before: string | null
  marks: Region[]
  tool: AnnotationTool
  editing: boolean
  onEdit: (editing: boolean) => void
  onTool: (tool: AnnotationTool) => void
  onAgree: () => void
  onCorrect: (value: unknown, reason: string) => void
  onMarkLabel: (regionId: string, label: string) => void
  onMarkRemove: (regionId: string) => void
}

export function ReaderRow({
  output,
  verdict,
  before,
  marks,
  tool,
  editing,
  onEdit,
  onTool,
  onAgree,
  onCorrect,
  onMarkLabel,
  onMarkRemove,
}: ReaderRowProps) {
  const { agentId } = output
  const { label, color } = AGENT_DISPLAY[agentId]
  const [value, setValue] = useState<unknown>(verdict?.correctedValue ?? (agentId === 'fibrosis' ? null : output.value))
  const [reason, setReason] = useState(verdict?.reason ?? '')
  const corrected = verdict?.verdict === 'incorrect'
  const answer = corrected
    ? formatAgentValue(agentId, verdict.correctedValue)
    : aiAnswer(output)
  const lesions = agentId === 'lesion' && !corrected ? (output.value as LesionResult).findings : []

  return (
    <li className="border-line border-b px-6 py-5 lg:px-8">
      <div className="flex flex-wrap items-start gap-x-4 gap-y-3">
        <div className="min-w-[12rem] flex-1">
          <h3 className="text-ink-muted flex items-center gap-2 font-medium">
            <span className="h-2.5 w-2.5 rounded-full" style={{ background: color }} />
            {label}
          </h3>
          <p className="mt-0.5 text-[1.7rem] leading-[1.35] font-semibold">{answer}</p>
          {before && (
            <p className="text-ink-muted">
              {t('แพทย์อ่านก่อนเห็นผล', 'Physician before seeing this')}: {before}
            </p>
          )}
          {corrected && (
            <p className="text-modified-ink">
              {t('แพทย์แก้จาก', 'Physician changed it from')} {aiAnswer(output)}
            </p>
          )}
        </div>
        <div className="flex gap-2 pt-1">
          <button
            type="button"
            aria-pressed={verdict?.verdict === 'correct'}
            onClick={onAgree}
            className={`btn px-4! ${verdict?.verdict === 'correct' ? 'bg-verified text-white' : 'btn-quiet'}`}
          >
            {verdict?.verdict === 'correct' && <CheckIcon className="h-4 w-4" />}
            {t('เห็นด้วย', 'Agree')}
          </button>
          <button
            type="button"
            aria-expanded={editing}
            onClick={() => onEdit(!editing)}
            className={`btn px-4! ${corrected ? 'bg-modified-ink text-white' : 'btn-quiet'}`}
          >
            {t('แก้ไข', 'Correct')}
          </button>
        </div>
      </div>

      {agentId === 'fibrosis' && !corrected && (
        <Scale options={RISK_GROUPS} current={RISK_GROUPS[FIBROSIS_RISKS.indexOf(output.value as FibrosisRisk)]} color={color} />
      )}
      {agentId === 'fibrosis' && corrected && <Scale options={FIBROSIS_STAGES} current={answer} color={color} />}
      {lesions.length > 0 && (
        <ul className="mt-2 max-w-[22rem]">
          {lesions.map((f) => (
            <li key={f.findingId} className="flex items-center gap-3 py-1">
              <span className="min-w-0 flex-1 truncate">{f.label}</span>
              <span className="bg-sunken h-2 w-28 overflow-hidden rounded-full">
                <span className="block h-full rounded-full" style={{ width: `${f.confidence * 100}%`, background: color }} />
              </span>
              <span className="tnum w-10 text-right">{Math.round(f.confidence * 100)}%</span>
            </li>
          ))}
        </ul>
      )}

      <p className="mt-3 max-w-[38rem]">{output.rationale}</p>
      <p className="text-ink-muted tnum mt-1 max-w-[38rem] text-[0.95rem]">{EVIDENCE[agentId]}</p>

      {editing && (
        <form
          className="bg-page mt-4 rounded-xl p-4"
          onSubmit={(e) => {
            e.preventDefault()
            if (value !== null && reason.trim()) onCorrect(value, reason.trim())
          }}
        >
          <p className="mb-2 font-medium">{t('คำตอบที่ถูกต้อง', 'Correct answer')}</p>
          <AgentValueEditor
            agentId={agentId}
            value={value}
            aiValue={output.headline ? undefined : output.value}
            onChange={setValue}
            accent="var(--color-primary)"
          />
          <label className="mt-4 block font-medium">
            {t('เหตุผล', 'Reason')}
            <textarea
              required
              rows={2}
              value={reason}
              onChange={(e) => setReason(e.target.value)}
              className="field mt-1 font-normal"
            />
          </label>
          <MarkTools agentId={agentId} marks={marks} tool={tool} onTool={onTool} onLabel={onMarkLabel} onRemove={onMarkRemove} />
          <div className="mt-4 flex gap-2">
            <button className="btn btn-primary" disabled={value === null}>{t('ใช้คำตอบนี้', 'Use this answer')}</button>
            <button type="button" className="btn btn-quiet" onClick={() => onEdit(false)}>
              {t('ยกเลิก', 'Cancel')}
            </button>
          </div>
        </form>
      )}
    </li>
  )
}

interface MarkToolsProps {
  agentId: AgentId
  marks: Region[]
  tool: AnnotationTool
  onTool: (tool: AnnotationTool) => void
  onLabel: (regionId: string, label: string) => void
  onRemove: (regionId: string) => void
}

function MarkTools({ agentId, marks, tool, onTool, onLabel, onRemove }: MarkToolsProps) {
  const toggle = (next: AnnotationTool) => onTool(tool === next ? 'none' : next)
  const style = (t: AnnotationTool) => `btn ${tool === t ? 'bg-ink text-white' : 'btn-quiet'}`
  return (
    <div className="mt-4">
      <p className="font-medium">{t('ชี้ตำแหน่งบนภาพ (ไม่บังคับ)', 'Mark the place on the image (optional)')}</p>
      <div className="mt-2 flex gap-2">
        <button type="button" aria-pressed={tool === 'point'} className={style('point')} onClick={() => toggle('point')}>
          {t('ปักจุด', 'Point')}
        </button>
        <button type="button" aria-pressed={tool === 'box'} className={style('box')} onClick={() => toggle('box')}>
          {t('ตีกรอบ', 'Box')}
        </button>
      </div>
      {marks.map((m, i) => (
        <div key={m.regionId} className="mt-2 flex items-center gap-2">
          <select
            aria-label={`${t('สิ่งที่เห็นในตำแหน่งที่', 'What is seen at mark')} ${i + 1}`}
            className="field"
            value={m.label}
            onChange={(e) => onLabel(m.regionId, e.target.value)}
          >
            {[...new Set([m.label, ...suspectedOptionsFor(agentId)])].map((o) => (
              <option key={o}>{o}</option>
            ))}
          </select>
          <button
            type="button"
            aria-label={`${t('ลบตำแหน่งที่', 'Remove mark')} ${i + 1}`}
            className="text-alert-ink hover:bg-alert-tint flex h-11 w-11 shrink-0 cursor-pointer items-center justify-center rounded-lg"
            onClick={() => onRemove(m.regionId)}
          >
            <TrashIcon className="h-5 w-5" />
          </button>
        </div>
      ))}
    </div>
  )
}
