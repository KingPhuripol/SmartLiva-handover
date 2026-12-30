import { useState } from 'react'
import type { InitialReading, StudyRecord } from '../../domain'
import { FAT_GRADES, FIBROSIS_STAGES } from '../../domain'
import { AGENT_DISPLAY } from '../../config/agentDisplay'
import { CANNOT_TELL, FAT_NOTES, FIBROSIS_NOTES, FIRST_LESION } from '../../lib/agentFormat'
import { t } from '../../lib/lang'

const QUESTIONS = [
  { id: 'steatosis', options: FAT_GRADES.map((g) => [g, `${g} ${FAT_NOTES[g]}`]) },
  { id: 'lesion', options: Object.entries(FIRST_LESION) },
  { id: 'fibrosis', options: FIBROSIS_STAGES.map((s) => [s, `${s} ${FIBROSIS_NOTES[s]}`]) },
] as const

/**
 * The physician reads first. The answers are ready but nothing on this screen
 * hints at them, so the two readings can be compared later.
 */
export function FirstReadingScreen({ study, onDone }: { study: StudyRecord; onDone: (first: InitialReading) => void }) {
  const [answers, setAnswers] = useState<Record<string, string>>({})
  const done = (skipped: boolean) =>
    onDone({
      at: new Date().toISOString(),
      skipped,
      ...(Object.fromEntries(QUESTIONS.map(({ id }) => [id, (!skipped && answers[id]) || null])) as Pick<
        InitialReading,
        'steatosis' | 'lesion' | 'fibrosis'
      >),
    })

  return (
    <main className="flex flex-1 shrink-0 flex-col lg:min-h-0 lg:shrink lg:flex-row">
      <section data-surface="dark" className="bg-page flex min-h-[44vh] flex-1 items-center justify-center p-5 lg:min-h-0">
        <img src={study.intake.source} alt={study.intake.fileName} className="block max-h-[80vh] max-w-full" />
      </section>
      <form
        className="bg-card px-6 py-8 lg:w-[44%] lg:overflow-y-auto lg:px-10"
        onSubmit={(e) => {
          e.preventDefault()
          done(false)
        }}
      >
        <h1 className="text-[1.7rem] font-semibold">{t('แพทย์อ่านก่อน', 'Your reading first')}</h1>
        <p className="text-ink-muted mt-2">
          {t(
            'ระบบอ่านเสร็จแล้ว แต่ยังไม่แสดงผล เพื่อให้เทียบการอ่านก่อนกับหลังเห็นผลได้',
            'The system has finished but is not showing its answers yet, so readings before and after can be compared',
          )}
        </p>
        {QUESTIONS.map(({ id, options }) => (
          <fieldset key={id} className="mt-6">
            <legend className="text-[1.1rem] font-semibold">{AGENT_DISPLAY[id].label}</legend>
            <div className="mt-1 grid sm:grid-cols-2">
              {[...options, ['', CANNOT_TELL] as const].map(([value, label]) => (
                <label key={value} className="flex min-h-11 cursor-pointer items-center gap-3">
                  <input
                    type="radio"
                    required
                    name={id}
                    className="accent-primary h-5 w-5 shrink-0"
                    checked={answers[id] === value}
                    onChange={() => setAnswers({ ...answers, [id]: value })}
                  />
                  {label}
                </label>
              ))}
            </div>
          </fieldset>
        ))}
        <div className="mt-8 flex flex-wrap gap-3">
          <button className="btn btn-primary">{t('บันทึกแล้วดูผลของระบบ', "Keep this and show the system's answers")}</button>
          <button type="button" className="btn btn-quiet" onClick={() => done(true)}>
            {t('ข้าม', 'Skip')}
          </button>
        </div>
      </form>
    </main>
  )
}
