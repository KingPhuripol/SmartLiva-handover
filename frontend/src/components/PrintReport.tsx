import type { PhysicianReview, StudyRecord } from '../domain'
import { AGENT_IDS } from '../domain'
import { AGENT_DISPLAY } from '../config/agentDisplay'
import { viewName } from '../config/views'
import { aiAnswer, formatAgentValue } from '../lib/agentFormat'
import { LOCALE, t } from '../lib/lang'

/** One A4 page. Hidden on screen. */
export function PrintReport({ study, review }: { study: StudyRecord; review: PhysicianReview }) {
  const view = viewName(study)
  return (
    <article className="print-sheet">
      <h1 className="text-[20pt] font-semibold">{t('รายงานอัลตราซาวด์ตับ', 'Liver ultrasound report')}</h1>
      <p className="tnum">
        {study.studyId} {t('วันที่', 'Date')} {new Date(study.createdAt).toLocaleString(LOCALE, { dateStyle: 'long', timeStyle: 'short' })}
      </p>
      {view && <p>{t('มุมตรวจที่ระบบอ่านได้', 'Scan view read by the system')}: {view}</p>}
      <img src={study.intake.source} alt="" className="my-4 max-h-[85mm]" />
      <table className="w-full border-collapse text-left">
        <thead>
          <tr className="border-b">
            <th className="py-1.5">{t('เรื่อง', 'Topic')}</th>
            <th>{t('ระบบอ่านได้', 'System')}</th>
            <th>{t('แพทย์', 'Physician')}</th>
          </tr>
        </thead>
        <tbody>
          {AGENT_IDS.map((id) => {
            const out = study.agents[id]
            const verdict = review.verdicts[id]
            return (
              <tr key={id} className="border-b">
                <td className="py-1.5">{AGENT_DISPLAY[id].label}</td>
                <td>{out ? aiAnswer(out) : t('ไม่ได้ประเมิน', 'Not assessed')}</td>
                <td>
                  {verdict?.verdict === 'incorrect'
                    ? `${t('แก้เป็น', 'Changed to')} ${formatAgentValue(id, verdict.correctedValue)}`
                    : verdict?.verdict === 'correct'
                      ? t('เห็นด้วย', 'Agrees')
                      : ''}
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
      <p className="mt-4 whitespace-pre-line">{review.finalNote}</p>
      <p className="mt-12">{t('ลงชื่อแพทย์', 'Physician signature')} ................................................................</p>
      <p className="mt-6 text-[9pt]">{t('SmartLiva เป็นต้นแบบงานวิจัย ใช้ประกอบการอ่านของแพทย์ ไม่ใช้แทนการวินิจฉัย', "SmartLiva is a research prototype. It supports the physician's reading and does not replace a diagnosis")}</p>
    </article>
  )
}
