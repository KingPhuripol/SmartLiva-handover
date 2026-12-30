import { useEffect, useState } from 'react'
import { listReviews } from '../engine'
import type { SavedReview } from '../engine'
import { UI_ERRORS } from '../config/messages'
import { Dialog } from './ui/Dialog'
import { LOCALE, t } from '../lib/lang'

function parse(record: SavedReview): { finalNote?: string; correctionCount?: number } {
  try {
    return JSON.parse(record.raw_payload)
  } catch {
    return {}
  }
}

export function HistoryDialog({ onClose }: { onClose: () => void }) {
  const [records, setRecords] = useState<SavedReview[] | null>(null)
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    listReviews().then(setRecords, () => setFailed(true))
  }, [])

  return (
    <Dialog title={t('ผลที่บันทึก', 'Saved results')} onClose={onClose}>
      <div className="px-6 pt-2 pb-6">
        {failed && <p className="text-alert-ink py-6">{UI_ERRORS.history}</p>}
        {records?.length === 0 && (
          <p className="text-ink-muted py-6">{t('ยังไม่มีผลที่บันทึก ผลจะมาอยู่ที่นี่หลังแพทย์ตรวจครบและกดบันทึก', 'Nothing saved yet. Results appear here after the physician reviews every topic and saves')}</p>
        )}
        <ul>
          {records?.map((r) => {
            const { finalNote, correctionCount } = parse(r)
            return (
              <li key={r.id} className="border-line border-b last:border-0">
                <details className="py-3">
                  <summary className="cursor-pointer py-1">
                    <span className="tnum font-medium">{r.study_id}</span>
                    <span className="text-ink-muted tnum ml-3">
                      {new Date(r.timestamp).toLocaleString(LOCALE, { dateStyle: 'medium', timeStyle: 'short' })}
                    </span>
                    <span className="text-ink-muted ml-3">
                      {correctionCount ? t(`แพทย์แก้ ${correctionCount} เรื่อง`, `Physician changed ${correctionCount}`) : t('แพทย์เห็นด้วยทั้งหมด', 'Physician agreed with all')}
                    </span>
                  </summary>
                  <p className="mt-2 whitespace-pre-line">{finalNote || t('ไม่มีข้อความรายงาน', 'No report text')}</p>
                </details>
              </li>
            )
          })}
        </ul>
      </div>
    </Dialog>
  )
}
