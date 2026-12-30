import type { StudyRecord } from '../domain'
import { t } from '../lib/lang'

/**
 * The seven standard views of LUS-7Seg. The dataset gives only the codes; these
 * names are our reading of the codes and images, so the code is always shown.
 */
const VIEWS: Record<string, string> = {
  FPH: t('ขั้วตับที่หนึ่ง', 'First porta hepatis'),
  GBH: t('ตับและถุงน้ำดี', 'Liver and gallbladder'),
  LHA: t('ตับกลีบซ้ายกับหลอดเลือดแดงใหญ่', 'Left lobe with aorta'),
  LHP: t('ตับกลีบซ้ายกับหลอดเลือดพอร์ทัล', 'Left lobe with portal vein'),
  LHV: t('ตับกลีบซ้ายกับหลอดเลือดดำใหญ่', 'Left lobe with vena cava'),
  RH: t('ตับกลีบขวา', 'Right lobe'),
  SPH: t('ขั้วตับที่สอง', 'Second porta hepatis'),
}

/** null when the view was not read, for example in a study saved by an older version. */
export function viewName(study: StudyRecord): string | null {
  const view = study.organ?.service?.view
  if (!view) return null
  return view.code ? `${VIEWS[view.code] ?? t('ไม่รู้จัก', 'Unknown')} (${view.code})` : t('ไม่แน่ใจ', 'Not sure')
}

export const VIEW_EVIDENCE =
  t('บอกมุมไว้ประกอบเท่านั้น ไม่มีผลต่อการอ่านโรค วัดกับคนสุขภาพดีในจีนถูก 96% เมื่อระบบมั่นใจ ยังไม่รู้ความแม่นกับเครื่องอื่น', 'For information only; it does not change the disease readings. In healthy people in China it was right in 96% of the images it was sure about. Accuracy on other scanners is not known')
