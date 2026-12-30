import { t } from '../lib/lang'
/** What a lesion can be called. The detector's classes first. */
export const LESION_CLASSES = [
  'Malignant',
  'Benign',
  'HCC',
  'CCA',
  'Hemangioma',
  'Cyst',
  'Metastasis',
  'FFC',
  'FFS',
  'Dysplastic',
  'Calcification',
  'Abscess',
] as const

/**
 * What a physician can name when marking something the model missed, with no
 * agent in context — a free mark on the image is most often a lesion the
 * detector did not catch.
 */
export const SUSPECTED_OPTIONS = [...LESION_CLASSES, t('อื่น ๆ', 'Other')] as const

export type SuspectedLabel = (typeof SUSPECTED_OPTIONS)[number]

/**
 * What the mark can be called depends on which agent is being corrected. A mark
 * drawn against the fibrosis agent is pointing at a texture or a contour, not at
 * a cyst — offering the lesion classes there asks the physician to describe one
 * finding in another finding's vocabulary, and the answer lands in the training
 * record that way too.
 */
export const SUSPECTED_OPTIONS_BY_AGENT = {
  // B-mode signs a radiologist actually grades fibrosis on.
  fibrosis: [
    t('ผิวตับเป็นปุ่ม (surface nodularity)', 'Surface nodularity'),
    t('เนื้อตับหยาบไม่สม่ำเสมอ (coarse echotexture)', 'Coarse echotexture'),
    t('ผนัง portal tract หนาขึ้น (periportal cuffing)', 'Periportal cuffing'),
    t('ขอบล่างตับมน (blunted inferior edge)', 'Blunted inferior edge'),
    t('สัดส่วนกลีบตับเปลี่ยน (caudate hypertrophy)', 'Caudate hypertrophy'),
    t('มีน้ำในช่องท้อง / ม้ามโต', 'Ascites / splenomegaly'),
    t('อื่น ๆ', 'Other'),
  ],
  // The four conventional criteria, plus the uneven-distribution case that is
  // the usual reason a global stage is wrong.
  steatosis: [
    t('ตับสว่างกว่าเปลือกไต (hepatorenal contrast)', 'Liver brighter than renal cortex (hepatorenal contrast)'),
    t('คลื่นเสียงลดทอนในชั้นลึก (posterior attenuation)', 'Posterior attenuation'),
    t('เห็นกะบังลมไม่ชัด', 'Diaphragm poorly seen'),
    t('ผนังหลอดเลือดในตับเบลอ (vessel blurring)', 'Vessel blurring'),
    t('ไขมันกระจายไม่สม่ำเสมอ (focal sparing / deposition)', 'Uneven fat (focal sparing / deposition)'),
    t('อื่น ๆ', 'Other'),
  ],
  lesion: [...LESION_CLASSES, t('อื่น ๆ', 'Other')],
  // Opisthorchis viverrini findings as they are described on ultrasound.
  fluke: [
    t('ผนังท่อน้ำดีหนาและ echo สูง (periductal fibrosis)', 'Periductal fibrosis'),
    t('ท่อน้ำดีในตับโป่ง (duct dilatation)', 'Duct dilatation'),
    t('ถุงน้ำดีโตหรือบีบตัวไม่ดี', 'Gallbladder enlarged or contracting poorly'),
    t('มีตะกอนในถุงน้ำดี', 'Gallbladder sludge'),
    t('สงสัย cholangiocarcinoma', 'Suspected cholangiocarcinoma'),
    t('อื่น ๆ', 'Other'),
  ],
} as const satisfies Record<string, readonly string[]>

/** The option that means "none of the above" and needs the physician to say what. */
export const OTHER_OPTION = t('อื่น ๆ', 'Other')

/** Options for a mark, given the agent it was drawn against (if any). */
export function suspectedOptionsFor(agentId: string | undefined): readonly string[] {
  if (!agentId) return SUSPECTED_OPTIONS
  const byAgent = SUSPECTED_OPTIONS_BY_AGENT as Record<string, readonly string[]>
  return byAgent[agentId] ?? SUSPECTED_OPTIONS
}

/** Labels a fresh mark carries before the physician has named it. */
export const UNNAMED_MARK_LABELS: ReadonlySet<string> = new Set([
  t('จุดที่สงสัย', 'Suspicious point'),
  t('บริเวณที่สงสัย', 'Suspicious area'),
])
